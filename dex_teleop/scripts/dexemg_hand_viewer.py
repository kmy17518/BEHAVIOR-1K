#!/usr/bin/env python3
"""Live view of the dexemg bridge's decoded hand on emg2pose's generic hand mesh, without the simulator.

    conda activate emg2pose
    python dex_teleop/scripts/dexemg_hand_viewer.py              # bridge on 127.0.0.1:8765

Connects to a running bridge (dexemg_gui.py or dexemg_bridge.py) as one more client, next to the simulator if
one is attached, and skins the 20 decoded joint angles of every ``frame`` message onto the mirrored (right)
generic UmeTrack hand: the model the bridge's forward kinematics turns into landmarks when it runs without
--hand-model. The dark skeleton is the 21 landmarks the bridge actually sends (what the retargeter gets).
The hand is shown in the bridge's OpenXR wrist frame: back of the hand up, fingers pointing away, as if
resting palm-down on a table. It only listens (it sends no command): the neutral is still recorded in the
bridge window. Drag to rotate, right-drag to zoom. ``--snapshot out.png`` saves one image and exits (no display).
"""

from __future__ import annotations

import argparse
from collections import deque
import os
from pathlib import Path
import socket
import sys
import threading
import time

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))

from dex_teleop.emg.dexemg_protocol import DEFAULT_HOST, DEFAULT_PORT, decode  # noqa: E402

DEXEMG_ROOT = Path(os.environ.get("DEXEMG_ROOT", Path.home() / "dexemg")).expanduser()
LIGHT = np.array([0.3, 0.5, 1.0]) / np.linalg.norm([0.3, 0.5, 1.0])
SKIN_RGB = np.array([0.95, 0.62, 0.66])


class BridgeListener:
    """Reads the bridge's JSON lines on its own thread and keeps only the newest hand and status.

    Reading continuously matters: the bridge sends to every client with a blocking ``sendall``, so a client that
    stopped reading would eventually stall the bridge.
    """

    def __init__(self, host: str, port: int) -> None:
        self.host, self.port = host, port
        self._lock = threading.Lock()
        self.angles: np.ndarray | None = None
        self.landmarks: np.ndarray | None = None
        self.seq: int | None = None
        self.arrival: float | None = None
        self.state = "connecting"
        self.message = ""
        self.hand_model = None
        self.checkpoint = None
        self._arrivals: deque[float] = deque()
        threading.Thread(target=self._run, daemon=True, name="viewer-read").start()

    def _run(self) -> None:
        while True:
            try:
                with socket.create_connection((self.host, self.port), timeout=2.0) as conn:
                    conn.settimeout(None)
                    buffer = b""
                    while True:
                        chunk = conn.recv(65536)
                        if not chunk:
                            break
                        buffer += chunk
                        *lines, buffer = buffer.split(b"\n")
                        for line in lines:
                            if line.strip():
                                self._handle(decode(line))
                self._set(state="bridge closed", message="waiting for a bridge to start again")
            except (OSError, ValueError) as error:
                self._set(state="no bridge", message=f"{self.host}:{self.port} ({error}); start dexemg_gui.py first")
            time.sleep(1.0)

    def _set(self, **fields) -> None:
        with self._lock:
            for key, value in fields.items():
                setattr(self, key, value)

    def _handle(self, message: dict) -> None:
        kind = message["type"]
        with self._lock:
            if kind == "frame":
                now = time.monotonic()
                self.angles = np.asarray(message["angles"], dtype=np.float32)
                self.landmarks = np.asarray(message["landmarks"], dtype=np.float64)
                self.seq = int(message["seq"])
                self.arrival = now
                self._arrivals.append(now)
                while self._arrivals and now - self._arrivals[0] > 2.0:
                    self._arrivals.popleft()
            elif kind == "status":
                self.state = str(message.get("state"))
                self.message = str(message.get("message") or "")
            elif kind == "hello":
                self.hand_model = (message.get("hand_model") or {}).get("type")
                checkpoint = message.get("checkpoint")
                self.checkpoint = None if checkpoint is None else Path(checkpoint).name
            elif kind == "error":
                self.state, self.message = "error", str(message.get("message") or "")

    def snapshot(self) -> dict:
        with self._lock:
            now = time.monotonic()
            rate = sum(1 for t in self._arrivals if now - t <= 1.0)
            return {"angles": self.angles, "landmarks": self.landmarks, "seq": self.seq, "age": None if self.arrival is None else now - self.arrival,
                    "rate": rate, "state": self.state, "message": self.message, "hand_model": self.hand_model,
                    "checkpoint": self.checkpoint}


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--host", default=DEFAULT_HOST, help="bridge address (default %(default)s)")
    parser.add_argument("--port", type=int, default=DEFAULT_PORT, help="bridge port (default %(default)s)")
    parser.add_argument("--fps", type=float, default=15.0, help="redraws per second (default %(default)s)")
    parser.add_argument("--no-skeleton", action="store_true", help="hide the landmarks the bridge sends")
    parser.add_argument("--snapshot", type=Path, help="save the first decoded hand to this PNG and exit (no window)")
    parser.add_argument("--snapshot-timeout", type=float, default=60.0, help="seconds to wait for it (default %(default)s)")
    args = parser.parse_args()

    if args.snapshot is not None:
        import matplotlib

        matplotlib.use("Agg")
    try:
        # the bridge's own landmarker: same generic hand, same UmeTrack -> OpenXR wrist frame
        from dex_teleop.emg.dexemg_bridge import LANDMARK_NAMES, UMETRACK_INDEX, HandLandmarker

        landmarker = HandLandmarker("cpu")  # puts dexemg and its vendored emg2pose on sys.path
        from emg2pose.visualization import load_default_hand_model, mirror_profile, skin_vertices_np
    except ModuleNotFoundError as error:
        raise SystemExit(f"cannot import dexemg/emg2pose ({error}); run in the emg2pose env, or set DEXEMG_ROOT") from error
    import matplotlib.pyplot as plt
    from matplotlib.animation import FuncAnimation
    from mpl_toolkits.mplot3d.art3d import Line3DCollection, Poly3DCollection

    profile = mirror_profile(load_default_hand_model())  # the generic model is a left hand; the bridge mirrors it too
    triangles = np.asarray(profile.mesh_triangles, dtype=np.intp)
    wrist_mm = landmarker._umetrack(np.zeros((1, 20), np.float32))[0][UMETRACK_INDEX["wrist"]]
    # OpenXR wrist frame (x thumb-to-pinky side, y back of the hand, z toward the forearm) -> plot axes
    # (x right, y away from the viewer, z up): a proper rotation, so the right hand is not mirrored.
    to_plot = np.array([[1.0, 0.0, 0.0], [0.0, 0.0, -1.0], [0.0, 1.0, 0.0]]) @ landmarker.rotation
    bones = [(LANDMARK_NAMES.index(a), LANDMARK_NAMES.index(b))
             for finger in ("thumb", "index", "middle", "ring", "pinky")
             for a, b in zip(["wrist"] + [n for n in LANDMARK_NAMES if n.startswith(finger)],
                             [n for n in LANDMARK_NAMES if n.startswith(finger)])]

    def skin(angles: np.ndarray) -> np.ndarray:
        vertices = np.asarray(skin_vertices_np(profile, np.asarray(angles, dtype=np.float32)), dtype=np.float64)
        return (vertices - wrist_mm) @ to_plot.T

    def skeleton(landmarks_m: np.ndarray) -> np.ndarray:
        points = landmarks_m @ landmarker.rotation @ to_plot.T * 1e3  # OpenXR m -> UmeTrack axes -> plot, mm
        return np.stack([points[[a, b]] for a, b in bones])

    def face_colors(vertices: np.ndarray) -> np.ndarray:
        corners = vertices[triangles]
        normals = np.cross(corners[:, 1] - corners[:, 0], corners[:, 2] - corners[:, 0])
        normals /= np.linalg.norm(normals, axis=1, keepdims=True) + 1e-12
        shade = 0.35 + 0.65 * np.abs(normals @ LIGHT)
        return np.column_stack((shade[:, None] * SKIN_RGB, np.ones(len(shade))))

    rest = skin(np.zeros(20))
    center = (rest.min(axis=0) + rest.max(axis=0)) / 2.0
    half = float(np.max(rest.max(axis=0) - rest.min(axis=0))) * 0.55

    fig = plt.figure("dexemg hand (generic emg2pose hand)", figsize=(7, 7))
    ax = fig.add_subplot(projection="3d")
    ax.computed_zorder = False  # draw the skeleton over the mesh instead of depth-sorting it behind
    mesh = Poly3DCollection(rest[triangles], facecolors=face_colors(rest), edgecolors=(0.35, 0.10, 0.16, 0.15),
                            linewidths=0.2, zorder=1)
    ax.add_collection3d(mesh)
    for setter, c in zip((ax.set_xlim, ax.set_ylim, ax.set_zlim), center):
        setter(c - half, c + half)
    ax.set_box_aspect((1, 1, 1))
    ax.set_xlabel("thumb <-> pinky (mm)")
    ax.set_ylabel("fingers (mm)")
    ax.set_zlabel("back of hand (mm)")
    ax.view_init(elev=45, azim=-125)  # from above and behind the wrist: your own right hand on a table
    bone_lines = Line3DCollection(np.zeros((len(bones), 2, 3)), colors=(0.12, 0.12, 0.18, 0.9), linewidths=1.6,
                                  zorder=3)
    if not args.no_skeleton:
        ax.add_collection3d(bone_lines)
    title = fig.suptitle("connecting to the bridge...", fontsize=10)
    listener = BridgeListener(args.host, args.port)
    shown = {"seq": None}

    def update(_frame=None):
        snap = listener.snapshot()
        if snap["angles"] is not None and snap["seq"] != shown["seq"]:
            vertices = skin(snap["angles"])
            mesh.set_verts(vertices[triangles])
            mesh.set_facecolor(face_colors(vertices))
            bone_lines.set_segments(skeleton(snap["landmarks"]))
            shown["seq"] = snap["seq"]
        if snap["state"] == "streaming" and snap["age"] is not None and snap["age"] < 1.0:
            line = f"streaming | {snap['rate']} hands/s | seq {snap['seq']} | received {snap['age'] * 1e3:.0f} ms ago"
        elif snap["state"] in ("waiting_for_neutral", "calibrating"):
            line = f"{snap['state']}: record the neutral in the bridge window (showing the rest pose)"
        elif snap["state"] == "recording_only":
            line = "record-only bridge: it decodes no hand (start it with --checkpoint)"
        else:
            line = f"{snap['state']}: {snap['message']}" if snap["message"] else snap["state"]
        detail = f"checkpoint {snap['checkpoint']}" if snap["checkpoint"] else ""
        if snap["hand_model"] == "glove_fit":
            detail += " | bridge sends GLOVE-FIT landmarks; this view is the generic hand on the same angles"
        title.set_text(line + ("\n" + detail if detail else ""))
        return ()

    if args.snapshot is not None:
        deadline = time.monotonic() + args.snapshot_timeout
        while listener.snapshot()["seq"] is None:
            if time.monotonic() > deadline:
                raise SystemExit(f"no decoded hand within {args.snapshot_timeout:g} s ({listener.snapshot()['state']})")
            time.sleep(0.1)
        time.sleep(1.5)  # let the rate shown in the title settle
        update()
        fig.savefig(args.snapshot, dpi=110)
        print(f"saved {args.snapshot} (seq {shown['seq']})")
        return

    _animation = FuncAnimation(fig, update, interval=1000.0 / args.fps, cache_frame_data=False)  # noqa: F841
    plt.show()


if __name__ == "__main__":
    main()
