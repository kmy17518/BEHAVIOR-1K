#!/usr/bin/env python3
"""Fit an operator's joint table (``--retargeter joint``) to glove teleoperation, offline.

The same fit as ``launch_hand_bench.py --calibrate-joints``, from data already recorded: glove-driven hand bench or
simulator recordings (made since 2026-11-16 with the default landmark retargeter, so they pair the glove's 20 angles
with the Sharpa command glove teleoperation sent) and/or the ``.pairs.npz`` a calibration saved. Every recording (or
calibration step) weighs the same; held-out stretches report the error on frames the fit did not see.

    python dex_teleop/scripts/fit_joint_table.py ~/emg_teleop_data/thumb_poses_1124_213815.hdf5 \
        --output ~/emg_teleop_data/joint_table_<operator>.yaml

``--reteach`` ignores the recorded commands and recomputes glove teleoperation's command for every glove frame from
its recorded skeleton, with the retargeter's current settings (configs/sharpa.yaml), as it would command it now: for
recordings made before a change to the retargeter (e.g. the pad overlap term), or to fit to a different teacher.
Recordings keep the skeleton; calibration pairs keep it since 2026-11-24.

Then: launch_hand_bench.py / launch_og.py --retargeter joint --joint-table <that file>.
"""

from __future__ import annotations

import argparse
import hashlib
import json
from pathlib import Path
import sys

import h5py
import numpy as np
import yaml

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))

from dex_teleop.retargeting import create_hand_retargeter  # noqa: E402
from dex_teleop.retargeting.joint import JointAngleRetargeter, angles_from_provenance, default_joint_table  # noqa: E402
from dex_teleop.retargeting.joint_calibration import (  # noqa: E402
    StepData,
    fit_joint_table_to_teacher,
    load_pairs,
    report_lines,
    reteach,
)
from dex_teleop.retargeting.optimizer import BaseOptimizer  # noqa: E402
from dex_teleop.tracking.openxr import MEDIAPIPE_TO_OPENXR_JOINTS  # noqa: E402
from dex_teleop.types import MEDIAPIPE_JOINT_NAMES  # noqa: E402

GLOVE_STREAM = "hand_tracking/articulation_streams/articulation.manus"
RETARGETING_GROUP = "hand_tracking/retargeting_streams"
TEACHERS = ("adaptive", "dexpilot")


def _progress(done: int, total: int) -> None:
    print(f"  re-taught {done}/{total} frames", flush=True)


def load_recording(
    path: Path, joint_names: tuple[str, ...], chunk_s: float = 10.0, *, reteach_with=None
) -> list[StepData]:
    """The (glove angles, glove teleoperation command) pairs of one recording, in consecutive ``chunk_s`` pieces
    (each weighs the same); empty when the recording has none.

    Without ``reteach_with``: the frames glove teleoperation retargeted, with the command it recorded. With it (a
    landmark retargeter): every glove frame that carries angles, the command recomputed from the frame's skeleton in
    one pass over the recording.
    """

    with h5py.File(path, "r") as recording:
        if GLOVE_STREAM not in recording:
            return []
        glove = recording[GLOVE_STREAM]
        provenance = glove["provenance_json"][:]
        if reteach_with is None:
            if RETARGETING_GROUP not in recording:
                return []
            streams = [
                name for name in recording[RETARGETING_GROUP] if name.split(".")[0] in TEACHERS and ".manus" in name
            ]
            if len(streams) != 1:
                return []
            retargeted = recording[RETARGETING_GROUP][streams[0]]
            rows = retargeted["articulation_row"][:]
            columns = [json.loads(retargeted.attrs["joint_names"]).index(name) for name in joint_names]
            times = retargeted["capture_monotonic_ns"][:] / 1e9
            targets = retargeted["joint_positions"][:][:, columns]
            landmarks = None
        else:
            rows = np.arange(len(provenance))
            times = glove["capture_monotonic_ns"][:] / 1e9
            names = json.loads(glove.attrs["joint_names"])
            positions = glove["joint_positions"][:]
            landmarks = np.stack(
                [positions[:, names.index(MEDIAPIPE_TO_OPENXR_JOINTS[n])] for n in MEDIAPIPE_JOINT_NAMES], axis=1
            )
            targets = np.zeros((len(rows), len(joint_names)))
        angles = [angles_from_provenance(json.loads(provenance[row])) for row in rows]
    keep = np.array([a is not None for a in angles])
    if keep.sum() < 20:
        return []
    whole = StepData(
        path.stem,
        times[keep],
        np.stack([a for a in angles if a is not None]),
        targets[keep],
        None if landmarks is None else landmarks[keep],
    )
    if reteach_with is not None:
        print(f"{path.name}: re-teaching {keep.sum()} glove frames with the current retargeter settings")
        (whole,) = reteach([whole], reteach_with, joint_names, progress=_progress)
    chunk = np.floor((whole.timestamps - whole.timestamps[0]) / chunk_s).astype(int)
    return [
        StepData(
            f"{path.stem}#{k}",
            whole.timestamps[chunk == k],
            whole.angles_rad[chunk == k],
            whole.targets_rad[chunk == k],
            None if whole.landmarks_m is None else whole.landmarks_m[chunk == k],
        )
        for k in np.unique(chunk)
        if (chunk == k).sum() >= 20
    ]


def main(argv: list[str] | None = None) -> None:
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument(
        "inputs", nargs="+", type=Path, help="glove-driven .hdf5 recordings and/or calibration .pairs.npz"
    )
    parser.add_argument("--output", type=Path, required=True, help="table to write (must not exist)")
    parser.add_argument("--joint-table", type=Path, help="starting table (default: the packaged one)")
    parser.add_argument(
        "--reteach",
        action="store_true",
        help="recompute glove teleoperation's commands from the recorded glove skeleton with the current retargeter "
        "settings instead of using the recorded commands",
    )
    parser.add_argument(
        "--retarget-config",
        type=Path,
        help="with --reteach: the operator's settings for the teacher (scripts/fit_retarget_config.py)",
    )
    args = parser.parse_args(argv)
    if args.output.exists():
        raise SystemExit(f"{args.output} already exists; give the table a new file name")
    if args.retarget_config is not None and not args.reteach:
        raise SystemExit("--retarget-config sets the teacher's settings, which only --reteach uses")
    base = JointAngleRetargeter.from_hand_model("sharpa", "right", config_path=args.joint_table)
    teacher = (
        create_hand_retargeter("adaptive", "sharpa", "right", retarget_config=args.retarget_config)
        if args.reteach
        else None
    )
    steps: list[StepData] = []
    for path in args.inputs:
        if path.suffix == ".npz":
            loaded = load_pairs(path, base.joint_names)
            if teacher is not None:
                print(f"{path.name}: re-teaching {sum(len(step.timestamps) for step in loaded)} frames")
                loaded = reteach(loaded, teacher, base.joint_names, progress=_progress)
        else:
            loaded = load_recording(path, base.joint_names, reteach_with=teacher)
        if not loaded:
            print(f"skipped {path.name}: no glove angles paired with glove teleoperation commands")
        for step in loaded:
            print(f"{path.name}: '{step.key}' {len(step.timestamps)} frames")
            steps.append(step)
    if len(steps) < 2:
        raise SystemExit(
            "need at least two pieces of data (recording chunks or calibration steps; each is held out once)"
        )
    base_path = args.joint_table or default_joint_table()
    config, predictions = fit_joint_table_to_teacher(
        base.config,
        base.joint_names,
        steps,
        lower=base.lower,
        upper=base.upper,
        metadata={
            "inputs": [str(p) for p in args.inputs],
            "base_table": str(base_path),
            "base_table_sha256": hashlib.sha256(Path(base_path).read_bytes()).hexdigest(),
            "teacher_commands": _teacher_description(args.reteach, args.retarget_config),
        },
    )
    args.output.parent.mkdir(parents=True, exist_ok=True)
    args.output.write_text(
        "# Joint table fitted by scripts/fit_joint_table.py to glove teleoperation; use it with --joint-table.\n"
        + yaml.safe_dump(config, sort_keys=False, default_flow_style=None)
    )
    held_out = config["calibration"]["error_vs_teacher_deg"]["held_out"]
    print("held-out error against glove teleoperation, deg: " + ", ".join(f"{k} {v:.1f}" for k, v in held_out.items()))
    defaults = BaseOptimizer.ROBOT_CONFIGS["sharpa"]
    urdf = (
        Path(__file__).resolve().parents[1]
        / "src/dex_teleop/retargeting"
        / defaults["urdf_subdir"]
        / defaults["urdf_file"]["right"]
    )
    for line in report_lines(config, base.joint_names, predictions, urdf):
        print(line)
    print(f"wrote {args.output}")


def _teacher_description(reteach_flag: bool, retarget_config: Path | None = None) -> str:
    if not reteach_flag:
        return "as recorded"
    config = Path(__file__).resolve().parents[1] / "src/dex_teleop/retargeting/configs/sharpa.yaml"
    description = (
        f"re-taught with --retargeter adaptive, {config.name} sha256 {hashlib.sha256(config.read_bytes()).hexdigest()}"
    )
    if retarget_config is not None:
        operator = Path(retarget_config).expanduser()
        description += f", --retarget-config {operator} sha256 {hashlib.sha256(operator.read_bytes()).hexdigest()}"
    return description


if __name__ == "__main__":
    main()
