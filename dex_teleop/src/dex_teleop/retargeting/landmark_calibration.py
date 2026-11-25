"""Per-operator settings of the landmark retargeter (``--retargeter adaptive``), from guided calibration movements.

``launch_hand_bench.py --calibrate-retarget`` writes them from a guided session, ``scripts/fit_retarget_config.py`` from
saved calibration pairs; ``--retarget-config`` loads them over ``configs/sharpa.yaml``.

The retargeter's costs (shape, pinch contact, pad overlap, the thumb's range) belong to the robot and stay as they
are. What changes with the operator and their glove calibration is where the glove skeleton puts the fingertips. When
the pads touch, the skeleton's tips are still 8-20 mm apart, differently per finger. On the v3 / v6 / v8 calibrations
of 2026-11-24/25 (one operator, one .mcal; 90th percentile of the held touches) that was index 12-16, middle 9-11,
ring 17.5-19.5 and pinky 10-14.5 mm. Pinch mode (``pinch_thresholds``) is fully on below d1 and off beyond d2, and
it must be fully on through every touch. The packaged 20 / 40 mm for every finger left the ring touch only 0.5-2.5 mm
inside d1, so a slightly larger ring gap (another operator, another .mcal) would lose the ring pinch. The fit raises a
finger's band to its touch gap and keeps the packaged band otherwise:

- It never lowers the band. On v8, lowering index / middle / pinky to their touches (d1 14-18 mm) and d2 to clear the
  other movements (the thumb tip comes within 31-34 mm of a fingertip in the key pinch, fist and thumb sweep) took
  pinch mode out of those movements (15% of their frames -> 0%). That left the key pinch's thumb farther from the
  side of the index (11.8 -> 16.0 mm; glove 8.2), since the pinch term also lines up the thumb near a finger. The
  ring touched in 93% of its held frames instead of 97%.
- No ``segment_scaling`` and no ``mediapipe_rotation`` either: on v8 the robot's finger bending already follows the
  glove's (correlation of summed flexion 1.00 every finger), and the index bends like the glove's while it holds a
  pinch (PIP / DIP 54 / 7 deg, glove 50 / 5).

The guided steps of ``--calibrate-joints`` label the frames (its ``.pairs.npz`` keeps the glove skeleton). In
'pinches' the thumb touches each fingertip; the other guided steps except 'free' have no tip pinch.
"""

from __future__ import annotations

from copy import deepcopy
import time

import numpy as np

from dex_teleop.emg.hand_model import ANGLE_NAMES
from dex_teleop.retargeting.joint_calibration import StepData

FINGERS = ("index", "middle", "ring", "pinky")
_THUMB_TIP, _TIPS = 4, (8, 12, 16, 20)
PINCH_STEP = "pinches"
NON_PINCH_STEPS = ("open", "spread", "fist", "knuckles_claw", "thumb_sweep", "thumb_side")
# A held touch in 'pinches': that finger's tip is the nearest to the thumb tip, closer than HOLD_CAP_MM, and the gap
# changes by less than HOLD_SPEED_MM_S (the approach and the release pass through in a frame or two). The cap keeps a
# finger the operator did not touch (resting nearest the thumb, 40-50 mm away) from setting a pinch mode that is on
# nearly always; held touches of v3 / v6 / v8 were all within 25 mm.
HOLD_CAP_MM = 30.0
HOLD_SPEED_MM_S = 60.0
MIN_HOLD_FRAMES = 10
TOUCH_PERCENTILE = 90.0  # the touch gap: pinch mode stays fully on through this share of the held frames
CLEARANCE_PERCENTILE = 5.0  # how close the other movements come (robust to a glitched frame); reported only
D1_MARGIN_MM = 5.0  # d1 at least the touch gap + this; d2 keeps the packaged band width beyond d1


def tip_gaps_mm(landmarks: np.ndarray) -> np.ndarray:
    """(n, 21, 3) glove skeleton (m) -> (n, 4) thumb tip to index / middle / ring / pinky tip, mm."""

    landmarks = np.asarray(landmarks, dtype=np.float64)
    return np.linalg.norm(landmarks[:, list(_TIPS)] - landmarks[:, [_THUMB_TIP]], axis=2) * 1000.0


def held_touches(step: StepData) -> np.ndarray:
    """(n, 4) bool: the frames of a 'pinches' step where the thumb holds a touch with each finger."""

    gaps = tip_gaps_mm(step.landmarks_m)
    if len(gaps) < 3:
        return np.zeros_like(gaps, dtype=bool)
    speed = np.abs(np.gradient(gaps, np.asarray(step.timestamps, dtype=np.float64), axis=0))
    nearest = np.argmin(gaps, axis=1)
    return np.stack(
        [(nearest == j) & (gaps[:, j] < HOLD_CAP_MM) & (speed[:, j] < HOLD_SPEED_MM_S) for j in range(len(FINGERS))],
        axis=1,
    )


def measure(steps: list[StepData]) -> dict[str, dict[str, float | int | None]]:
    """Per finger: the touch gap (mm, ``TOUCH_PERCENTILE`` of the held touches of every 'pinches' step), how many
    frames held it, and the clearance (mm, the closest ``CLEARANCE_PERCENTILE`` of any other guided step)."""

    missing = [step.key for step in steps if step.landmarks_m is None]
    if missing:
        raise ValueError(f"no glove skeleton in {missing} (calibration pairs keep it since 2026-11-24)")
    held: list[list[np.ndarray]] = [[] for _ in FINGERS]
    clearance: list[float | None] = [None] * len(FINGERS)
    for step in steps:
        kind = step.key.split("#")[0]
        gaps = tip_gaps_mm(step.landmarks_m)
        if kind == PINCH_STEP:
            touches = held_touches(step)
            for j in range(len(FINGERS)):
                held[j].append(gaps[touches[:, j], j])
        elif kind in NON_PINCH_STEPS and len(gaps):
            for j in range(len(FINGERS)):
                close = float(np.percentile(gaps[:, j], CLEARANCE_PERCENTILE))
                clearance[j] = close if clearance[j] is None else min(clearance[j], close)
    result = {}
    for j, finger in enumerate(FINGERS):
        frames = np.concatenate(held[j]) if held[j] else np.zeros(0)
        result[finger] = {
            "touch_gap_mm": float(np.percentile(frames, TOUCH_PERCENTILE)) if len(frames) >= MIN_HOLD_FRAMES else None,
            "held_frames": int(len(frames)),
            "clearance_mm": clearance[j],
        }
    return result


def packaged_pinch_thresholds(hand_model: str = "sharpa") -> dict:
    from dex_teleop.retargeting.retargeter import LandmarkRetargeter

    return deepcopy(LandmarkRetargeter.from_hand_model(hand_model).config["retarget"]["pinch_thresholds"])


def fit_pinch_thresholds(measured: dict, packaged: dict) -> tuple[dict, list[str]]:
    """``pinch_thresholds`` (cm, the config's unit) from ``measure``: a finger whose touch gap reaches past the
    packaged d1 (less ``D1_MARGIN_MM``) gets d1 = touch gap + margin and the packaged band width beyond it; the others,
    and a finger without enough held touches, keep the packaged thresholds. Also returns notes for the operator."""

    thresholds, notes = {}, []
    for finger in FINGERS:
        floor_d1, floor_d2 = float(packaged[finger]["d1"]) * 10.0, float(packaged[finger]["d2"]) * 10.0
        touch, clear = measured[finger]["touch_gap_mm"], measured[finger]["clearance_mm"]
        if touch is None:
            notes.append(
                f"{finger}: only {measured[finger]['held_frames']} frames held a touch within {HOLD_CAP_MM:.0f} mm "
                f"(need {MIN_HOLD_FRAMES}); kept the packaged thresholds. Redo the pinches step holding each touch for "
                "a moment; if the tips did touch, the glove skeleton puts them far apart (check the MANUS calibration)"
            )
            touch = 0.0
        d1 = max(floor_d1, touch + D1_MARGIN_MM)
        d2 = d1 + (floor_d2 - floor_d1)
        if clear is not None and clear < d1:
            notes.append(
                f"{finger}: another guided movement brought the thumb tip within {clear:.0f} mm, inside full pinch mode "
                f"(below {d1:.0f} mm)"
            )
        thresholds[finger] = {"d1": round(d1 / 10.0, 2), "d2": round(d2 / 10.0, 2)}
    return thresholds, notes


def operator_settings(steps: list[StepData]) -> tuple[dict, dict, list[str]]:
    """The operator file's ``retarget`` section for these steps, the measurements it came from, and notes."""

    measured = measure(steps)
    thresholds, notes = fit_pinch_thresholds(measured, packaged_pinch_thresholds())
    return {"pinch_thresholds": thresholds}, measured, notes


def with_settings(base_config: dict, settings: dict) -> dict:
    from dex_teleop.retargeting.retargeter import apply_operator_config

    return apply_operator_config(base_config, {"retarget": settings})


def _point_to_segment(points: np.ndarray, start: np.ndarray, end: np.ndarray) -> np.ndarray:
    along = end - start
    t = np.clip(np.sum((points - start) * along, axis=-1) / (np.sum(along * along, axis=-1) + 1e-12), 0.0, 1.0)
    return np.linalg.norm(points - (start + t[..., None] * along), axis=-1)


def evaluate(config: dict, steps: list[StepData], hand_side: str = "right") -> dict:
    """Run the landmark retargeter with ``config`` over the steps (each from rest, at the recorded times) and score
    what we otherwise judge by eye. Distances in mm, angles in degrees. Keys:

    - ``pinch_touch``: per finger, over the held touches of 'pinches': the robot pads' median distance (+ apart,
      - sinking) and the share of frames touching (within 1 mm).
    - ``deepest_sinking``: per finger, the deepest the thumb pad sinks into that pad in any step.
    - ``stray_pinch_mode``: share of the frames of the steps without a tip pinch where pinch mode is partly on (not
      a fault in itself: in the key pinch it lines the thumb up with the index).
    - ``key_pinch``: in 'thumb_side', while the glove's thumb tip is within 20 mm of the side of the index middle
      segment: the glove's and the robot's median thumb tip to that segment.
    - ``index_pinch_bend``: the index PIP / DIP while it holds a touch, glove and robot (a round pinch bends both).
    - ``bending_r``: per finger (and thumb), the correlation of the glove's and the robot's summed flexion.
    - ``solve_ms``: median and 95th percentile per frame.
    """

    from dex_teleop.retargeting.contact import PadContactRefiner
    from dex_teleop.retargeting.retargeter import LandmarkRetargeter

    retargeter = LandmarkRetargeter("sharpa", config, hand_side)
    pads = retargeter.contact if retargeter.contact is not None else PadContactRefiner({}, hand_side=hand_side)
    optimizer = retargeter.optimizer
    names = [name.removeprefix(hand_side + "_") for name in retargeter.joint_names]
    thresholds = config["retarget"]["pinch_thresholds"]
    d2 = np.array([float(thresholds[f]["d2"]) for f in FINGERS]) * 10.0  # mm; pinch mode partly on below
    flexion = {
        "thumb": (("THUMB_MCP_FE", "THUMB_IP_FE"), ("thumb_MCP_FE", "thumb_IP")),
        **{
            f: (tuple(f"{f.upper()}_{p}" for p in ("MCP_FE", "PIP_FE", "DIP_FE")), tuple(f"{f}_{p}" for p in ("MCP_FE", "PIP", "DIP")))
            for f in FINGERS
        },
    }
    glove_bend = {f: [] for f in flexion}
    robot_bend = {f: [] for f in flexion}
    touch = {f: [] for f in FINGERS}
    sinking = np.zeros(len(FINGERS))
    stray = []
    key_glove, key_robot = [], []
    bend_glove, bend_robot = [], []
    times = []
    link_ids = optimizer.computed_link_indices
    for step in steps:
        kind = step.key.split("#")[0]
        retargeter.reset()
        commands = []
        for landmarks, timestamp in zip(step.landmarks_m, step.timestamps):
            start = time.perf_counter()
            commands.append(retargeter.retarget_landmarks(landmarks, timestamp=float(timestamp)))
            times.append(time.perf_counter() - start)
        commands = np.stack(commands)
        distances = np.stack([pads.pad_distances(q) for q in commands]) * 1000.0
        sinking = np.maximum(sinking, -distances.min(axis=0))
        for finger, (glove_angles, robot_joints) in flexion.items():
            glove_bend[finger].append(step.angles_rad[:, [ANGLE_NAMES.index(a) for a in glove_angles]].sum(axis=1))
            robot_bend[finger].append(commands[:, [names.index(j) for j in robot_joints]].sum(axis=1))
        gaps = tip_gaps_mm(step.landmarks_m)
        if kind == PINCH_STEP:
            held = held_touches(step)
            for j, finger in enumerate(FINGERS):
                touch[finger].append(distances[held[:, j], j])
            index_held = held[:, 0]
            bend_glove.append(np.degrees(step.angles_rad[index_held][:, [ANGLE_NAMES.index("INDEX_PIP_FE"), ANGLE_NAMES.index("INDEX_DIP_FE")]]))
            bend_robot.append(np.degrees(commands[index_held][:, [names.index("index_PIP"), names.index("index_DIP")]]))
        elif kind in NON_PINCH_STEPS:
            stray.append(np.any(gaps < d2[None, :], axis=1))
        if kind == "thumb_side":
            lm = step.landmarks_m
            glove_side = _point_to_segment(lm[:, _THUMB_TIP], lm[:, 6], lm[:, 7]) * 1000.0
            points = np.stack(
                [optimizer.robot.compute_points_batch(q, link_ids, optimizer.computed_link_offsets) for q in commands]
            )
            robot_side = _point_to_segment(
                points[:, optimizer.task_indices[0]],
                points[:, optimizer.link3_indices[1]],
                points[:, optimizer.link4_indices[1]],
            ) * 1000.0
            pressed = glove_side < 20.0
            key_glove.append(glove_side[pressed])
            key_robot.append(robot_side[pressed])

    def _median(chunks):
        values = np.concatenate(chunks) if chunks else np.zeros(0)
        return round(float(np.median(values, axis=0)), 1) if len(values) else None

    result = {
        "pinch_touch": {},
        "deepest_sinking": {f: round(float(max(s, 0.0)), 1) for f, s in zip(FINGERS, sinking)},
        "stray_pinch_mode": round(float(np.mean(np.concatenate(stray))), 3) if stray else None,
        "key_pinch": {"glove": _median(key_glove), "robot": _median(key_robot)},
        "index_pinch_bend": None,
        "bending_r": {},
        "solve_ms": {
            "median": round(1000.0 * float(np.median(times)), 1),
            "p95": round(1000.0 * float(np.percentile(times, 95)), 1),
        },
    }
    for finger in FINGERS:
        values = np.concatenate(touch[finger]) if touch[finger] else np.zeros(0)
        result["pinch_touch"][finger] = (
            {
                "median": round(float(np.median(values)), 1),
                "touching": round(float(np.mean(np.abs(values) <= 1.0)), 2),
            }
            if len(values)
            else None
        )
    if bend_glove and len(np.concatenate(bend_glove)):
        glove, robot = np.median(np.concatenate(bend_glove), axis=0), np.median(np.concatenate(bend_robot), axis=0)
        result["index_pinch_bend"] = {
            "glove": [round(float(v), 0) for v in glove],
            "robot": [round(float(v), 0) for v in robot],
        }
    for finger in flexion:
        glove, robot = np.concatenate(glove_bend[finger]), np.concatenate(robot_bend[finger])
        r = np.corrcoef(glove, robot)[0, 1] if glove.std() > 0 and robot.std() > 0 else float("nan")
        result["bending_r"][finger] = round(float(r), 2)
    return result


def report_lines(results: dict[str, dict]) -> list[str]:
    """``evaluate`` results side by side, one column per label."""

    labels = list(results)
    width = max(14, *(len(label) + 2 for label in labels))

    def row(title, values):
        return f"  {title:42s}" + "".join(f"{value:>{width}s}" for value in values)

    def fmt(value, spec="{:+.1f}"):
        return "-" if value is None else spec.format(value)

    lines = [row("", labels)]
    lines.append("Pinches, held touches: robot pads apart (+) / sinking (-), mm; share touching (within 1 mm)")
    for finger in FINGERS:
        cells = []
        for label in labels:
            touch = results[label]["pinch_touch"][finger]
            cells.append("-" if touch is None else f"{touch['median']:+.1f} ({100 * touch['touching']:.0f}%)")
        lines.append(row(f"  {finger}", cells))
    lines.append("Deepest the thumb pad sinks into each pad, any step, mm")
    for finger in FINGERS:
        lines.append(row(f"  {finger}", [fmt(results[label]["deepest_sinking"][finger], "{:.1f}") for label in labels]))
    lines.append(
        row(
            "Pinch mode partly on, other guided steps",
            [fmt(None if results[label]["stray_pinch_mode"] is None else 100 * results[label]["stray_pinch_mode"], "{:.0f}%") for label in labels],
        )
    )
    lines.append(
        row(
            "Key pinch: thumb tip to index side, mm (glove)",
            [f"{fmt(results[label]['key_pinch']['robot'], '{:.1f}')} ({fmt(results[label]['key_pinch']['glove'], '{:.1f}')})" for label in labels],
        )
    )
    lines.append(
        row(
            "Index PIP/DIP holding a pinch, deg (glove)",
            [
                "-"
                if results[label]["index_pinch_bend"] is None
                else "{:.0f}/{:.0f} ({:.0f}/{:.0f})".format(
                    *results[label]["index_pinch_bend"]["robot"], *results[label]["index_pinch_bend"]["glove"]
                )
                for label in labels
            ],
        )
    )
    lines.append("Bending follows the glove (correlation of summed flexion)")
    for finger in ("thumb", *FINGERS):
        lines.append(row(f"  {finger}", [fmt(results[label]["bending_r"][finger], "{:.2f}") for label in labels]))
    lines.append(
        row(
            "Solve, ms per frame: median / p95",
            [f"{results[label]['solve_ms']['median']:.1f} / {results[label]['solve_ms']['p95']:.1f}" for label in labels],
        )
    )
    return lines


def operator_file(settings: dict, record: dict) -> dict:
    """The operator file: ``retarget`` (what ``--retarget-config`` lays over configs/sharpa.yaml) and a record."""

    return {"retarget": deepcopy(settings), "calibration": deepcopy(record)}


def write_operator_file(path, settings: dict, record: dict, *, written_by: str) -> None:
    import yaml

    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(
        f"# Glove teleoperation (--retargeter adaptive) settings for one operator, calibrated by {written_by};\n"
        "# laid over configs/sharpa.yaml by --retarget-config (launch_hand_bench.py, launch_og.py,\n"
        "# fit_joint_table.py --reteach).\n"
        + yaml.safe_dump(_plain(operator_file(settings, record)), sort_keys=False, default_flow_style=None)
    )


def threshold_lines(measured: dict, before: dict, after: dict) -> list[str]:
    """The measurements and the pinch thresholds they set, before -> after, as printed after a calibration."""

    lines = [
        "Per finger: the glove's thumb tip to fingertip gap while you touch (90th percentile of the held frames),",
        "the closest the other guided movements come, and the pinch thresholds (d1: fully on below, d2: off beyond), mm:",
    ]
    for finger in FINGERS:
        m, old, new = measured[finger], before[finger], after[finger]
        touch = "-" if m["touch_gap_mm"] is None else f"{m['touch_gap_mm']:.1f}"
        clear = "-" if m["clearance_mm"] is None else f"{m['clearance_mm']:.1f}"
        lines.append(
            f"  {finger:6s} touch {touch:>5s} ({m['held_frames']:3d} frames)  others {clear:>5s}  "
            f"d1/d2 {10 * float(old['d1']):.1f}/{10 * float(old['d2']):.1f} -> "
            f"{10 * float(new['d1']):.1f}/{10 * float(new['d2']):.1f}"
        )
    return lines


def _plain(value):
    """numpy scalars and tuples as plain YAML."""

    if isinstance(value, dict):
        return {str(k): _plain(v) for k, v in value.items()}
    if isinstance(value, (list, tuple)):
        return [_plain(v) for v in value]
    if isinstance(value, np.generic):
        return value.item()
    return value


__all__ = [
    "FINGERS",
    "NON_PINCH_STEPS",
    "PINCH_STEP",
    "evaluate",
    "fit_pinch_thresholds",
    "held_touches",
    "measure",
    "operator_file",
    "operator_settings",
    "packaged_pinch_thresholds",
    "report_lines",
    "threshold_lines",
    "tip_gaps_mm",
    "with_settings",
    "write_operator_file",
]
