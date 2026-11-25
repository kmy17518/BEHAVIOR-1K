"""Per-operator calibration of the joint table, taught by glove teleoperation (``--calibrate-joints``).

Glove teleoperation already works: MANUS calibrates the glove to the operator, and the landmark retargeter (the
``adaptive`` backend) turns the glove skeleton into Sharpa commands that pinch, oppose and keep the fingers apart.
The calibration learns that behaviour for the joint table. While the operator goes through a guided sequence of
movements, the robot follows glove teleoperation and every frame's 20 glove angles are paired with the Sharpa command
glove teleoperation sent. The table's coefficients are then refitted to reproduce those commands (the ones the
starting table uses, plus the thumb rows' products ``THUMB_PRODUCT_TERMS``, pulled lightly toward it). The joint table
then needs no glove skeleton: the EMG decoder outputs the same 20 angles, so the same file serves
``--hand-source dexemg``. The last millimetres of a pinch come from the joint retargeter's contact step
(``retargeting/contact.py``), not from the table.
"""

from __future__ import annotations

from copy import deepcopy
from dataclasses import dataclass
import datetime as _dt
import math
from pathlib import Path
from typing import Any

import numpy as np

from dex_teleop.emg.hand_model import ANGLE_NAMES
from dex_teleop.retargeting.optimizer import LPFilter

# Ridge toward the starting table; every step's frames weigh 1 in total. On thumb_poses_1124_213815.hdf5 (8 steps,
# one angle per thumb joint) 1e-3 and 1e-2 were alike (MAE against glove teleoperation, fingers / thumb, deg:
# 0.62 / 2.78 and 0.62 / 2.68; 1e-1: 0.66 / 3.91). With the thumb products (v3 calibration re-taught with pad facing,
# 2026-11-25, held out) the thumb's angle gains must move far from a table taught by the older glove teleoperation:
# thumb 2.51 deg at 1e-2, 1.85 deg at 1e-3 (fingers 1.69 / 1.68); products 1e-4 (1e-3: 2.60, 1e-5: 1.97).
DEFAULT_RIDGE_WEIGHT = 0.001
DEFAULT_RIDGE_OFFSET = 0.001  # unused since the inputs are centred: the constant is free
DEFAULT_RIDGE_PRODUCT = 1e-4  # per unit gain of an angle product (rad^2); see THUMB_PRODUCT_TERMS
# the finger rows' thumb products (finger_thumb_terms): v8 calibration, held out, touches index / middle / pinky of
# glove teleoperation's 129 / 78 / 72: 1e-4 106 / 67 / 71 with middle-ring 11.9 mm apart (glove teleoperation 14.8),
# 1e-3 123 / 50 / 71 at 13.7 mm, 1e-2 79 / 39 / 71
DEFAULT_RIDGE_FINGER_PRODUCT = 1e-3
HELD_OUT_SEGMENT_S = 1.0
HELD_OUT_FOLDS = 4


@dataclass(frozen=True)
class CalibrationStep:
    key: str
    instruction: str
    seconds: float
    display: tuple[str, ...] = ()  # DISPLAY_POSES the robot steps through; empty: it follows glove teleoperation
    pace_s: float = 1.3  # seconds per displayed pose


# What the robot hand shows during each step (Sharpa joint degrees): glove teleoperation's own poses for those
# movements, taken from the v6 calibration of 2026-11-25 re-taught with the thumb's backward bend forbidden and pad
# facing off (configs/sharpa.yaml): the median of the most extreme 10% of the step's frames, or for a pinch the frame
# whose pads are closest to just touching.
DISPLAY_POSES: dict[str, dict[str, float]] = {
    "open": {
        "index_MCP_FE": 6.9,
        "index_MCP_AA": 3.7,
        "index_PIP": 0.0,
        "index_DIP": 0.0,
        "middle_MCP_FE": 6.2,
        "middle_MCP_AA": 6.0,
        "middle_PIP": 0.0,
        "middle_DIP": 0.4,
        "pinky_CMC": 0.0,
        "pinky_MCP_FE": 10.9,
        "pinky_MCP_AA": 5.4,
        "pinky_PIP": 0.0,
        "pinky_DIP": 0.9,
        "ring_MCP_FE": 3.4,
        "ring_MCP_AA": 4.6,
        "ring_PIP": 0.0,
        "ring_DIP": 0.0,
        "thumb_CMC_FE": 3.0,
        "thumb_CMC_AA": 20.0,
        "thumb_MCP_FE": 20.1,
        "thumb_MCP_AA": 7.8,
        "thumb_IP": 0.0,
    },
    "spread": {
        "index_MCP_FE": -8.7,
        "index_MCP_AA": -11.6,
        "index_PIP": 0.0,
        "index_DIP": 0.0,
        "middle_MCP_FE": -10.0,
        "middle_MCP_AA": 8.2,
        "middle_PIP": 4.1,
        "middle_DIP": 0.0,
        "pinky_CMC": 0.0,
        "pinky_MCP_FE": 25.9,
        "pinky_MCP_AA": 18.0,
        "pinky_PIP": 0.1,
        "pinky_DIP": 2.0,
        "ring_MCP_FE": -2.1,
        "ring_MCP_AA": 20.0,
        "ring_PIP": 0.0,
        "ring_DIP": 0.0,
        "thumb_CMC_FE": 7.0,
        "thumb_CMC_AA": 6.5,
        "thumb_MCP_FE": 0.0,
        "thumb_MCP_AA": 9.3,
        "thumb_IP": 0.0,
    },
    "fist": {
        "index_MCP_FE": 42.9,
        "index_MCP_AA": -8.2,
        "index_PIP": 100.0,
        "index_DIP": 50.0,
        "middle_MCP_FE": 68.5,
        "middle_MCP_AA": -11.2,
        "middle_PIP": 88.1,
        "middle_DIP": 74.3,
        "pinky_CMC": 15.0,
        "pinky_MCP_FE": 61.2,
        "pinky_MCP_AA": 0.3,
        "pinky_PIP": 100.0,
        "pinky_DIP": 39.3,
        "ring_MCP_FE": 70.8,
        "ring_MCP_AA": -6.0,
        "ring_PIP": 100.0,
        "ring_DIP": 79.0,
        "thumb_CMC_FE": 8.6,
        "thumb_CMC_AA": 20.0,
        "thumb_MCP_FE": 17.2,
        "thumb_MCP_AA": -1.8,
        "thumb_IP": 27.6,
    },
    "tabletop": {
        "index_MCP_FE": 74.7,
        "index_MCP_AA": -3.7,
        "index_PIP": 3.5,
        "index_DIP": 22.1,
        "middle_MCP_FE": 77.1,
        "middle_MCP_AA": -3.5,
        "middle_PIP": 0.0,
        "middle_DIP": 21.7,
        "pinky_CMC": 14.7,
        "pinky_MCP_FE": 64.4,
        "pinky_MCP_AA": 0.2,
        "pinky_PIP": 15.3,
        "pinky_DIP": 26.7,
        "ring_MCP_FE": 81.4,
        "ring_MCP_AA": -11.6,
        "ring_PIP": 0.1,
        "ring_DIP": 26.6,
        "thumb_CMC_FE": -6.1,
        "thumb_CMC_AA": 18.3,
        "thumb_MCP_FE": 0.0,
        "thumb_MCP_AA": 9.6,
        "thumb_IP": 0.0,
    },
    "claw": {
        "index_MCP_FE": -10.0,
        "index_MCP_AA": -2.6,
        "index_PIP": 81.8,
        "index_DIP": 18.2,
        "middle_MCP_FE": -10.0,
        "middle_MCP_AA": 5.5,
        "middle_PIP": 77.8,
        "middle_DIP": 56.0,
        "pinky_CMC": 15.0,
        "pinky_MCP_FE": 4.7,
        "pinky_MCP_AA": 1.6,
        "pinky_PIP": 73.6,
        "pinky_DIP": 3.0,
        "ring_MCP_FE": -9.9,
        "ring_MCP_AA": 10.2,
        "ring_PIP": 99.9,
        "ring_DIP": 44.7,
        "thumb_CMC_FE": -9.7,
        "thumb_CMC_AA": 13.2,
        "thumb_MCP_FE": 0.0,
        "thumb_MCP_AA": 3.8,
        "thumb_IP": 0.0,
    },
    "thumb_out": {
        "index_MCP_FE": -10.0,
        "index_MCP_AA": -1.9,
        "index_PIP": 0.0,
        "index_DIP": 0.0,
        "middle_MCP_FE": -10.0,
        "middle_MCP_AA": 8.0,
        "middle_PIP": 0.0,
        "middle_DIP": 1.4,
        "pinky_CMC": 0.0,
        "pinky_MCP_FE": 9.5,
        "pinky_MCP_AA": 4.9,
        "pinky_PIP": 4.8,
        "pinky_DIP": 4.0,
        "ring_MCP_FE": -7.7,
        "ring_MCP_AA": 7.3,
        "ring_PIP": 2.6,
        "ring_DIP": 2.1,
        "thumb_CMC_FE": -7.8,
        "thumb_CMC_AA": 16.7,
        "thumb_MCP_FE": 0.0,
        "thumb_MCP_AA": -2.5,
        "thumb_IP": 0.0,
    },
    "thumb_across": {
        "index_MCP_FE": -10.0,
        "index_MCP_AA": -3.9,
        "index_PIP": 0.0,
        "index_DIP": 0.0,
        "middle_MCP_FE": -10.0,
        "middle_MCP_AA": 10.2,
        "middle_PIP": 0.0,
        "middle_DIP": 0.0,
        "pinky_CMC": 0.0,
        "pinky_MCP_FE": 6.7,
        "pinky_MCP_AA": 4.6,
        "pinky_PIP": 4.8,
        "pinky_DIP": 0.0,
        "ring_MCP_FE": -10.0,
        "ring_MCP_AA": 8.6,
        "ring_PIP": 3.7,
        "ring_DIP": 0.0,
        "thumb_CMC_FE": 55.2,
        "thumb_CMC_AA": 20.0,
        "thumb_MCP_FE": 43.1,
        "thumb_MCP_AA": -13.8,
        "thumb_IP": 57.9,
    },
    "pinch_index": {
        "index_MCP_FE": 47.2,
        "index_MCP_AA": -12.0,
        "index_PIP": 47.4,
        "index_DIP": 20.7,
        "middle_MCP_FE": 20.7,
        "middle_MCP_AA": -0.9,
        "middle_PIP": 1.8,
        "middle_DIP": 6.4,
        "pinky_CMC": 0.9,
        "pinky_MCP_FE": 19.1,
        "pinky_MCP_AA": 5.0,
        "pinky_PIP": 3.4,
        "pinky_DIP": 6.2,
        "ring_MCP_FE": 13.3,
        "ring_MCP_AA": 1.8,
        "ring_PIP": 0.8,
        "ring_DIP": 7.0,
        "thumb_CMC_FE": 38.7,
        "thumb_CMC_AA": 6.2,
        "thumb_MCP_FE": 23.3,
        "thumb_MCP_AA": -15.6,
        "thumb_IP": 11.9,
    },
    "pinch_middle": {
        "index_MCP_FE": 17.6,
        "index_MCP_AA": -10.9,
        "index_PIP": 4.9,
        "index_DIP": 7.7,
        "middle_MCP_FE": 65.4,
        "middle_MCP_AA": -19.4,
        "middle_PIP": 15.5,
        "middle_DIP": 28.2,
        "pinky_CMC": 0.6,
        "pinky_MCP_FE": 34.9,
        "pinky_MCP_AA": 2.1,
        "pinky_PIP": 0.9,
        "pinky_DIP": 6.3,
        "ring_MCP_FE": 47.6,
        "ring_MCP_AA": -16.5,
        "ring_PIP": 0.7,
        "ring_DIP": 19.2,
        "thumb_CMC_FE": 35.7,
        "thumb_CMC_AA": -3.9,
        "thumb_MCP_FE": 56.3,
        "thumb_MCP_AA": -17.8,
        "thumb_IP": 0.5,
    },
    "pinch_ring": {
        "index_MCP_FE": -2.8,
        "index_MCP_AA": -8.1,
        "index_PIP": 10.5,
        "index_DIP": 0.8,
        "middle_MCP_FE": 17.4,
        "middle_MCP_AA": -2.0,
        "middle_PIP": 2.0,
        "middle_DIP": 5.8,
        "pinky_CMC": 0.0,
        "pinky_MCP_FE": 27.8,
        "pinky_MCP_AA": 1.2,
        "pinky_PIP": 0.4,
        "pinky_DIP": 2.5,
        "ring_MCP_FE": 75.4,
        "ring_MCP_AA": -20.0,
        "ring_PIP": 8.2,
        "ring_DIP": 19.3,
        "thumb_CMC_FE": 72.3,
        "thumb_CMC_AA": 2.9,
        "thumb_MCP_FE": 33.3,
        "thumb_MCP_AA": -20.0,
        "thumb_IP": 0.0,
    },
    "pinch_pinky": {
        "index_MCP_FE": 6.7,
        "index_MCP_AA": -6.2,
        "index_PIP": 3.6,
        "index_DIP": 3.3,
        "middle_MCP_FE": 7.7,
        "middle_MCP_AA": 5.0,
        "middle_PIP": 6.1,
        "middle_DIP": 6.3,
        "pinky_CMC": 14.4,
        "pinky_MCP_FE": 37.4,
        "pinky_MCP_AA": -13.3,
        "pinky_PIP": 48.0,
        "pinky_DIP": 22.1,
        "ring_MCP_FE": 39.7,
        "ring_MCP_AA": -17.0,
        "ring_PIP": 28.7,
        "ring_DIP": 20.0,
        "thumb_CMC_FE": 69.3,
        "thumb_CMC_AA": -1.6,
        "thumb_MCP_FE": 51.0,
        "thumb_MCP_AA": -19.5,
        "thumb_IP": 9.5,
    },
    "key_pinch": {
        "index_MCP_FE": 21.5,
        "index_MCP_AA": -11.1,
        "index_PIP": 0.1,
        "index_DIP": 2.8,
        "middle_MCP_FE": -1.4,
        "middle_MCP_AA": 0.9,
        "middle_PIP": 0.0,
        "middle_DIP": 0.0,
        "pinky_CMC": 0.0,
        "pinky_MCP_FE": 13.6,
        "pinky_MCP_AA": 5.8,
        "pinky_PIP": 0.0,
        "pinky_DIP": 4.3,
        "ring_MCP_FE": -2.2,
        "ring_MCP_AA": 6.7,
        "ring_PIP": 0.0,
        "ring_DIP": 0.0,
        "thumb_CMC_FE": 5.7,
        "thumb_CMC_AA": 20.0,
        "thumb_MCP_FE": 19.8,
        "thumb_MCP_AA": 8.3,
        "thumb_IP": 4.5,
    },
}


CALIBRATION_STEPS: tuple[CalibrationStep, ...] = (
    CalibrationStep(
        "open", "Open hand: fingers straight and together, thumb along the index finger. Hold still.", 4.0, ("open",)
    ),
    CalibrationStep(
        "spread",
        "Spread and close: spread the fingers wide, then bring them together, with the robot hand.",
        8.0,
        ("open", "spread"),
    ),
    CalibrationStep(
        "fist", "Fist: curl all fingers into a tight fist, then open, with the robot hand.", 8.0, ("open", "fist")
    ),
    CalibrationStep(
        "knuckles_claw",
        "Knuckles and claw: bend only at the knuckles with the fingers straight, open, then curl only the outer joints "
        "(a claw), open, with the robot hand.",
        8.0,
        ("open", "tabletop", "open", "claw"),
        1.0,
    ),
    CalibrationStep(
        "thumb_sweep",
        "Thumb sweep: fingers relaxed; move the thumb out to the side, then across the palm to the base of the little "
        "finger, with the robot hand.",
        8.0,
        ("thumb_out", "thumb_across"),
    ),
    CalibrationStep(
        "thumb_side",
        "Key pinch: press the thumb pad on the side of the index finger (its middle segment), release, with the robot "
        "hand.",
        8.0,
        ("open", "key_pinch"),
    ),
    CalibrationStep(
        "pinches",
        "Fingertip pinches: touch the thumb tip to the index, middle, ring and little fingertips in turn, with the "
        "robot hand.",
        12.0,
        ("pinch_index", "pinch_middle", "pinch_ring", "pinch_pinky"),
        1.5,
    ),
    CalibrationStep(
        "free",
        "Free: move the fingers and the thumb freely; grasp imaginary objects of different sizes. "
        "The robot hand follows you.",
        10.0,
    ),
)


def display_pose(name: str, joint_names: tuple[str, ...], side: str = "right") -> np.ndarray:
    """A DISPLAY_POSES entry as joint positions (radians) in ``joint_names`` order."""

    pose = DISPLAY_POSES[name]
    return np.radians([pose[joint.removeprefix(side + "_")] for joint in joint_names])


@dataclass
class StepData:
    key: str
    timestamps: np.ndarray  # (n,) s, source capture time
    angles_rad: np.ndarray  # (n, 20) glove angles, decoder order
    targets_rad: np.ndarray  # (n, J) the teacher's command, the table's joint order
    landmarks_m: np.ndarray | None = None  # (n, 21, 3) the glove skeleton (MediaPipe-21, wrist frame): re-teaching


class TeacherCalibrationSession:
    """The step sequence; the launcher feeds it (angles, teacher command) pairs and prints its messages.

    ``request_capture`` (SPACE) starts a step: ``settle_s`` to get ready, then the step's movement window.
    ``redo`` (R) restarts the running step, or steps back one when none is running. With ``auto`` (headless) every
    step starts by itself.
    """

    def __init__(
        self,
        steps: tuple[CalibrationStep, ...] = CALIBRATION_STEPS,
        *,
        settle_s: float = 1.0,
        auto: bool = False,
        minimum_samples: int = 20,
    ) -> None:
        self.steps = steps
        self.settle_s, self.auto, self.minimum_samples = float(settle_s), bool(auto), int(minimum_samples)
        self.data: dict[str, StepData] = {}
        self.index = 0
        self._started: float | None = None
        self._buffer: list[tuple[float, np.ndarray, np.ndarray, np.ndarray | None]] = []
        self._last_timestamp: float | None = None
        self._shown_at: float | None = None
        self._go_announced = False

    @property
    def finished(self) -> bool:
        return self.index >= len(self.steps)

    @property
    def current_step(self) -> CalibrationStep | None:
        return None if self.finished else self.steps[self.index]

    @property
    def capturing(self) -> bool:
        return self._started is not None

    def prompt(self) -> str:
        step = self.current_step
        if step is None:
            return "Calibration movements done."
        start = "starts by itself" if self.auto else "press SPACE to start"
        return (
            f"Step {self.index + 1}/{len(self.steps)} '{step.key}' ({step.seconds:g} s): {step.instruction} "
            f"[{start}; R redoes a step]"
        )

    def request_capture(self, now: float) -> str | None:
        if self.finished or self.capturing:
            return None
        self._started = now
        self._buffer = []
        self._go_announced = False
        return f"Get ready... '{self.current_step.key}' starts in {self.settle_s:g} s"

    def redo(self) -> str:
        self._go_announced = False
        if self.capturing:
            self._started = None
            self._buffer = []
        elif self.index > 0:
            self.index -= 1
            self.data.pop(self.steps[self.index].key, None)
        self._shown_at = None
        return self.prompt()

    def display(self, now: float, joint_names: tuple[str, ...]) -> np.ndarray | None:
        """The pose the robot hand shows now (radians), or None when it should follow glove teleoperation: the
        step's first pose until its movement starts, then each of its poses for ``pace_s`` in turn."""

        step = self.current_step
        if step is None or not step.display:
            return None
        shown = 0
        if self._started is not None and now - self._started >= self.settle_s:
            shown = int((now - self._started - self.settle_s) // step.pace_s) % len(step.display)
        return display_pose(step.display[shown], joint_names)

    def observe(
        self,
        angles: np.ndarray | None,
        target: np.ndarray,
        timestamp: float,
        now: float,
        landmarks: np.ndarray | None = None,
    ) -> None:
        """One frame (``landmarks``: the glove skeleton, kept so the step can be re-taught); a frame seen on several
        simulator steps counts once, and only frames inside the movement window are kept."""

        if angles is None or (self._last_timestamp is not None and timestamp <= self._last_timestamp):
            return
        self._last_timestamp = timestamp
        if self._started is None:
            return
        elapsed = now - self._started
        if self.settle_s <= elapsed < self.settle_s + self.current_step.seconds:
            self._buffer.append(
                (
                    float(timestamp),
                    np.asarray(angles, dtype=np.float64),
                    np.asarray(target, dtype=np.float64),
                    None if landmarks is None else np.asarray(landmarks, dtype=np.float64),
                )
            )

    def update(self, now: float) -> list[str]:
        messages: list[str] = []
        if self.finished:
            return messages
        if self._shown_at is None:
            self._shown_at = now
        if self.auto and not self.capturing and now - self._shown_at >= 1.0:
            message = self.request_capture(now)
            if message:
                messages.append(message)
        if not self.capturing:
            return messages
        step = self.current_step
        elapsed = now - self._started
        if self.settle_s <= elapsed and not self._go_announced:
            messages.append(f"Go: {step.instruction}")
            self._go_announced = True
        if elapsed < self.settle_s + step.seconds:
            return messages
        self._go_announced = False
        self._started = None
        self._shown_at = now
        if len(self._buffer) < self.minimum_samples:
            messages.append(
                f"Only {len(self._buffer)} frames during '{step.key}' (need {self.minimum_samples}); is the glove "
                "streaming? Press SPACE to do it again."
            )
            return messages
        timestamps, angles, targets, landmarks = zip(*self._buffer)
        self.data[step.key] = StepData(
            step.key,
            np.asarray(timestamps),
            np.stack(angles),
            np.stack(targets),
            None if any(item is None for item in landmarks) else np.stack(landmarks),
        )
        self.index += 1
        messages.append(f"Recorded '{step.key}': {len(timestamps)} frames")
        messages.append(self.prompt())
        return messages


_THUMB_ANGLES = ("THUMB_CMC_FE", "THUMB_CMC_AA", "THUMB_MCP_FE", "THUMB_IP_FE")
_FINGER_FLEXION = tuple(f"{f}_{p}" for f in ("INDEX", "MIDDLE", "RING", "PINKY") for p in ("MCP_FE", "PIP_FE"))
# Products every thumb row may use (calibration adds them when the starting table has none): the thumb's angles with
# each other and with the fingers' flexion. A pad-facing pinch puts the thumb in a different pose for every finger,
# which one linear formula of the angles cannot follow (v3 calibration of 2026-11-24, held-out thumb error 6.1 deg
# linear, 1.6 deg with these).
THUMB_PRODUCT_TERMS = tuple(
    [f"{a}*{b}" for i, a in enumerate(_THUMB_ANGLES) for b in _THUMB_ANGLES[i:]]
    + [f"{a}*{b}" for a in _THUMB_ANGLES for b in _FINGER_FLEXION]
)


# What every finger row (flexion and spread, not pinky_CMC) may also use: the thumb's angles, and their products with
# the finger's own knuckle flexion, middle-joint flexion and spread. Glove teleoperation tilts and curls a finger toward
# the thumb when they pinch, which the finger's own angles do not show (v8 calibration of 2026-11-25, held out: the
# middle pinch touched in 1 of glove teleoperation's 78 frames without these, 50 with them; pinky 2 -> 71 of 72).
def finger_thumb_terms(finger: str) -> tuple[tuple[str, ...], tuple[str, ...]]:
    """(angles, products) a ``finger`` row may add: the thumb's 4 angles and their products with the finger's own."""

    own = tuple(f"{finger.upper()}_{part}" for part in ("MCP_FE", "PIP_FE", "MCP_AA"))
    return _THUMB_ANGLES, tuple(f"{thumb}*{mine}" for thumb in _THUMB_ANGLES for mine in own)


def _row_inputs(entry: dict) -> tuple[dict[str, float], dict[str, float], float]:
    entry = dict(entry or {})
    if "angles" in entry:
        gains = {angle: float(gain) for angle, gain in (entry["angles"] or {}).items()}
    elif entry.get("angle") is not None:
        gains = {entry["angle"]: float(entry.get("gain", 1.0))}
    else:
        gains = {}
    products = {str(term): float(gain) for term, gain in (entry.get("products") or {}).items()}
    return gains, products, math.radians(float(entry.get("offset_deg", 0.0)))


def _filtered(step: StepData, alpha: float, reference_hz: float) -> np.ndarray:
    """The step's angles through the same low-pass the teacher and the joint table apply to their output, so a
    linear table fits the teacher's smoothed command without a lag."""

    lp = LPFilter(alpha, reference_period=1.0 / reference_hz)
    return np.stack([lp.next(a, t) for a, t in zip(step.angles_rad, step.timestamps)])


def _solve(x, y, weights, prior, penalty, low, high):
    """Weighted ridge toward ``prior``; the last column of ``x`` is the constant. The inputs are centred first, so
    the constant is free and a pull on it (the last entry of ``penalty``) does not hold back the gains."""

    keep = np.ones(len(y), dtype=bool)
    theta = prior
    for _ in range(5):  # a target at a joint limit only needs the prediction past that limit
        w = weights[keep] / weights[keep].sum()
        inputs, target = x[keep, :-1], y[keep]
        mean_x, mean_y = w @ inputs, float(w @ target)
        centred = inputs - mean_x
        gram = centred.T @ (centred * w[:, None]) * weights[keep].sum()
        rhs = centred.T @ ((target - mean_y) * w) * weights[keep].sum()
        slopes = np.linalg.solve(gram + penalty[:-1, :-1], rhs + penalty[:-1, :-1] @ prior[:-1])
        theta = np.append(slopes, mean_y - mean_x @ slopes)
        prediction = x @ theta
        new_keep = ~(
            (np.isclose(y, low, atol=1e-4) & (prediction <= low))
            | (np.isclose(y, high, atol=1e-4) & (prediction >= high))
        )
        if np.array_equal(new_keep, keep):
            break
        keep = new_keep
    return theta


def fit_joint_table_to_teacher(
    base_config: dict,
    joint_names: tuple[str, ...],
    steps: list[StepData],
    *,
    lower: np.ndarray,
    upper: np.ndarray,
    side: str = "right",
    ridge_weight: float = DEFAULT_RIDGE_WEIGHT,
    ridge_offset: float = DEFAULT_RIDGE_OFFSET,
    ridge_product: float = None,
    ridge_finger_product: float = None,
    thumb_products: bool = True,
    metadata: dict[str, Any] | None = None,
) -> tuple[dict, dict[str, np.ndarray]]:
    """Refit the coefficients the base table uses so the glove angles reproduce the teacher's commands.

    Every step weighs the same in total (a long step cannot drown a short one). Returns the new table (same schema,
    with a ``calibration`` section) and the predictions of the fit and of held-out fits (``"fit"``, ``"held_out"``,
    ``"targets"``: (n, J) radians, rows in the order of ``steps``). Held out: every step is cut into 1 s segments dealt
    to ``HELD_OUT_FOLDS`` folds, each fold predicted by a fit without it (holding out a whole step would ask for a
    movement the fit never saw, e.g. every pinch).
    """

    if not steps:
        raise ValueError("no calibration steps recorded")
    retarget = dict(base_config.get("retarget") or {})
    alpha, reference_hz = float(retarget.get("lp_alpha", 0.2)), float(retarget.get("lp_reference_hz", 60.0))
    angles = np.concatenate([_filtered(step, alpha, reference_hz) for step in steps])
    targets = np.concatenate([step.targets_rad for step in steps])
    fold_of = np.concatenate(
        [
            np.floor((step.timestamps - step.timestamps[0]) / HELD_OUT_SEGMENT_S).astype(int) % HELD_OUT_FOLDS
            for step in steps
        ]
    )
    weights = np.concatenate([np.full(len(step.timestamps), 1.0 / len(step.timestamps)) for step in steps])
    config = deepcopy(base_config)
    fit = np.zeros_like(targets)
    held_out = np.zeros_like(targets)
    from dex_teleop.retargeting.joint import parse_product

    for k, name in enumerate(joint_names):
        gains, products, offset = _row_inputs(config["joints"][name])
        short_name = name.removeprefix(side + "_")
        finger = short_name.split("_")[0]
        if thumb_products and finger == "thumb" and gains:
            for term in THUMB_PRODUCT_TERMS:
                products.setdefault(term, 0.0)
        elif thumb_products and finger != "thumb" and short_name != "pinky_CMC" and gains:
            extra_angles, extra_products = finger_thumb_terms(finger)
            for angle in extra_angles:
                gains.setdefault(angle, 0.0)
            for term in extra_products:
                products.setdefault(term, 0.0)
        if not gains and not products:
            fit[:, k] = held_out[:, k] = np.clip(offset, lower[k], upper[k])
            continue
        inputs, terms = list(gains), list(products)
        pairs = [parse_product(term) for term in terms]
        x = np.column_stack(
            [angles[:, [ANGLE_NAMES.index(a) for a in inputs]]]
            + [angles[:, [i]] * angles[:, [j]] for i, j in pairs]
            + [np.ones((len(angles), 1))]
        )
        prior = np.array([*gains.values(), *products.values(), offset])
        if finger == "thumb":
            product_ridge = DEFAULT_RIDGE_PRODUCT if ridge_product is None else ridge_product
        else:
            product_ridge = DEFAULT_RIDGE_FINGER_PRODUCT if ridge_finger_product is None else ridge_finger_product
        penalty = np.diag([ridge_weight] * len(inputs) + [product_ridge] * len(terms) + [ridge_offset])
        theta = _solve(x, targets[:, k], weights, prior, penalty, lower[k], upper[k])
        fit[:, k] = np.clip(x @ theta, lower[k], upper[k])
        for fold in range(HELD_OUT_FOLDS):
            train = fold_of != fold
            if train.all() or not train.any():
                held_out[~train, k] = fit[~train, k]
                continue
            theta_f = _solve(x[train], targets[train, k], weights[train], prior, penalty, lower[k], upper[k])
            held_out[~train, k] = np.clip(x[~train] @ theta_f, lower[k], upper[k])
        row = {"angles": {angle: round(float(gain), 4) for angle, gain in zip(inputs, theta[: len(inputs)])}}
        if terms:
            row["products"] = {term: round(float(gain), 4) for term, gain in zip(terms, theta[len(inputs) : -1])}
        row["offset_deg"] = round(math.degrees(float(theta[-1])), 2)
        config["joints"][name] = row
    short = [name.removeprefix(side + "_") for name in joint_names]
    config["calibration"] = {
        "created": _dt.datetime.now().astimezone().isoformat(timespec="seconds"),
        "teacher": "glove teleoperation (landmark retargeter on the MANUS skeleton)",
        **(metadata or {}),
        "ridge": {
            "weight": ridge_weight,
            "thumb_products": DEFAULT_RIDGE_PRODUCT if ridge_product is None else ridge_product,
            "finger_products": DEFAULT_RIDGE_FINGER_PRODUCT if ridge_finger_product is None else ridge_finger_product,
        },
        "steps": {step.key: int(len(step.timestamps)) for step in steps},
        "error_vs_teacher_deg": {
            "fit": dict(zip(short, np.round(np.degrees(np.abs(fit - targets)).mean(0), 2).tolist())),
            "held_out": dict(zip(short, np.round(np.degrees(np.abs(held_out - targets)).mean(0), 2).tolist())),
        },
    }
    return config, {"fit": fit, "held_out": held_out, "targets": targets}


def hand_geometry(joint_names: tuple[str, ...], q: np.ndarray, urdf_path: str | Path) -> dict[str, float]:
    """Closest approaches over a sequence of Sharpa poses (mm, between link frames): thumb tip to every fingertip and
    to the side of the index (its middle segment), and neighbouring fingers to each other (middle segments)."""

    import pinocchio as pin

    model = pin.buildModelFromUrdf(str(urdf_path))
    data = model.createData()
    order = [list(joint_names).index(model.names[i]) for i in range(1, model.njoints)]
    frame = {name: model.getFrameId(name) for name in (f.name for f in model.frames)}
    pairs = {
        f"thumb tip - {f} tip": ("right_thumb_fingertip", f"right_{f}_fingertip")
        for f in ("index", "middle", "ring", "pinky")
    }
    pairs["thumb tip - index side"] = ("right_thumb_fingertip", "right_index_MP")
    pairs.update(
        {
            f"{a} - {b}": (f"right_{a}_MP", f"right_{b}_MP")
            for a, b in (("index", "middle"), ("middle", "ring"), ("ring", "pinky"))
        }
    )
    closest = {key: float("inf") for key in pairs}
    for pose in np.atleast_2d(q):
        pin.forwardKinematics(model, data, np.asarray(pose)[order])
        pin.updateFramePlacements(model, data)
        for key, (a, b) in pairs.items():
            distance = float(np.linalg.norm(data.oMf[frame[a]].translation - data.oMf[frame[b]].translation)) * 1000.0
            closest[key] = min(closest[key], distance)
    return closest


def save_pairs(path: str | Path, joint_names: tuple[str, ...], steps: list[StepData]) -> None:
    """Every recorded pair, and the glove skeleton when every step has it, to refit or re-teach later
    (``scripts/fit_joint_table.py``)."""

    arrays = dict(
        joint_names=np.asarray(joint_names),
        angle_names=np.asarray(ANGLE_NAMES),
        step_keys=np.asarray([step.key for step in steps]),
        step=np.concatenate([np.full(len(step.timestamps), k) for k, step in enumerate(steps)]),
        timestamps=np.concatenate([step.timestamps for step in steps]),
        angles_rad=np.concatenate([step.angles_rad for step in steps]),
        targets_rad=np.concatenate([step.targets_rad for step in steps]),
    )
    if all(step.landmarks_m is not None for step in steps):
        arrays["landmarks_m"] = np.concatenate([step.landmarks_m for step in steps])
    np.savez_compressed(path, **arrays)


def load_pairs(path: str | Path, joint_names: tuple[str, ...]) -> list[StepData]:
    data = np.load(path)
    if tuple(data["angle_names"]) != tuple(ANGLE_NAMES):
        raise ValueError(f"{path}: angle order differs from this version")
    columns = [list(data["joint_names"]).index(name) for name in joint_names]
    landmarks = data["landmarks_m"] if "landmarks_m" in data.files else None
    return [
        StepData(
            str(key),
            data["timestamps"][data["step"] == k],
            data["angles_rad"][data["step"] == k],
            data["targets_rad"][data["step"] == k][:, columns],
            None if landmarks is None else landmarks[data["step"] == k],
        )
        for k, key in enumerate(data["step_keys"])
    ]


def reteach(steps: list[StepData], teacher, joint_names: tuple[str, ...], progress=None) -> list[StepData]:
    """The steps with their targets recomputed from the glove skeleton by ``teacher`` (a landmark retargeter with
    the current settings, e.g. ``create_hand_retargeter("adaptive", "sharpa")``), frame by frame with the recorded
    times, as glove teleoperation would command them now. ``progress(done, total)`` is called every 500 frames."""

    missing = [step.key for step in steps if step.landmarks_m is None]
    if missing:
        raise ValueError(f"no glove skeleton to re-teach from in: {missing}")
    columns = [list(teacher.joint_names).index(name) for name in joint_names]
    total, done = sum(len(step.timestamps) for step in steps), 0
    taught = []
    for step in steps:
        teacher.reset()
        targets = []
        for landmarks, timestamp in zip(step.landmarks_m, step.timestamps):
            targets.append(np.asarray(teacher.retarget_landmarks(landmarks, timestamp=float(timestamp)))[columns])
            done += 1
            if progress is not None and done % 500 == 0:
                progress(done, total)
        taught.append(StepData(step.key, step.timestamps, step.angles_rad, np.stack(targets), step.landmarks_m))
    return taught


def pad_overlap(joint_names: tuple[str, ...], q: np.ndarray) -> dict[str, tuple[float, float]]:
    """How far the thumb pad sinks into each finger pad over a sequence of Sharpa poses: finger -> (deepest
    overlap in mm, share of poses overlapping by more than 2 mm), with the simulator's pad collision hulls."""

    import pinocchio as pin
    import yaml

    from dex_teleop.retargeting.retargeter import LandmarkRetargeter

    config_path = Path(__file__).resolve().parent / "configs" / "sharpa.yaml"
    config = yaml.safe_load(config_path.read_text())
    config.setdefault("retarget", {})["w_pad"] = 1.0  # loads the pad hulls
    config.pop("contact", None)  # only the optimizer's pad hulls are used
    optimizer = LandmarkRetargeter("sharpa", config, "right").optimizer
    hppfcl, model, data = optimizer._hppfcl, optimizer.robot.model, optimizer.robot.data
    order = [list(joint_names).index(name) for name in optimizer.robot.dof_joint_names]
    fingers = ("index", "middle", "ring", "pinky")
    depth = np.zeros((len(np.atleast_2d(q)), len(fingers)))
    for row, pose in enumerate(np.atleast_2d(q)):
        pin.forwardKinematics(model, data, np.asarray(pose)[order])
        pin.updateFramePlacements(model, data)
        placements = [data.oMf[frame] for frame in optimizer.pad_frame_ids]
        thumb = hppfcl.Transform3f(placements[0].rotation, placements[0].translation)
        for i in range(1, len(fingers) + 1):
            result = hppfcl.DistanceResult()
            finger = hppfcl.Transform3f(placements[i].rotation, placements[i].translation)
            hppfcl.distance(
                optimizer.pad_shapes[0], thumb, optimizer.pad_shapes[i], finger, optimizer._pad_request, result
            )
            depth[row, i - 1] = -result.min_distance * 1000.0
    return {
        name: (float(max(depth[:, k].max(), 0.0)), float((depth[:, k] > 2.0).mean())) for k, name in enumerate(fingers)
    }


def report_lines(
    config: dict, joint_names: tuple[str, ...], predictions: dict[str, np.ndarray], urdf_path, stride: int = 3
) -> list[str]:
    """The fit compared with glove teleoperation, as printed after a calibration or a refit: the closest approaches
    and how far the thumb pad sinks, for the table alone and, when the table has it, with its contact step (what the
    robot does), on every ``stride``-th frame."""

    targets, fitted = predictions["targets"], predictions["fit"]
    lines = []
    contact = dict(config.get("contact") or {})
    refined = None
    rows = np.arange(0, len(fitted), max(int(stride), 1))
    if contact.pop("enabled", False):
        from dex_teleop.retargeting.contact import PadContactRefiner

        refiner = PadContactRefiner(contact)
        refined = np.stack([refiner.refine(q) for q in fitted[rows]])
    columns = [("glove teleop", targets[rows]), ("table", fitted[rows])] + (
        [("table+contact", refined)] if refined is not None else []
    )
    approach = {label: hand_geometry(joint_names, q, urdf_path) for label, q in columns}
    pads = {label: pad_overlap(joint_names, q) for label, q in columns}
    header = "".join(f"{label:>18s}" for label, _ in columns)
    lines.append(f"Closest approach, mm (every {stride}th frame):{'':6s}" + header)
    for key in approach["glove teleop"]:
        lines.append(f"  {key:40s}" + "".join(f"{approach[label][key]:18.1f}" for label, _ in columns))
    lines.append("Thumb pad sinking into each finger pad, deepest mm (share of frames > 2 mm):")
    for finger in pads["glove teleop"]:
        lines.append(
            f"  {finger:40s}"
            + "".join(f"{pads[label][finger][0]:11.1f} ({100 * pads[label][finger][1]:4.1f}%)" for label, _ in columns)
        )
    return lines


__all__ = [
    "CALIBRATION_STEPS",
    "CalibrationStep",
    "DISPLAY_POSES",
    "display_pose",
    "THUMB_PRODUCT_TERMS",
    "finger_thumb_terms",
    "StepData",
    "TeacherCalibrationSession",
    "fit_joint_table_to_teacher",
    "hand_geometry",
    "load_pairs",
    "pad_overlap",
    "report_lines",
    "reteach",
    "save_pairs",
]
