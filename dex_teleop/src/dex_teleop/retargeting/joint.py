"""Direct joint-space retargeting (``--retargeter joint``): 20 human joint angles -> robot joints.

The landmark backends (``adaptive``, ``dexpilot``) need 21 landmark positions. The MANUS glove streams positions, but
the EMG decoder outputs joint angles (the glove's 20 MANUS ergonomics angles it was trained on), so the landmark path
needs a hand model to turn them into positions: emg2pose's generic hand, or a glove-fit model per operator. This
backend skips positions: every Sharpa joint is a weighted sum of human angles plus an offset (usually one angle;
the thumb mixes its four), clipped to the URDF limits. The table (``configs/sharpa_joint.yaml``) belongs to the robot
and is the same for every operator.

The angles come from the articulation sample's provenance:

- ``--hand-source dexemg``: ``angles_rad_json``, the decoder's 20 angles (decoder order, radians).
- ``--hand-source manus`` (python backend): ``ergonomics_deg``, the glove's 20 ergonomics angles (MANUS SDK 3.2
  order, degrees), reordered and converted exactly as the decoder's training labels were.
"""

from __future__ import annotations

from copy import deepcopy
import json
import math
from pathlib import Path
import time
from typing import Any, Mapping

import numpy as np
import yaml

from dex_teleop.emg.hand_model import ANGLE_NAMES, manus_ergonomics_to_decoder_rad
from dex_teleop.hands import get_hand_profile
from dex_teleop.retargeting.optimizer import BaseOptimizer, LPFilter
from dex_teleop.retargeting.robot import RobotWrapper
from dex_teleop.tracking.manus_python_bridge import ERGONOMICS_ORDER_VERSION
from dex_teleop.types import FusedHandObservation, HandFrame, RetargetedHandCommand

_RESOURCE_ROOT = Path(__file__).resolve().parent
DECODER_ANGLES_KEY = "angles_rad_json"  # dexemg bridge frames (dex_teleop.tracking.dexemg)
MANUS_ERGONOMICS_KEY = "ergonomics_deg"  # MANUS python sidecar (dex_teleop.tracking.manus)
MANUS_ORDER_KEY = "ergonomics_order_version"
# Hand sources whose samples carry the 20 angles.
JOINT_ANGLE_SOURCES = ("manus", "dexemg")


def angles_from_provenance(provenance: Mapping[str, Any] | None) -> np.ndarray | None:
    """The 20 human joint angles (decoder order, radians) one sample carries, or None when it carries none."""

    if not provenance:
        return None
    if DECODER_ANGLES_KEY in provenance:
        angles = np.asarray(json.loads(provenance[DECODER_ANGLES_KEY]), dtype=np.float64)
    elif MANUS_ERGONOMICS_KEY in provenance:
        order = provenance.get(MANUS_ORDER_KEY)
        if order and order != ERGONOMICS_ORDER_VERSION:
            raise ValueError(
                f"MANUS ergonomics in order {order!r}; the joint retargeter reads {ERGONOMICS_ORDER_VERSION!r}"
            )
        angles = manus_ergonomics_to_decoder_rad(json.loads(provenance[MANUS_ERGONOMICS_KEY]))
    else:
        return None
    if angles.size == 0:
        return None
    if angles.shape != (len(ANGLE_NAMES),) or not np.isfinite(angles).all():
        raise ValueError(f"expected {len(ANGLE_NAMES)} finite joint angles, got shape {angles.shape}")
    return angles


def parse_product(term: str, *, config_name: str = "table") -> tuple[int, int]:
    """``"THUMB_CMC_FE*INDEX_PIP_FE"`` -> the two angle indices (sorted; the same angle twice is a square)."""

    parts = [part.strip() for part in str(term).split("*")]
    if len(parts) != 2 or any(part not in ANGLE_NAMES for part in parts):
        raise ValueError(f"{config_name}: product {term!r} must be two of {ANGLE_NAMES} joined by '*'")
    first, second = sorted(ANGLE_NAMES.index(part) for part in parts)
    return first, second


def _adaptive_retarget_config() -> dict:
    """The ``retarget`` section of glove teleoperation's configs/sharpa.yaml."""

    with (_RESOURCE_ROOT / "configs" / "sharpa.yaml").open("r", encoding="utf-8") as stream:
        return dict((yaml.safe_load(stream) or {}).get("retarget") or {})


def with_contact_pull(config: dict) -> dict:
    """A copy of a table's config with the contact step on and its slow pull of near pads turned on."""

    config = deepcopy(config)
    contact = dict(config.get("contact") or {})
    contact.update(enabled=True, attract=True)
    config["contact"] = contact
    return config


def default_joint_table(hand_model: str = "sharpa") -> Path:
    return _RESOURCE_ROOT / "configs" / f"{hand_model.lower()}_joint.yaml"


def joint_retargeter_problem(
    hand_source: str, *, manus_backend: str | None = None, hand_model: str = "sharpa", hand_side: str = "right"
) -> str | None:
    """Why ``--retargeter joint`` cannot serve this selection (a launcher message), or None when it can."""

    if hand_model.lower() != "sharpa" or hand_side.lower() != "right":
        return "--retargeter joint has a table for the right Sharpa hand only"
    if hand_source not in JOINT_ANGLE_SOURCES:
        return (
            f"--retargeter joint maps joint angles, which --hand-source {hand_source} does not send; "
            f"use --hand-source {' or '.join(JOINT_ANGLE_SOURCES)}"
        )
    if hand_source == "manus" and manus_backend not in (None, "python"):
        return "--retargeter joint reads the glove's ergonomics angles, which only --manus-backend python sends"
    return None


def _urdf_limits(urdf_path: Path) -> tuple[tuple[str, ...], np.ndarray, np.ndarray]:
    """Joint names and limits in the order the landmark backends command them (Pinocchio's)."""

    robot = RobotWrapper(str(urdf_path))
    limits = robot.joint_limits
    return tuple(robot.dof_joint_names), limits[:, 0].copy(), limits[:, 1].copy()


class JointAngleRetargeter:
    """Map the 20 human joint angles an articulation sample carries straight onto robot joints."""

    def __init__(self, hand_model: str, config: dict, hand_side: str = "right", *, config_name: str = "config") -> None:
        problem = joint_retargeter_problem("manus", hand_model=hand_model, hand_side=hand_side)
        if problem is not None:
            raise ValueError(problem)
        self.hand_model = hand_model.lower()
        self.hand_side = hand_side.lower()
        self.hand_profile = get_hand_profile(self.hand_model)
        self.config = deepcopy(config)
        robot_defaults = BaseOptimizer.ROBOT_CONFIGS[self.hand_model]
        names, self.lower, self.upper = _urdf_limits(
            _RESOURCE_ROOT / robot_defaults["urdf_subdir"] / robot_defaults["urdf_file"][self.hand_side]
        )
        self.joint_names = names
        # the joint range glove teleoperation uses (configs/sharpa.yaml clamp_joint_lower: no backward bend of the thumb)
        self.lower = self.lower.copy()
        for pattern, minimum in (_adaptive_retarget_config().get("clamp_joint_lower") or {}).items():
            for k, name in enumerate(names):
                if pattern in name:
                    self.lower[k] = max(self.lower[k], float(minimum))
        if len(names) != self.hand_profile.degrees_of_freedom:
            raise ValueError(
                f"{self.hand_model} URDF exposes {len(names)} joints; expected {self.hand_profile.degrees_of_freedom}"
            )
        table = dict(self.config.get("joints") or {})
        unknown = sorted(set(table) - set(names))
        missing = [name for name in names if name not in table]
        if unknown or missing:
            raise ValueError(f"{config_name}: joints not in the URDF {unknown}, URDF joints without an entry {missing}")
        # target = weights @ angles + product_weights @ (angle_i * angle_j) + offset: one row per robot joint
        self._weights = np.zeros((len(names), len(ANGLE_NAMES)))
        self._offset = np.zeros(len(names))
        pairs: dict[tuple[int, int], int] = {}
        product_entries: list[tuple[int, int, float]] = []  # (row, pair column, gain)
        for k, name in enumerate(names):
            entry = dict(table[name] or {})
            if "angles" in entry:
                if "angle" in entry or "gain" in entry:
                    raise ValueError(f"{config_name}: {name} gives 'angles' together with 'angle' or 'gain'")
                gains = dict(entry["angles"] or {})
            elif entry.get("angle") is not None:
                gains = {entry["angle"]: entry.get("gain", 1.0)}
            elif "gain" in entry:
                raise ValueError(f"{config_name}: {name} has a gain but no angle")
            else:
                gains = {}
            for angle, gain in gains.items():
                if angle not in ANGLE_NAMES:
                    raise ValueError(f"{config_name}: {name} angle {angle!r} is not one of {ANGLE_NAMES}")
                self._weights[k, ANGLE_NAMES.index(angle)] = float(gain)
            for term, gain in dict(entry.get("products") or {}).items():
                pair = parse_product(term, config_name=f"{config_name}: {name}")
                column = pairs.setdefault(pair, len(pairs))
                product_entries.append((k, column, float(gain)))
            self._offset[k] = math.radians(float(entry.get("offset_deg", 0.0)))
        self._pairs = np.array(sorted(pairs, key=pairs.get), dtype=np.int64).reshape(-1, 2)
        self._product_weights = np.zeros((len(names), len(pairs)))
        for k, column, gain in product_entries:
            self._product_weights[k, column] = gain
        if not (
            np.isfinite(self._weights).all()
            and np.isfinite(self._product_weights).all()
            and np.isfinite(self._offset).all()
        ):
            raise ValueError(f"{config_name}: gains and offsets must be finite")
        retarget = dict(self.config.get("retarget") or {})
        alpha = float(retarget.get("lp_alpha", 0.2))
        if not 0.0 < alpha <= 1.0:
            raise ValueError(f"retarget.lp_alpha must be in (0, 1], got {alpha}")
        reference_hz = float(retarget.get("lp_reference_hz", 60.0))
        if not 0.0 < reference_hz < float("inf"):
            raise ValueError(f"retarget.lp_reference_hz must be positive and finite, got {reference_hz}")
        self.filter = LPFilter(alpha, reference_period=1.0 / reference_hz)
        # pad contact after the table (retargeting/contact.py): pinches touch pad to pad, pads never overlap
        contact = dict(self.config.get("contact") or {})
        self.contact = None
        if contact.pop("enabled", False):
            from dex_teleop.retargeting.contact import PadContactRefiner

            self.contact = PadContactRefiner(contact, hand_side=self.hand_side)
            if self.contact.joint_names != self.joint_names:
                raise ValueError("contact step and joint table disagree on the Sharpa joint order")
        self.missing_angles_timeout = float(retarget.get("missing_angles_timeout_s", 2.0))
        self.print_period = float(retarget.get("print_period_s", 0.0))
        self._last_angles: np.ndarray | None = None
        self._first_missing: float | None = None
        self._last_print = float("-inf")

    @classmethod
    def from_hand_model(
        cls,
        hand_model: str,
        hand_side: str = "right",
        config_path: str | Path | None = None,
        *,
        contact_pull: bool = False,
    ) -> "JointAngleRetargeter":
        """The packaged table, or ``config_path`` (an operator's calibrated table, ``--joint-table``).
        ``contact_pull`` turns on the contact step's slow pull of near pads (``--contact-pull``)."""

        config_path = default_joint_table(hand_model) if config_path is None else Path(config_path).expanduser()
        if not config_path.is_file():
            raise FileNotFoundError(f"Missing joint retargeting table: {config_path}")
        with config_path.open("r", encoding="utf-8") as stream:
            config = yaml.safe_load(stream)
        if contact_pull:
            config = with_contact_pull(config)
        return cls(hand_model, config, hand_side, config_name=str(config_path))

    def map_angles(self, angles: np.ndarray) -> np.ndarray:
        """(20,) human angles (decoder order, radians) -> robot joint targets (radians), unfiltered."""

        angles = np.asarray(angles, dtype=np.float64)
        target = self._weights @ angles + self._offset
        if len(self._pairs):
            target = target + self._product_weights @ (angles[self._pairs[:, 0]] * angles[self._pairs[:, 1]])
        return np.clip(target, self.lower, self.upper)

    def retarget(self, frame: HandFrame) -> RetargetedHandCommand:
        raise TypeError(
            "The joint retargeter reads the joint angles of the articulation sample (retarget_observation); "
            "a HandFrame holds landmarks only"
        )

    def retarget_observation(self, observation: FusedHandObservation) -> RetargetedHandCommand:
        if observation.handedness.value != self.hand_side:
            raise ValueError(
                f"Retargeter is configured for {self.hand_side}, received {observation.handedness.value} observation"
            )
        articulation = observation.articulation
        angles = angles_from_provenance(articulation.provenance)
        if angles is not None:
            self._last_angles = angles
        elif self._last_angles is not None:
            angles = self._last_angles  # hold the last angles through a sample that carries none
        else:
            now = time.monotonic()
            if self._first_missing is None:
                self._first_missing = now
            if now - self._first_missing > self.missing_angles_timeout:
                raise ValueError(
                    f"{articulation.source} samples carry no joint angles after {self.missing_angles_timeout:g} s; "
                    "--retargeter joint needs --hand-source dexemg, or --hand-source manus with --manus-backend python "
                    "(the glove's ergonomics stream)"
                )
        if angles is None:
            # open hand (every robot joint at zero) until the first angles arrive; zero human angles are not that,
            # the thumb rows have offsets
            angles = np.zeros(len(ANGLE_NAMES))
            target = np.clip(np.zeros(len(self.joint_names)), self.lower, self.upper)
        else:
            target = self.map_angles(angles)
        positions = self.filter.next(target, observation.timestamp)
        if self.contact is not None:
            positions = self.contact.refine(positions, observation.timestamp)
        command = RetargetedHandCommand(
            timestamp=observation.timestamp,
            handedness=observation.handedness,
            hand_model=self.hand_model,
            joint_names=self.joint_names,
            joint_positions=positions,
        )
        self.hand_profile.validate(command)
        self._maybe_print(articulation.source, angles, target)
        return command

    def _maybe_print(self, source: str, angles: np.ndarray, target: np.ndarray) -> None:
        if self.print_period <= 0.0:
            return
        now = time.monotonic()
        if now - self._last_print < self.print_period:
            return
        self._last_print = now
        human = " ".join(f"{name}={math.degrees(value):+.0f}" for name, value in zip(ANGLE_NAMES, angles))
        at_limit = np.isclose(target, self.lower) | np.isclose(target, self.upper)
        robot = " ".join(
            f"{name.removeprefix(self.hand_side + '_')}={math.degrees(value):+.0f}{'!' if limit else ''}"
            for name, value, limit in zip(self.joint_names, target, at_limit)
        )
        print(
            f"[joint retarget] {source} human deg: {human}\n[joint retarget] {self.hand_model} deg: {robot}", flush=True
        )

    def reset(self) -> None:
        self.filter.reset()
        if self.contact is not None:
            self.contact.reset()


__all__ = [
    "JOINT_ANGLE_SOURCES",
    "JointAngleRetargeter",
    "angles_from_provenance",
    "default_joint_table",
    "with_contact_pull",
    "joint_retargeter_problem",
]
