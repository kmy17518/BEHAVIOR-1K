"""High-level landmark retargeting API.

Adapted from AnyDexRetarget's unified retargeter (MIT License, Copyright (c)
2025 Shiquan Qiu). See ``THIRD_PARTY_NOTICES.md``.
"""

from __future__ import annotations

from copy import deepcopy
from pathlib import Path
import warnings

import numpy as np
import yaml
from scipy.spatial.transform import Rotation

from dex_teleop.hands import get_hand_profile
from dex_teleop.retargeting.mediapipe import apply_mediapipe_transformations
from dex_teleop.retargeting.optimizer import BaseOptimizer, LPFilter
from dex_teleop.types import HandFrame, RetargetedHandCommand

SUPPORTED_HAND_MODELS = ("shadow", "sharpa", "wuji")
_RESOURCE_ROOT = Path(__file__).resolve().parent


def apply_operator_config(config: dict, operator: dict, *, name: str = "operator config") -> dict:
    """``config`` with an operator's settings laid over it (``--retarget-config``, written by
    ``scripts/fit_retarget_config.py``): the operator file's ``retarget`` section, nested mappings merged key by key
    (``pinch_thresholds: {ring: {d1: 2.5}}`` changes the ring's d1 alone). Every key must be a setting of ``config``,
    so a misspelt one is an error instead of being ignored; the ``calibration`` section is a record only."""

    unknown = sorted(set(operator or {}) - {"retarget", "calibration"})
    if unknown:
        raise ValueError(f"{name}: sections {unknown} are not operator settings (only 'retarget', 'calibration')")
    merged = deepcopy(config)

    def merge(base: dict, update: dict, where: str) -> None:
        for key, value in update.items():
            if key not in base:
                raise ValueError(f"{name}: {where}{key} is not a setting of the base configuration")
            if isinstance(value, dict) and isinstance(base[key], dict):
                merge(base[key], value, f"{where}{key}.")
            else:
                base[key] = deepcopy(value)

    merge(merged.setdefault("retarget", {}), dict((operator or {}).get("retarget") or {}), "retarget.")
    return merged


class LandmarkRetargeter:
    """Retarget canonical 21-landmark frames to one supported robot hand."""

    def __init__(self, hand_model: str, config: dict, hand_side: str = "right") -> None:
        hand_model = hand_model.lower()
        hand_side = hand_side.lower()
        if hand_model not in SUPPORTED_HAND_MODELS:
            raise ValueError(f"Unsupported hand model {hand_model!r}; choose from {SUPPORTED_HAND_MODELS}")
        if hand_side not in {"left", "right"}:
            raise ValueError(f"hand_side must be 'left' or 'right', got {hand_side!r}")

        self.hand_model = hand_model
        self.hand_profile = get_hand_profile(hand_model)
        self.hand_side = hand_side
        self.config = deepcopy(config)
        self.config.setdefault("optimizer", {})["hand_side"] = hand_side
        self.config.setdefault("robot", {})["type"] = hand_model
        robot_defaults = BaseOptimizer.ROBOT_CONFIGS[hand_model]
        urdf_name = robot_defaults["urdf_file"][hand_side]
        urdf_path = _RESOURCE_ROOT / robot_defaults["urdf_subdir"] / urdf_name
        if not urdf_path.is_file():
            raise FileNotFoundError(f"Missing {hand_model} retargeting URDF: {urdf_path}")
        self.config["robot"]["urdf_path"] = str(urdf_path)

        self.optimizer = BaseOptimizer.from_config(self.config)
        alpha = float(self.config.get("retarget", {}).get("lp_alpha", 0.2))
        if not 0.0 < alpha <= 1.0:
            raise ValueError(f"retarget.lp_alpha must be in (0, 1], got {alpha}")
        reference_hz = float(self.config.get("retarget", {}).get("lp_reference_hz", 60.0))
        if not 0.0 < reference_hz < float("inf"):
            raise ValueError(f"retarget.lp_reference_hz must be positive and finite, got {reference_hz}")
        self.filter = LPFilter(alpha, reference_period=1.0 / reference_hz)
        self.rotation_xyz = self.config.get("retarget", {}).get("mediapipe_rotation", {})
        self.joint_names = tuple(self.optimizer.robot.dof_joint_names)
        if len(self.joint_names) != self.hand_profile.degrees_of_freedom:
            raise ValueError(
                f"{hand_model} URDF exposes {len(self.joint_names)} joints; "
                f"expected {self.hand_profile.degrees_of_freedom}"
            )
        # pad contact after the low-pass (retargeting/contact.py, the joint retargeter's step): the filter blends
        # joint angles, and a blend of two poses whose pads do not overlap can still pass through the thumb
        contact = dict(self.config.get("contact") or {})
        self.contact = None
        if contact.pop("enabled", False):
            if hand_model != "sharpa" or hand_side != "right":
                warnings.warn("contact is ignored: pad collision hulls exist for the right Sharpa hand only", stacklevel=2)
            else:
                from dex_teleop.retargeting.contact import PadContactRefiner

                self.contact = PadContactRefiner(contact, hand_side=hand_side)
                if self.contact.joint_names != self.joint_names:
                    raise ValueError("contact step and retargeter disagree on the Sharpa joint order")

    @classmethod
    def from_hand_model(
        cls, hand_model: str, hand_side: str = "right", operator_config: str | Path | None = None
    ) -> "LandmarkRetargeter":
        """The packaged configuration, with ``operator_config`` (an operator's file, ``--retarget-config``) over it."""

        config_path = _RESOURCE_ROOT / "configs" / f"{hand_model.lower()}.yaml"
        if not config_path.is_file():
            raise FileNotFoundError(f"Missing retargeting configuration: {config_path}")
        with config_path.open("r", encoding="utf-8") as stream:
            config = yaml.safe_load(stream)
        if operator_config is not None:
            operator_path = Path(operator_config).expanduser()
            if not operator_path.is_file():
                raise FileNotFoundError(f"Missing operator retargeting configuration: {operator_path}")
            operator = yaml.safe_load(operator_path.read_text(encoding="utf-8")) or {}
            config = apply_operator_config(config, operator, name=str(operator_path))
        return cls(hand_model=hand_model, config=config, hand_side=hand_side)

    def retarget(self, frame: HandFrame, apply_filter: bool = True) -> RetargetedHandCommand:
        if frame.handedness.value != self.hand_side:
            raise ValueError(
                f"Retargeter is configured for {self.hand_side}, received {frame.handedness.value} frame"
            )
        positions = self.retarget_landmarks(
            frame.mediapipe_landmarks(), apply_filter=apply_filter, timestamp=frame.timestamp
        )
        command = RetargetedHandCommand(
            timestamp=frame.timestamp,
            handedness=frame.handedness,
            hand_model=self.hand_model,
            joint_names=self.joint_names,
            joint_positions=positions,
        )
        self.hand_profile.validate(command)
        return command

    def retarget_landmarks(
        self, landmarks: np.ndarray, apply_filter: bool = True, timestamp: float | None = None
    ) -> np.ndarray:
        landmarks = np.asarray(landmarks, dtype=np.float64)
        if landmarks.shape != (21, 3):
            raise ValueError(f"Expected landmarks with shape (21, 3), got {landmarks.shape}")
        transformed = apply_mediapipe_transformations(landmarks, self.hand_side)
        if self.rotation_xyz:
            angles = [float(self.rotation_xyz.get(axis, 0.0)) for axis in "xyz"]
            transformed = transformed @ Rotation.from_euler("xyz", angles, degrees=True).as_matrix().T
        positions = self.optimizer.solve(transformed)
        if apply_filter:
            positions = self.filter.next(positions, timestamp)
        if self.contact is not None:
            positions = self.contact.refine(positions, timestamp)
        return positions

    def reset(self) -> None:
        self.filter.reset()
        self.optimizer.last_qpos = None
        if self.contact is not None:
            self.contact.reset()
