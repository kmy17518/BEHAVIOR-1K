"""Common retargeter contract and construction helpers."""

from __future__ import annotations

from typing import Protocol, runtime_checkable

from dex_teleop.types import FusedHandObservation, HandFrame, RetargetedHandCommand


SUPPORTED_RETARGETERS = ("adaptive", "dexpilot", "joint")


class RetargeterUnavailableError(RuntimeError):
    """Raised when an explicitly selected optional retargeter is unavailable."""


@runtime_checkable
class HandRetargeter(Protocol):
    """Stateful hand-frame to named robot-joint command contract."""

    hand_model: str
    hand_side: str
    joint_names: tuple[str, ...]

    def retarget(self, frame: HandFrame) -> RetargetedHandCommand:
        """Retarget one complete frame."""

    def reset(self) -> None:
        """Clear warm-start and filtering state."""


@runtime_checkable
class ObservationRetargeter(Protocol):
    """Optional rich-observation contract for orientation-aware backends."""

    hand_model: str
    hand_side: str
    joint_names: tuple[str, ...]

    def retarget_observation(self, observation: FusedHandObservation) -> RetargetedHandCommand:
        """Retarget without discarding the named articulation representation."""

    def reset(self) -> None:
        """Clear warm-start and filtering state."""


def create_hand_retargeter(
    name: str,
    hand_model: str,
    hand_side: str = "right",
    *,
    joint_table: str | None = None,
    contact_pull: bool = False,
    retarget_config: str | None = None,
) -> HandRetargeter | ObservationRetargeter:
    """Create one explicitly selected retargeter without importing optional backends eagerly.

    ``joint_table``: an operator's calibrated table for the ``joint`` backend instead of the packaged one.
    ``contact_pull``: the ``joint`` backend's contact step also draws near pads slowly together.
    ``retarget_config``: an operator's settings for the ``adaptive`` backend, laid over the packaged configuration
    (written by ``scripts/fit_retarget_config.py``).
    """

    normalized = name.lower()
    if (joint_table is not None or contact_pull) and normalized != "joint":
        raise ValueError("joint_table and contact_pull apply to the joint retargeter only")
    if retarget_config is not None and normalized != "adaptive":
        raise ValueError("retarget_config applies to the adaptive retargeter only")
    if normalized == "adaptive":
        from dex_teleop.retargeting.retargeter import LandmarkRetargeter

        return LandmarkRetargeter.from_hand_model(hand_model, hand_side=hand_side, operator_config=retarget_config)
    if normalized == "dexpilot":
        from dex_teleop.retargeting.dexpilot import DexPilotRetargeter

        return DexPilotRetargeter.from_hand_model(hand_model, hand_side=hand_side)
    if normalized == "joint":
        from dex_teleop.retargeting.joint import JointAngleRetargeter

        return JointAngleRetargeter.from_hand_model(
            hand_model, hand_side=hand_side, config_path=joint_table, contact_pull=contact_pull
        )
    raise ValueError(f"Unsupported retargeter {name!r}; choose from {SUPPORTED_RETARGETERS}")
