import numpy as np
import pytest

from scipy.spatial.transform import Rotation

from dex_teleop.hands import HAND_PROFILES, get_hand_profile
from dex_teleop.retargeting import (
    LandmarkRetargeter,
    RetargeterUnavailableError,
    create_hand_retargeter,
)
from dex_teleop.retargeting.dexpilot import DexPilotRetargeter
from dex_teleop.retargeting.optimizer import LPFilter
from dex_teleop.tracking.openxr import observation_to_hand_frame
from dex_teleop.types import (
    FusedHandObservation,
    HandArticulationSample,
    Handedness,
    MEDIAPIPE_JOINT_NAMES,
    OPENXR_ANATOMICAL_WRIST_FRAME,
    WristPoseSample,
)


LANDMARKS = np.array(
    [
        [0, 0, 0],
        [-0.03, 0.01, 0],
        [-0.05, 0.03, 0],
        [-0.065, 0.055, 0],
        [-0.075, 0.08, 0],
        [-0.02, 0.04, 0],
        [-0.02, 0.075, 0],
        [-0.02, 0.105, 0],
        [-0.02, 0.13, 0],
        [0, 0.045, 0],
        [0, 0.085, 0],
        [0, 0.12, 0],
        [0, 0.15, 0],
        [0.02, 0.04, 0],
        [0.025, 0.078, 0],
        [0.03, 0.11, 0],
        [0.035, 0.137, 0],
        [0.04, 0.03, 0],
        [0.05, 0.06, 0],
        [0.058, 0.085, 0],
        [0.065, 0.108, 0],
    ],
    dtype=np.float64,
)


@pytest.mark.parametrize("hand_model", tuple(HAND_PROFILES))
def test_each_hand_model_retargets_landmarks(hand_model):
    profile = HAND_PROFILES[hand_model]
    retargeter = LandmarkRetargeter.from_hand_model(hand_model, "right")

    positions = retargeter.retarget_landmarks(LANDMARKS, apply_filter=False)

    assert positions.shape == (profile.degrees_of_freedom,)
    assert np.isfinite(positions).all()


def _filtered_step(rate_hz: float, duration_s: float, reference_hz: float = 60.0) -> float:
    lowpass = LPFilter(0.2, reference_period=1.0 / reference_hz)
    lowpass.next(np.zeros(1), timestamp=0.0)
    output = None
    for index in range(1, round(duration_s * rate_hz) + 1):
        output = lowpass.next(np.ones(1), timestamp=index / rate_hz)
    return float(output[0])


def test_timestamped_lowpass_response_does_not_depend_on_the_retarget_rate():
    at_30_hz = _filtered_step(30.0, 0.2)
    at_120_hz = _filtered_step(120.0, 0.2)

    assert at_30_hz == pytest.approx(at_120_hz, abs=1e-12)
    assert at_120_hz == pytest.approx(1.0 - 0.8**12, abs=1e-12)


def test_timestamped_lowpass_at_its_reference_rate_matches_the_per_call_filter():
    timed = LPFilter(0.2, reference_period=1.0 / 60.0)
    per_call = LPFilter(0.2)
    for index, value in enumerate(np.linspace(0.0, 1.0, 20)):
        sample = np.array([value, -value])
        np.testing.assert_allclose(timed.next(sample, timestamp=index / 60.0), per_call.next(sample))


def test_timestamped_lowpass_holds_its_output_for_a_repeated_capture_time():
    lowpass = LPFilter(0.2, reference_period=1.0 / 60.0)
    lowpass.next(np.zeros(1), timestamp=1.0)
    first = lowpass.next(np.ones(1), timestamp=1.1)

    np.testing.assert_array_equal(lowpass.next(np.full(1, 5.0), timestamp=1.1), first)
    lowpass.reset()
    np.testing.assert_array_equal(lowpass.next(np.full(1, 5.0), timestamp=0.5), [5.0])


def test_lowpass_without_timestamps_applies_alpha_per_call():
    lowpass = LPFilter(0.2, reference_period=1.0 / 60.0)
    lowpass.next(np.zeros(1))

    np.testing.assert_allclose(lowpass.next(np.ones(1)), [0.2])
    np.testing.assert_allclose(lowpass.next(np.ones(1)), [0.36])


def test_retargeter_smooths_by_capture_time():
    filtered = LandmarkRetargeter.from_hand_model("sharpa", "right")
    raw = LandmarkRetargeter.from_hand_model("sharpa", "right")
    curled = LANDMARKS * np.array([1.0, 0.6, 1.0])
    opened = filtered.retarget_landmarks(LANDMARKS, timestamp=0.0)
    np.testing.assert_array_equal(opened, raw.retarget_landmarks(LANDMARKS, apply_filter=False))
    target = raw.retarget_landmarks(curled, apply_filter=False)

    half_period = filtered.retarget_landmarks(curled, timestamp=0.5 / 60.0)
    np.testing.assert_allclose(half_period, opened + (1.0 - 0.8**0.5) * (target - opened), atol=1e-9)


@pytest.mark.parametrize("side", ("left", "right"))
@pytest.mark.parametrize("hand_model", tuple(HAND_PROFILES))
def test_packaged_urdfs_cover_both_hands(hand_model, side):
    retargeter = LandmarkRetargeter.from_hand_model(hand_model, side)

    assert len(retargeter.joint_names) == HAND_PROFILES[hand_model].degrees_of_freedom


def test_retargeter_factory_preserves_adaptive_backend():
    retargeter = create_hand_retargeter("adaptive", "sharpa", "right")

    assert isinstance(retargeter, LandmarkRetargeter)


def test_dexpilot_reports_optional_dependency_when_not_installed(monkeypatch):
    import builtins

    real_import = builtins.__import__

    def reject_dex_retargeting(name, *args, **kwargs):
        if name.startswith("dex_retargeting"):
            raise ImportError("not installed for test")
        return real_import(name, *args, **kwargs)

    monkeypatch.setattr(builtins, "__import__", reject_dex_retargeting)

    with pytest.raises(RetargeterUnavailableError, match="dex-retargeting==0.4.6"):
        DexPilotRetargeter.from_hand_model("sharpa", "right")


def test_dexpilot_rich_observation_matches_legacy_world_frame_conversion():
    class _Optimizer:
        target_link_human_indices = np.array([[0, 0, 0, 0, 0], [4, 8, 12, 16, 20]])

    class _Sequence:
        optimizer = _Optimizer()

        def __init__(self):
            self.references = []

        def retarget(self, reference):
            self.references.append(reference.copy())
            return np.zeros(22)

    retargeter = object.__new__(DexPilotRetargeter)
    retargeter.hand_model = "sharpa"
    retargeter.hand_side = "right"
    retargeter.hand_profile = get_hand_profile("sharpa")
    retargeter.handtracking_to_baselink = np.array(
        [[0.0, -1.0, 0.0], [-1.0, 0.0, 0.0], [0.0, 0.0, -1.0]]
    )
    retargeter.joint_names = tuple(f"joint_{index}" for index in range(22))
    retargeter._retargeting = _Sequence()
    articulation = HandArticulationSample(
        timestamp=1.0,
        handedness=Handedness.RIGHT,
        joint_positions=dict(zip(MEDIAPIPE_JOINT_NAMES, LANDMARKS, strict=True)),
        source="manus",
        schema="mediapipe21",
        coordinate_frame=OPENXR_ANATOMICAL_WRIST_FRAME,
    )
    wrist = WristPoseSample(
        timestamp=1.0,
        handedness=Handedness.RIGHT,
        position=np.array([0.4, -0.2, 0.8]),
        quaternion_xyzw=Rotation.from_euler(
            "xyz", [20.0, -35.0, 70.0], degrees=True
        ).as_quat(),
        source="quest",
        anatomical_frame=OPENXR_ANATOMICAL_WRIST_FRAME,
    )
    observation = FusedHandObservation(articulation, wrist)

    retargeter.retarget(observation_to_hand_frame(observation))
    legacy_reference = retargeter._retargeting.references[-1]
    retargeter.retarget_observation(observation)
    rich_reference = retargeter._retargeting.references[-1]

    np.testing.assert_allclose(rich_reference, legacy_reference, atol=1e-12)


def test_dexpilot_rich_observation_rejects_an_unconfigured_local_basis():
    retargeter = object.__new__(DexPilotRetargeter)
    articulation = HandArticulationSample(
        timestamp=1.0,
        handedness=Handedness.RIGHT,
        joint_positions=dict(zip(MEDIAPIPE_JOINT_NAMES, LANDMARKS, strict=True)),
        source="vendor",
        schema="mediapipe21",
        coordinate_frame="vendor_wrist",
    )
    wrist = WristPoseSample(
        timestamp=1.0,
        handedness=Handedness.RIGHT,
        position=np.zeros(3),
        quaternion_xyzw=np.array([0.0, 0.0, 0.0, 1.0]),
        source="vendor",
        anatomical_frame="vendor_wrist",
    )

    with pytest.raises(ValueError, match="ArticulationFrameTransform"):
        retargeter.retarget_observation(FusedHandObservation(articulation, wrist))


def _joint_observation(provenance, timestamp=1.0):
    articulation = HandArticulationSample(
        timestamp=timestamp,
        handedness=Handedness.RIGHT,
        joint_positions=dict(zip(MEDIAPIPE_JOINT_NAMES, LANDMARKS, strict=True)),
        source="manus_integrated",
        schema="mediapipe21",
        coordinate_frame=OPENXR_ANATOMICAL_WRIST_FRAME,
        provenance=provenance,
    )
    wrist = WristPoseSample(
        timestamp=timestamp,
        handedness=Handedness.RIGHT,
        position=np.zeros(3),
        quaternion_xyzw=np.array([0.0, 0.0, 0.0, 1.0]),
        source="fixed",
        anatomical_frame=OPENXR_ANATOMICAL_WRIST_FRAME,
    )
    return FusedHandObservation(articulation, wrist)


def _glove_provenance(**degrees):
    import json

    from dex_teleop.tracking.manus_python_bridge import ERGONOMICS_ORDER, ERGONOMICS_ORDER_VERSION

    angles = [float(degrees.get(name, 0.0)) for name in ERGONOMICS_ORDER]
    return {"ergonomics_deg": json.dumps(angles), "ergonomics_order_version": ERGONOMICS_ORDER_VERSION}


def test_joint_retargeter_commands_the_adaptive_joint_order():
    joint = create_hand_retargeter("joint", "sharpa", "right")
    adaptive = create_hand_retargeter("adaptive", "sharpa", "right")

    assert joint.joint_names == adaptive.joint_names


def test_joint_retargeter_maps_glove_ergonomics_to_sharpa_joints():
    retargeter = create_hand_retargeter("joint", "sharpa", "right")
    provenance = _glove_provenance(
        ThumbCMCSpread=10.0,  # SDK slot 0 is the CMC spread, decoder slot 1
        ThumbCMCStretch=30.0,
        IndexMCPSpread=5.0,
        IndexMCPStretch=40.0,
        IndexPIPStretch=-15.0,  # below Sharpa's PIP limit (0)
        PinkyMCPSpread=-9.0,
        PinkyPIPStretch=170.0,  # above Sharpa's PIP limit (100 deg)
    )

    command = retargeter.retarget_observation(_joint_observation(provenance))
    degrees = dict(zip(command.joint_names, np.degrees(command.joint_positions)))

    assert command.hand_model == "sharpa" and len(command.joint_names) == 22
    assert degrees["right_index_MCP_FE"] == pytest.approx(40.0)
    assert degrees["right_index_PIP"] == pytest.approx(0.0)
    pinky_pip = command.joint_names.index("right_pinky_PIP")
    assert command.joint_positions[pinky_pip] == pytest.approx(retargeter.upper[pinky_pip])
    assert degrees["right_pinky_PIP"] == pytest.approx(100.0, abs=0.01)
    cmc = command.joint_names.index("right_pinky_CMC")  # cups with the curled pinky, within its limits
    assert retargeter.lower[cmc] <= command.joint_positions[cmc] <= retargeter.upper[cmc] + 1e-9


def test_packaged_joint_table_turns_spread_toward_the_thumb_into_sharpa_spread_toward_the_thumb():
    from dex_teleop.retargeting.joint import angles_from_provenance

    retargeter = create_hand_retargeter("joint", "sharpa", "right")
    for finger in ("Index", "Middle", "Ring", "Pinky"):
        pose = {f"{finger}MCPStretch": 20.0}  # far enough from Sharpa's +-20 deg spread limits
        k = retargeter.joint_names.index(f"right_{finger.lower()}_MCP_AA")
        neutral = retargeter.map_angles(angles_from_provenance(_glove_provenance(**pose, **{f"{finger}MCPSpread": 0.0})))
        thumbward = retargeter.map_angles(angles_from_provenance(_glove_provenance(**pose, **{f"{finger}MCPSpread": 5.0})))
        # glove + = toward the thumb; Sharpa + = away from it
        assert thumbward[k] < neutral[k] - np.radians(4.0)


def test_joint_table_mixes_several_angles_and_reorders_the_glove_thumb():
    from pathlib import Path

    import yaml

    from dex_teleop.retargeting.joint import JointAngleRetargeter

    path = Path(__file__).resolve().parents[1] / "src/dex_teleop/retargeting/configs/sharpa_joint.yaml"
    config = yaml.safe_load(path.read_text())
    config["joints"]["right_thumb_CMC_FE"] = {"angles": {"THUMB_CMC_FE": -1.0, "THUMB_CMC_AA": 0.5}, "offset_deg": 40.0}
    config["joints"]["right_thumb_CMC_AA"] = {"angle": "THUMB_CMC_AA"}
    retargeter = JointAngleRetargeter("sharpa", config, "right")

    # SDK slot 0 is ThumbCMCSpread, which the decoder order calls THUMB_CMC_AA
    command = retargeter.retarget_observation(_joint_observation(_glove_provenance(ThumbCMCStretch=30.0, ThumbCMCSpread=10.0)))
    degrees = dict(zip(command.joint_names, np.degrees(command.joint_positions)))

    assert degrees["right_thumb_CMC_FE"] == pytest.approx(-30.0 + 5.0 + 40.0)
    assert degrees["right_thumb_CMC_AA"] == pytest.approx(10.0)
    config["joints"]["right_thumb_IP"] = {"angle": "THUMB_IP_FE", "angles": {"THUMB_IP_FE": 1.0}}
    with pytest.raises(ValueError, match="together with"):
        JointAngleRetargeter("sharpa", config, "right")


def test_packaged_joint_table_moves_every_sharpa_thumb_joint():
    from dex_teleop.retargeting.joint import angles_from_provenance

    retargeter = create_hand_retargeter("joint", "sharpa", "right")
    thumb = [k for k, name in enumerate(retargeter.joint_names) if "thumb" in name]
    rest = retargeter.map_angles(angles_from_provenance(_glove_provenance(ThumbCMCStretch=35.0, ThumbCMCSpread=10.0)))
    across = retargeter.map_angles(
        angles_from_provenance(
            _glove_provenance(ThumbCMCStretch=20.0, ThumbCMCSpread=30.0, ThumbMCPStretch=40.0, ThumbIPStretch=50.0)
        )
    )

    assert np.all(np.abs(across[thumb] - rest[thumb]) > np.radians(3.0))


def test_joint_retargeter_maps_decoder_angles_like_the_same_glove_angles():
    import json

    from dex_teleop.emg.hand_model import manus_ergonomics_to_decoder_rad

    glove = _glove_provenance(ThumbCMCSpread=12.0, ThumbIPStretch=25.0, RingMCPStretch=55.0, MiddleMCPSpread=-4.0)
    decoder = {"angles_rad_json": json.dumps(manus_ergonomics_to_decoder_rad(json.loads(glove["ergonomics_deg"])).tolist())}

    from_glove = create_hand_retargeter("joint", "sharpa", "right").retarget_observation(_joint_observation(glove))
    from_decoder = create_hand_retargeter("joint", "sharpa", "right").retarget_observation(_joint_observation(decoder))

    np.testing.assert_allclose(from_decoder.joint_positions, from_glove.joint_positions, atol=1e-12)


def test_joint_retargeter_waits_for_angles_holds_them_and_rejects_a_source_without_any():
    retargeter = create_hand_retargeter("joint", "sharpa", "right")
    opened = retargeter.retarget_observation(_joint_observation(None, timestamp=1.0))
    np.testing.assert_allclose(opened.joint_positions, 0.0)
    retargeter._first_missing -= retargeter.missing_angles_timeout + 1.0
    with pytest.raises(ValueError, match="carry no joint angles"):
        retargeter.retarget_observation(_joint_observation(None, timestamp=1.1))

    retargeter = create_hand_retargeter("joint", "sharpa", "right")
    closed = retargeter.retarget_observation(_joint_observation(_glove_provenance(IndexMCPStretch=60.0), timestamp=1.0))
    held = retargeter.retarget_observation(_joint_observation(None, timestamp=1.1))
    np.testing.assert_allclose(held.joint_positions, closed.joint_positions)


def test_joint_retargeter_rejects_landmark_only_frames():
    retargeter = create_hand_retargeter("joint", "sharpa", "right")
    frame = observation_to_hand_frame(_joint_observation(_glove_provenance()))

    with pytest.raises(TypeError, match="landmarks only"):
        retargeter.retarget(frame)
