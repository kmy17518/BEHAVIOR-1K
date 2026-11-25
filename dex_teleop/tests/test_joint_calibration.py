import copy
import importlib.util
import json
from pathlib import Path

import h5py
import numpy as np
import pytest
import yaml

from dex_teleop.emg.hand_model import ANGLE_NAMES
from dex_teleop.retargeting import create_hand_retargeter
from dex_teleop.retargeting.joint import JointAngleRetargeter
from dex_teleop.retargeting.joint_calibration import (
    CALIBRATION_STEPS,
    StepData,
    TeacherCalibrationSession,
    fit_joint_table_to_teacher,
    hand_geometry,
    load_pairs,
    save_pairs,
)
from dex_teleop.retargeting.optimizer import LPFilter

URDF = Path(__file__).resolve().parents[1] / "src/dex_teleop/retargeting/urdf/sharpa/right_sharpa_wave.urdf"


def _packaged():
    return create_hand_retargeter("joint", "sharpa", "right")


def _run_step(session, start, rate=50.0, angles=None, target=None):
    angles = np.full(len(ANGLE_NAMES), 0.2) if angles is None else angles
    target = np.zeros(22) if target is None else target
    session.request_capture(start)
    t = start
    while session.capturing:
        session.observe(angles, target, t, t)
        session.update(t)
        t += 1.0 / rate
    return t


def test_session_records_the_movement_window_of_every_step_and_can_redo():
    session = TeacherCalibrationSession(settle_s=0.5)
    first = CALIBRATION_STEPS[0]
    t = _run_step(session, 10.0)
    data = session.data[first.key]
    assert session.index == 1
    assert len(data.timestamps) == pytest.approx(first.seconds * 50.0, abs=2)  # settle frames are dropped
    assert data.angles_rad.shape == (len(data.timestamps), len(ANGLE_NAMES)) and data.targets_rad.shape[1] == 22

    session.redo()  # nothing running: back to the previous step
    assert session.index == 0 and first.key not in session.data
    session.request_capture(t)
    session.redo()  # running: restart it
    assert not session.capturing and session.index == 0


def test_session_counts_a_frame_seen_on_several_steps_once_and_repeats_an_empty_step():
    session = TeacherCalibrationSession(settle_s=0.0, minimum_samples=10)
    session.request_capture(0.0)
    messages = []
    for now in np.arange(0.0, CALIBRATION_STEPS[0].seconds + 0.5, 0.01):
        session.observe(np.zeros(len(ANGLE_NAMES)), np.zeros(22), 0.1, now)  # the same frame over and over
        messages += session.update(now)
    assert session.index == 0 and any("Only 1 frames" in message for message in messages)


def test_auto_session_runs_every_step():
    session = TeacherCalibrationSession(settle_s=0.2, auto=True, minimum_samples=5)
    t = 0.0
    while not session.finished and t < 200.0:
        session.observe(np.zeros(len(ANGLE_NAMES)), np.zeros(22), t, t)
        session.update(t)
        t += 0.05
    assert session.finished and set(session.data) == {step.key for step in CALIBRATION_STEPS}


def _teacher_steps(teacher: JointAngleRetargeter, seed=0, frames=300):
    """Steps whose targets are ``teacher`` applied to the low-passed angles, as glove teleoperation's are."""

    rng = np.random.default_rng(seed)
    steps = []
    for k, step in enumerate(CALIBRATION_STEPS):
        t = np.arange(frames) / 50.0 + 100.0 * k
        phase = rng.uniform(0, 2 * np.pi, len(ANGLE_NAMES))
        angles = np.radians(30.0 + 25.0 * np.sin(2 * np.pi * rng.uniform(0.2, 0.6) * t[:, None] + phase))
        lp = LPFilter(0.2, reference_period=1 / 60.0)
        targets = np.stack([teacher.map_angles(lp.next(a, ti)) for a, ti in zip(angles, t)])
        steps.append(StepData(step.key, t, angles, targets))
    return steps


def _scaled_teacher(base, scale=1.3, shift_deg=5.0):
    config = copy.deepcopy(base.config)
    for entry in config["joints"].values():
        if "angles" in entry:
            entry["angles"] = {angle: gain * scale for angle, gain in entry["angles"].items()}
        elif entry.get("angle") is not None:
            entry["gain"] = entry.get("gain", 1.0) * scale
        entry["offset_deg"] = entry.get("offset_deg", 0.0) + shift_deg
    return JointAngleRetargeter("sharpa", config, "right")


def test_fit_recovers_a_teacher_the_table_can_express():
    base = _packaged()
    teacher = _scaled_teacher(base)
    steps = _teacher_steps(teacher)
    config, predictions = fit_joint_table_to_teacher(
        base.config,
        base.joint_names,
        steps,
        lower=base.lower,
        upper=base.upper,
        metadata={"teacher_retargeter": "test"},
    )
    before = np.degrees(
        np.abs(np.stack([base.map_angles(a) for s in steps for a in s.angles_rad]) - predictions["targets"])
    ).mean()
    held_out = np.degrees(np.abs(predictions["held_out"] - predictions["targets"])).mean()

    assert held_out < 0.5 < before
    assert set(config["calibration"]["steps"]) == {step.key for step in CALIBRATION_STEPS}
    assert config["calibration"]["teacher_retargeter"] == "test"
    from dex_teleop.retargeting.joint_calibration import finger_thumb_terms

    for name in base.joint_names:  # no new couplings beyond the base table's inputs and the fingers' thumb terms
        base_inputs = set(base.config["joints"][name].get("angles") or {base.config["joints"][name].get("angle")})
        finger = name.removeprefix("right_").split("_")[0]
        allowed = base_inputs | (set(finger_thumb_terms(finger)[0]) if finger != "thumb" else set())
        assert set(config["joints"][name]["angles"]) <= allowed, name


def test_a_fitted_table_round_trips_through_yaml_the_factory_and_the_pairs_file(tmp_path):
    base = _packaged()
    steps = _teacher_steps(_scaled_teacher(base))
    config, _ = fit_joint_table_to_teacher(base.config, base.joint_names, steps, lower=base.lower, upper=base.upper)
    table = tmp_path / "operator.yaml"
    table.write_text(yaml.safe_dump(config, sort_keys=False, default_flow_style=None))
    loaded = create_hand_retargeter("joint", "sharpa", "right", joint_table=str(table))
    angles = steps[2].angles_rad[17]
    np.testing.assert_allclose(
        loaded.map_angles(angles), JointAngleRetargeter("sharpa", config, "right").map_angles(angles), atol=1e-9
    )
    with pytest.raises(ValueError, match="joint retargeter only"):
        create_hand_retargeter("adaptive", "sharpa", "right", joint_table=str(table))

    pairs = tmp_path / "operator.pairs.npz"
    save_pairs(pairs, base.joint_names, steps)
    for original, restored in zip(steps, load_pairs(pairs, base.joint_names)):
        assert restored.key == original.key
        np.testing.assert_allclose(restored.targets_rad, original.targets_rad)


def test_hand_geometry_reports_every_contact_and_gap():
    base = _packaged()
    open_hand = np.zeros((1, 22))
    closest = hand_geometry(base.joint_names, open_hand, URDF)
    assert set(closest) >= {"thumb tip - pinky tip", "thumb tip - index side", "ring - pinky"}
    assert closest["thumb tip - pinky tip"] > 60.0 and 10.0 < closest["ring - pinky"] < 40.0


def _fit_script():
    path = Path(__file__).resolve().parents[1] / "scripts/fit_joint_table.py"
    spec = importlib.util.spec_from_file_location("fit_joint_table", path)
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module


def test_fit_script_reads_glove_angles_and_glove_teleoperation_commands_from_a_recording(tmp_path):
    from dex_teleop.tracking.manus_python_bridge import ERGONOMICS_ORDER_VERSION

    base = _packaged()
    n = 600
    path = tmp_path / "glove.hdf5"
    with h5py.File(path, "w") as recording:
        glove = recording.create_group("hand_tracking/articulation_streams/articulation.manus")
        provenance = [
            json.dumps(
                {
                    "ergonomics_deg": json.dumps([float(i % 30)] * 20),
                    "ergonomics_order_version": ERGONOMICS_ORDER_VERSION,
                }
            )
            for i in range(n)
        ]
        glove.create_dataset("provenance_json", data=np.array(provenance, dtype=object), dtype=h5py.string_dtype())
        teacher = recording.create_group("hand_tracking/retargeting_streams/adaptive.manus+fixed_wrist")
        teacher.attrs["joint_names"] = json.dumps(list(reversed(base.joint_names)))
        teacher.create_dataset("articulation_row", data=np.arange(n))
        teacher.create_dataset("capture_monotonic_ns", data=(np.arange(n) * 2e7).astype(np.int64))  # 50 Hz, 12 s
        teacher.create_dataset("joint_positions", data=np.tile(np.arange(22)[::-1] * 0.01, (n, 1)))

    steps = _fit_script().load_recording(path, base.joint_names)

    assert [len(step.timestamps) for step in steps] == [500, 100]  # 10 s chunks
    np.testing.assert_allclose(steps[0].targets_rad[0], np.arange(22) * 0.01)  # reordered to the table's joints
    assert steps[0].angles_rad.shape == (500, 20)


def test_bench_calibration_run_records_glove_teleoperation_fits_and_previews(tmp_path, monkeypatch, capsys):
    from argparse import Namespace

    from dex_teleop.hand_bench import launcher
    from dex_teleop.runtime.worker import RetargetingSnapshot
    from dex_teleop.tracking.manus_python_bridge import ERGONOMICS_ORDER, ERGONOMICS_ORDER_VERSION
    from dex_teleop.types import (
        FusedHandObservation,
        HandArticulationSample,
        Handedness,
        MEDIAPIPE_JOINT_NAMES,
        OPENXR_ANATOMICAL_WRIST_FRAME,
        RetargetedHandCommand,
        WristPoseSample,
    )

    clock = {"t": 1000.0}
    monkeypatch.setattr(launcher.time, "monotonic", lambda: clock["t"])
    base = _packaged()
    teacher = _scaled_teacher(base)
    output = tmp_path / "operator.yaml"
    args = Namespace(
        calibrate_joints=str(output), joint_table=None, retargeter="adaptive", manus_calibration="right.mcal"
    )
    run = launcher._JointCalibrationRun(args, auto=True)
    rng = np.random.default_rng(3)
    phase = rng.uniform(0, 2 * np.pi, 20)
    lp = LPFilter(0.2, reference_period=1 / 60.0)

    def snapshot(t):
        sdk_deg = 30.0 + 25.0 * np.sin(2 * np.pi * 0.4 * t + phase)  # glove ergonomics, SDK order
        decoder = np.radians(sdk_deg[[1, 0] + list(range(2, 20))])
        articulation = HandArticulationSample(
            timestamp=t,
            handedness=Handedness.RIGHT,
            joint_positions=dict(zip(MEDIAPIPE_JOINT_NAMES, np.zeros((21, 3)))),
            source="manus_integrated",
            schema="mediapipe21",
            coordinate_frame=OPENXR_ANATOMICAL_WRIST_FRAME,
            provenance={
                "ergonomics_deg": json.dumps(sdk_deg.tolist()),
                "ergonomics_order_version": ERGONOMICS_ORDER_VERSION,
            },
        )
        wrist = WristPoseSample(
            timestamp=t,
            handedness=Handedness.RIGHT,
            position=np.zeros(3),
            quaternion_xyzw=np.array([0.0, 0.0, 0.0, 1.0]),
            source="fixed",
            anatomical_frame=OPENXR_ANATOMICAL_WRIST_FRAME,
        )
        observation = FusedHandObservation(articulation, wrist)
        command = RetargetedHandCommand(
            t, Handedness.RIGHT, "sharpa", base.joint_names, teacher.map_angles(lp.next(decoder, t))
        )
        return RetargetingSnapshot(frame=None, command=command, observation=observation)

    assert len(ERGONOMICS_ORDER) == 20
    from dex_teleop.retargeting.joint_calibration import display_pose

    shown = set()
    while run.calibrating and clock["t"] < 1200.0:
        current = snapshot(clock["t"])
        result = run.snapshot(current)
        step = run.session.current_step
        if not run.calibrating or not step.display:
            assert (
                result is current
            )  # the free step (and the preview's first frame): glove teleoperation drives the hand
        else:  # the robot hand shows one of the step's poses to reach; glove teleoperation is recorded meanwhile
            names = [
                n
                for n in step.display
                if np.allclose(result.command.joint_positions, display_pose(n, base.joint_names))
            ]
            assert names
            shown.update(names)
        clock["t"] += 0.02
    assert shown == {name for step in CALIBRATION_STEPS for name in step.display}
    assert not run.calibrating and output.is_file() and output.with_suffix(".pairs.npz").is_file()
    printed = capsys.readouterr().out
    assert "Calibration saved" in printed and "thumb tip - pinky tip" in printed

    previewed = run.snapshot(snapshot(clock["t"]))
    calibrated = JointAngleRetargeter("sharpa", yaml.safe_load(output.read_text()), "right")
    assert previewed.command is not None and previewed.command.joint_names == calibrated.joint_names
    assert run.handles("toggle") and not run.handles("reset")
    run.key("toggle")  # SPACE in the preview: back to glove teleoperation
    current = snapshot(clock["t"] + 0.02)
    assert run.snapshot(current) is current


class _StubTeacher:
    """A landmark retargeter stand-in: the command is the wrist-to-thumb-tip x coordinate on every joint."""

    def __init__(self, joint_names):
        self.joint_names = tuple(reversed(joint_names))
        self.resets = 0

    def reset(self):
        self.resets += 1

    def retarget_landmarks(self, landmarks, apply_filter=True, timestamp=None):
        return np.full(len(self.joint_names), float(landmarks[4, 0])) + np.arange(len(self.joint_names)) * 1e-3


def test_reteach_recomputes_every_target_from_the_glove_skeleton_and_the_pairs_keep_it(tmp_path):
    from dex_teleop.retargeting.joint_calibration import reteach

    base = _packaged()
    steps = _teacher_steps(_scaled_teacher(base), frames=50)[:2]
    rng = np.random.default_rng(5)
    steps = [
        StepData(s.key, s.timestamps, s.angles_rad, s.targets_rad, rng.normal(size=(len(s.timestamps), 21, 3)))
        for s in steps
    ]
    teacher = _StubTeacher(base.joint_names)

    taught = reteach(steps, teacher, base.joint_names)

    assert teacher.resets == len(steps)
    expected = steps[1].landmarks_m[:, 4, 0][:, None] + np.arange(22)[::-1] * 1e-3  # reordered to the table's joints
    np.testing.assert_allclose(taught[1].targets_rad, expected)
    pairs = tmp_path / "with_skeleton.pairs.npz"
    save_pairs(pairs, base.joint_names, taught)
    np.testing.assert_allclose(load_pairs(pairs, base.joint_names)[0].landmarks_m, steps[0].landmarks_m)
    with pytest.raises(ValueError, match="no glove skeleton"):
        reteach(
            [StepData("bare", steps[0].timestamps, steps[0].angles_rad, steps[0].targets_rad)],
            teacher,
            base.joint_names,
        )


def test_session_keeps_the_glove_skeleton_of_every_frame():
    session = TeacherCalibrationSession(settle_s=0.0, minimum_samples=5)
    session.request_capture(0.0)
    t = 0.0
    while session.capturing:
        session.observe(np.zeros(20), np.zeros(22), t, t, landmarks=np.full((21, 3), t))
        session.update(t)
        t += 0.02
    data = session.data[CALIBRATION_STEPS[0].key]
    assert data.landmarks_m.shape == (len(data.timestamps), 21, 3)
    np.testing.assert_allclose(data.landmarks_m[:, 0, 0], data.timestamps)


def test_fit_script_reteaches_a_recording_from_its_glove_skeleton(tmp_path):
    from dex_teleop.tracking.manus_python_bridge import ERGONOMICS_ORDER_VERSION
    from dex_teleop.tracking.openxr import MEDIAPIPE_TO_OPENXR_JOINTS
    from dex_teleop.types import MEDIAPIPE_JOINT_NAMES

    base = _packaged()
    n = 300
    names = sorted(set(MEDIAPIPE_TO_OPENXR_JOINTS.values()) | {"extra_joint"})
    positions = np.zeros((n, len(names), 3))
    positions[:, names.index(MEDIAPIPE_TO_OPENXR_JOINTS[MEDIAPIPE_JOINT_NAMES[4]]), 0] = np.linspace(0.0, 0.1, n)
    path = tmp_path / "glove.hdf5"
    with h5py.File(path, "w") as recording:
        glove = recording.create_group("hand_tracking/articulation_streams/articulation.manus")
        glove.attrs["joint_names"] = json.dumps(names)
        glove.create_dataset("joint_positions", data=positions)
        glove.create_dataset("capture_monotonic_ns", data=(np.arange(n) * 2e7).astype(np.int64))
        provenance = [
            json.dumps(
                {"ergonomics_deg": json.dumps([10.0] * 20), "ergonomics_order_version": ERGONOMICS_ORDER_VERSION}
            )
            for _ in range(n)
        ]
        glove.create_dataset("provenance_json", data=np.array(provenance, dtype=object), dtype=h5py.string_dtype())

    steps = _fit_script().load_recording(path, base.joint_names, reteach_with=_StubTeacher(base.joint_names))

    assert sum(len(step.timestamps) for step in steps) == n  # every glove frame, no recorded commands needed
    np.testing.assert_allclose(steps[0].targets_rad[:, -1], np.linspace(0.0, 0.1, n)[: len(steps[0].timestamps)])


def test_session_shows_the_first_pose_until_the_movement_starts_then_each_in_turn():
    from dex_teleop.retargeting.joint_calibration import display_pose

    base = _packaged()
    session = TeacherCalibrationSession(settle_s=1.0)
    session.index = [step.key for step in CALIBRATION_STEPS].index("knuckles_claw")
    step = session.current_step

    def pose(name):
        return display_pose(name, base.joint_names)

    np.testing.assert_allclose(session.display(0.0, base.joint_names), pose(step.display[0]))  # waiting for SPACE
    session.request_capture(10.0)
    np.testing.assert_allclose(session.display(10.5, base.joint_names), pose(step.display[0]))  # getting ready
    for k in range(len(step.display) + 1):
        now = 10.0 + session.settle_s + (k + 0.5) * step.pace_s
        np.testing.assert_allclose(session.display(now, base.joint_names), pose(step.display[k % len(step.display)]))
    session.index = len(CALIBRATION_STEPS) - 1  # free: the robot follows glove teleoperation
    assert session.display(0.0, base.joint_names) is None
    for name in {name for step in CALIBRATION_STEPS for name in step.display}:  # every pose is within the joint limits
        # within the joint limits, up to the 0.1 deg rounding of DISPLAY_POSES
        assert np.all(pose(name) >= base.lower - 1e-3) and np.all(pose(name) <= base.upper + 1e-3), name
