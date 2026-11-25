"""Hand bench: fixed Sharpa hand scene, camera rig, and finger-only CLI (no simulator required)."""

from functools import partial
from pathlib import Path

import numpy as np
import pytest
import torch as th
import yaml

from dex_teleop.arat.camera_rig import camera_rig_names, layout_camera_ids, load_camera_rig
from dex_teleop.hand_bench import (
    CAMERA_LAYOUT,
    DEFAULT_CAMERA_RIG,
    HAND_BENCH_PATH,
    ROBOT_NAME,
    ROBOT_PRIM_PATH,
    TABLE_NAME,
    build_hand_bench_config,
    hand_pose_error,
    hidden_prim_names,
    load_hand_bench_scene,
    reset_joint_positions,
)
from dex_teleop.hand_bench import launcher
from dex_teleop.hands import SHARPA_ACTION_JOINTS
from dex_teleop.tracking import FIXED_WRIST_SOURCE_NAME, FixedWristSource
from dex_teleop.types import Handedness


class _IdleSource:
    def start(self):
        pass

    def check_health(self):
        pass

    def close(self):
        pass

    def read_articulation(self, handedness):
        return None


def test_scene_definition_pins_the_arm_and_keeps_the_hand_visible():
    scene = load_hand_bench_scene()

    assert len(scene.robot.arm_joint_positions) == 7
    assert scene.robot.expected_hand_pose.link == "right_hand_C_MC"
    assert "panda_" in scene.robot.hidden_prim_prefixes
    assert not any(prefix.startswith("right_hand") for prefix in scene.robot.hidden_prim_prefixes)
    assert scene.table.tabletop_height > 0.5
    assert len(scene.lights) >= 1
    # The hand pose is above the table centre, palm toward the operator (-X), fingers up.
    position = np.asarray(scene.robot.expected_hand_pose.position)
    assert position[2] > scene.table.tabletop_height + 0.05
    x, y, z, w = scene.robot.expected_hand_pose.orientation_xyzw
    rotation = np.array(
        [
            [1 - 2 * (y * y + z * z), 2 * (x * y - w * z), 2 * (x * z + w * y)],
            [2 * (x * y + w * z), 1 - 2 * (x * x + z * z), 2 * (y * z - w * x)],
            [2 * (x * z - w * y), 2 * (y * z + w * x), 1 - 2 * (x * x + y * y)],
        ]
    )
    palm_normal, thumb_axis, finger_axis = rotation[:, 0], rotation[:, 1], rotation[:, 2]
    assert palm_normal[0] < -0.9
    assert thumb_axis[1] < -0.9
    assert finger_axis[2] > 0.9


def test_reset_pose_is_held_arm_plus_open_hand():
    scene = load_hand_bench_scene()
    reset = reset_joint_positions(scene)

    assert len(reset) == 7 + len(SHARPA_ACTION_JOINTS)
    assert tuple(reset[:7]) == scene.robot.arm_joint_positions
    assert reset[7:] == [0.0] * len(SHARPA_ACTION_JOINTS)


def test_environment_config_holds_the_arm_and_exposes_only_fingers():
    scene = load_hand_bench_scene()
    config = build_hand_bench_config(scene, viewport_name=None)

    robot = config["robots"][0]
    arm = robot["controller_config"]["arm_0"]
    assert robot["name"] == ROBOT_NAME
    assert arm["name"] == "NullJointController"
    assert th.allclose(arm["default_goal"], th.tensor(scene.robot.arm_joint_positions, dtype=th.float32))
    assert robot["controller_config"]["gripper_0"]["mode"] == "independent"
    assert robot["reset_joint_pos"] == reset_joint_positions(scene)
    assert robot["fixed_base"] is True
    assert list(robot["position"]) == list(scene.robot.position)
    assert config["task"] == {"type": "DummyTask"}
    assert config["scene"]["use_skybox"] is False
    assert config["scene"]["floor_plane_color"] == list(scene.floor_plane_color)
    objects = {obj["name"]: obj for obj in config["objects"]}
    assert objects[TABLE_NAME]["type"] == "DatasetObject"
    assert objects[TABLE_NAME]["dataset_name"] == scene.table.dataset_name
    assert objects[TABLE_NAME]["fixed_base"] is True
    for light in scene.lights:
        assert objects[light["name"]]["type"] == "LightObject"
    sensors = {sensor["name"]: sensor for sensor in config["env"]["external_sensors"]}
    assert set(sensors) == {"hand_bench_dorsal_camera", "hand_bench_palmar_camera"}
    assert all(sensor["modalities"] == [] for sensor in sensors.values())
    assert all(sensor["sensor_kwargs"]["viewport_name"] is None for sensor in sensors.values())

    with_rgb = build_hand_bench_config(scene, sensor_modalities=("rgb",))
    assert all(sensor["modalities"] == ["rgb"] for sensor in with_rgb["env"]["external_sensors"])
    assert all(sensor["sensor_kwargs"]["viewport_name"] == "Viewport" for sensor in with_rgb["env"]["external_sensors"])


def test_hand_bench_camera_rig_uses_the_joylo_toggle_key():
    assert DEFAULT_CAMERA_RIG in camera_rig_names()
    rig = load_camera_rig(DEFAULT_CAMERA_RIG)
    layout = rig.layout(CAMERA_LAYOUT)

    assert layout["viewports"]["main"]["camera"] == "dorsal"
    assert layout["toggles"] == [{"key": "B", "viewport": "main", "cameras": ["dorsal", "palmar"]}]
    assert layout_camera_ids(rig, CAMERA_LAYOUT) == ("dorsal", "palmar")
    assert layout["workspace"]["viewport_only"] is True
    for camera_id in ("dorsal", "palmar"):
        camera = rig.camera(camera_id)
        assert camera["parent"] == {"frame": "scene"}
        assert rig.calibration(camera_id)["image_width"] == 1080
    # Dorsal looks from behind the back of the hand (+X), palmar from the operator side (-X); both above.
    assert rig.camera("dorsal")["pose"]["position"][0] > 0 > rig.camera("palmar")["pose"]["position"][0]
    assert all(rig.camera(camera_id)["pose"]["position"][2] > 1.2 for camera_id in ("dorsal", "palmar"))
    assert ROBOT_PRIM_PATH.endswith(f"__{ROBOT_NAME}")


def test_hidden_prim_names_and_pose_error():
    names = ("panda_base", "panda_link7", "right_hand_C_MC", "right_thumb_PP", "right_wrist_camera_mount")
    assert hidden_prim_names(names, ("panda_", "right_wrist_camera_")) == (
        "panda_base",
        "panda_link7",
        "right_wrist_camera_mount",
    )
    expected = load_hand_bench_scene().robot.expected_hand_pose
    same = hand_pose_error(expected.position, expected.orientation_xyzw, expected)
    flipped_sign = hand_pose_error(expected.position, -np.asarray(expected.orientation_xyzw), expected)
    moved = hand_pose_error(np.asarray(expected.position) + [0.0, 0.0, 0.02], expected.orientation_xyzw, expected)
    assert same == pytest.approx((0.0, 0.0), abs=1e-6)
    assert flipped_sign == pytest.approx((0.0, 0.0), abs=1e-6)
    assert moved[0] == pytest.approx(0.02)


def test_scene_yaml_rejects_hiding_the_hand(tmp_path: Path):
    raw = yaml.safe_load(HAND_BENCH_PATH.read_text(encoding="utf-8"))
    raw["scene"]["robot"]["hidden_prim_prefixes"] = ["panda_", "right_hand_C"]
    path = tmp_path / "hand_bench.yaml"
    path.write_text(yaml.safe_dump(raw), encoding="utf-8")

    with pytest.raises(ValueError, match="may not hide the Sharpa hand"):
        load_hand_bench_scene(path)


@pytest.mark.parametrize(
    "argv",
    [
        ["--wrist-source", "manus"],
        ["--wrist-source=quest"],
        ["--tracking-yaw-deg", "90"],
        ["--manus-core-calibration", "manus-core-right.json"],
        ["--record-wrist-source", "quest"],
        ["--manus-expected-tracker-id", "ultimate-right"],
    ],
)
def test_cli_refuses_wrist_tracking_options(argv):
    with pytest.raises(SystemExit, match="disables wrist tracking"):
        launcher.reject_wrist_options(argv)
    with pytest.raises(SystemExit):
        launcher._parser().parse_args(argv)


def test_cli_accepts_only_finger_sources():
    parser = launcher._parser()
    for source in ("quest", "manus"):
        args = parser.parse_args(["--hand-source", source])
        assert args.hand_source == source
    for rejected in ("hts", "ovxr", "vive"):
        with pytest.raises(SystemExit):
            parser.parse_args(["--hand-source", rejected])
    manus = parser.parse_args(["--hand-source", "manus", "--manus-calibration", "right.mcal"])
    launcher._validate_args(manus)
    with pytest.raises(SystemExit, match="require --hand-source manus"):
        launcher._validate_args(parser.parse_args(["--manus-calibration", "right.mcal"]))
    with pytest.raises(SystemExit, match="--manus-mode remote"):
        launcher._validate_args(parser.parse_args(["--hand-source", "manus", "--manus-core-host", "10.0.0.2"]))
    with pytest.raises(SystemExit, match="drop --view-only"):
        launcher._validate_args(parser.parse_args(["--view-only", "--screenshot-dir", "shots"]))


def test_joint_retargeter_needs_a_source_with_joint_angles():
    parser = launcher._parser()
    launcher._validate_args(parser.parse_args(["--hand-source", "manus", "--retargeter", "joint"]))
    launcher._validate_args(parser.parse_args(["--hand-source", "dexemg", "--retargeter", "joint"]))
    launcher._validate_args(parser.parse_args(["--view-only", "--retargeter", "joint"]))
    with pytest.raises(SystemExit, match="--hand-source quest does not send"):
        launcher._validate_args(parser.parse_args(["--hand-source", "quest", "--retargeter", "joint"]))
    with pytest.raises(SystemExit, match="only --manus-backend python"):
        launcher._validate_args(
            parser.parse_args(["--hand-source", "manus", "--manus-backend", "native", "--retargeter", "joint"])
        )
    assert parser.parse_args([]).retargeter == "adaptive"


def test_joint_calibration_options(tmp_path):
    parser = launcher._parser()
    output = tmp_path / "operator.yaml"
    args = parser.parse_args(["--hand-source", "manus", "--calibrate-joints", str(output)])
    launcher._validate_args(args)
    assert args.retargeter == "adaptive"  # the teacher: glove teleoperation
    with pytest.raises(SystemExit, match="drop --retargeter joint"):
        launcher._validate_args(parser.parse_args(["--hand-source", "manus", "--retargeter", "joint", "--calibrate-joints", str(output)]))
    with pytest.raises(SystemExit, match="runs on its own"):
        launcher._validate_args(parser.parse_args(["--hand-source", "manus", "--calibrate-joints", str(output), "--record"]))
    with pytest.raises(SystemExit, match="--hand-source manus"):
        launcher._validate_args(parser.parse_args(["--hand-source", "dexemg", "--calibrate-joints", str(output)]))
    with pytest.raises(SystemExit, match="only --manus-backend python"):
        launcher._validate_args(
            parser.parse_args(["--hand-source", "manus", "--manus-backend", "native", "--calibrate-joints", str(output)])
        )
    output.write_text("joints: {}\n")
    with pytest.raises(SystemExit, match="already exists"):
        launcher._validate_args(parser.parse_args(["--hand-source", "manus", "--calibrate-joints", str(output)]))
    launcher._validate_args(  # a previous table as the starting point
        parser.parse_args(["--hand-source", "manus", "--joint-table", str(output), "--calibrate-joints", str(tmp_path / "next.yaml")])
    )
    with pytest.raises(SystemExit, match="requires --retargeter joint"):
        launcher._validate_args(parser.parse_args(["--hand-source", "manus", "--joint-table", str(output)]))
    with pytest.raises(SystemExit, match="no such file"):
        launcher._validate_args(
            parser.parse_args(["--hand-source", "manus", "--retargeter", "joint", "--joint-table", str(tmp_path / "x.yaml")])
        )
    launcher._validate_args(parser.parse_args(["--hand-source", "manus", "--retargeter", "joint", "--joint-table", str(output)]))


def test_contact_pull_flag():
    parser = launcher._parser()
    assert parser.parse_args([]).contact_pull is False  # off by default
    launcher._validate_args(parser.parse_args(["--hand-source", "manus", "--retargeter", "joint", "--contact-pull"]))
    with pytest.raises(SystemExit, match="--contact-pull requires --retargeter joint"):
        launcher._validate_args(parser.parse_args(["--hand-source", "manus", "--contact-pull"]))


def test_calibrate_retarget_flag(tmp_path):
    parser = launcher._parser()
    output = tmp_path / "retarget_op.yaml"
    args = parser.parse_args(["--hand-source", "manus", "--calibrate-retarget", str(output)])
    launcher._validate_args(args)
    assert args.retargeter == "adaptive" and args.calibrate_retarget == str(output)
    with pytest.raises(SystemExit, match="--hand-source manus"):
        launcher._validate_args(parser.parse_args(["--hand-source", "quest", "--calibrate-retarget", str(output)]))
    with pytest.raises(SystemExit, match="drop --retargeter"):
        launcher._validate_args(
            parser.parse_args(["--hand-source", "manus", "--retargeter", "joint", "--calibrate-retarget", str(output)])
        )
    with pytest.raises(SystemExit, match="separate sessions"):
        launcher._validate_args(
            parser.parse_args(
                ["--hand-source", "manus", "--calibrate-retarget", str(output), "--calibrate-joints", str(tmp_path / "t.yaml")]
            )
        )
    with pytest.raises(SystemExit, match="only --manus-backend python"):
        launcher._validate_args(
            parser.parse_args(["--hand-source", "manus", "--manus-backend", "native", "--calibrate-retarget", str(output)])
        )
    with pytest.raises(SystemExit, match="runs on its own"):
        launcher._validate_args(parser.parse_args(["--hand-source", "manus", "--calibrate-retarget", str(output), "--record"]))
    output.write_text("retarget: {}\n")
    with pytest.raises(SystemExit, match="already exists"):
        launcher._validate_args(parser.parse_args(["--hand-source", "manus", "--calibrate-retarget", str(output)]))
    launcher._validate_args(  # an earlier calibration as the starting point
        parser.parse_args(
            ["--hand-source", "manus", "--retarget-config", str(output), "--calibrate-retarget", str(tmp_path / "v2.yaml")]
        )
    )


def test_retarget_config_flag(tmp_path):
    parser = launcher._parser()
    assert parser.parse_args([]).retarget_config is None
    operator = tmp_path / "retarget_op.yaml"
    with pytest.raises(SystemExit, match="no such file"):
        launcher._validate_args(parser.parse_args(["--hand-source", "manus", "--retarget-config", str(operator)]))
    operator.write_text(yaml.safe_dump({"retarget": {"pinch_thresholds": {"ring": {"d1": 2.5}}}}))
    launcher._validate_args(parser.parse_args(["--hand-source", "manus", "--retarget-config", str(operator)]))
    launcher._validate_args(  # the --calibrate-joints teacher's settings
        parser.parse_args(
            ["--hand-source", "manus", "--retarget-config", str(operator), "--calibrate-joints", str(tmp_path / "t.yaml")]
        )
    )
    with pytest.raises(SystemExit, match="--retarget-config requires --retargeter adaptive"):
        launcher._validate_args(
            parser.parse_args(["--hand-source", "manus", "--retargeter", "joint", "--retarget-config", str(operator)])
        )
    args = parser.parse_args(["--hand-source", "quest", "--retarget-config", str(operator)])
    worker = launcher.create_worker(args, articulation_source=_IdleSource())
    assert worker.retargeter.optimizer.d1[2] == pytest.approx(2.5)
    from dex_teleop.omnigibson.hand_tracking_recording import HandTrackingRecordingSession

    session = HandTrackingRecordingSession()
    launcher.set_recording_metadata(session, worker, args)
    retargeting = session.writer_kwargs()["stream_metadata"]["adaptive.quest+fixed_wrist"]
    assert retargeting["operator_configuration"]["file"] == "retarget_op.yaml"


def test_hand_bench_rig_docks_emg_panels():
    panels = load_camera_rig(DEFAULT_CAMERA_RIG).layout(CAMERA_LAYOUT)["panels"]

    assert panels["emg"]["dock"]["parent"] == "main"
    assert panels["emg"]["dock"]["position"] == "right"
    assert panels["decoder"]["dock"]["parent"] == "OYMotion EMG"


def test_recording_and_emg_cli_rules():
    parser = launcher._parser()
    emg = parser.parse_args(["--emg", "--emg-device", "D8:71:4D:8D:99:92", "--display", "decoder"])
    launcher._validate_args(emg)
    assert emg.record is True and emg.visualize_decoder is True
    record_only = parser.parse_args(["--record", "--recording-path", "out.hdf5"])
    launcher._validate_args(record_only)
    assert record_only.emg is False
    for argv, message in (
        (["--emg-device", "x"], "require --emg"),
        (["--emg-notch", "50"], "require --emg"),
        (["--recording-path", "x.hdf5"], "requires --record or --emg"),
        (["--emg", "--view-only"], "drop --view-only"),
        (["--record", "--screenshot-dir", "shots"], "drop --view-only"),
        (["--emg", "--no-emg-display", "--display", "decoder"], "requires the EMG display"),
        (["--emg", "--emg2pose-device", "cpu"], "require --visualize-decoder"),
        (["--emg", "--emg-connect-timeout", "0"], "must be positive"),
    ):
        with pytest.raises(SystemExit, match=message):
            launcher._validate_args(parser.parse_args(argv))
    path = launcher.default_recording_path(now=0.0)
    assert path.parent == launcher.DEFAULT_RECORDING_ROOT
    assert path.name.startswith("hand_bench_") and path.suffix == ".hdf5"


def test_create_emg_session_mirrors_the_arat_launcher_defaults(tmp_path: Path):
    args = launcher._parser().parse_args(["--emg", "--no-emg-lpf", "--emg-notch", "both", "--emg-device", "OYWW"])
    launcher._validate_args(args)

    session = launcher.create_emg_session(args, tmp_path / "bench.hdf5")

    assert session.output_path.name == f".bench.hdf5.{__import__('os').getpid()}.emg.in_progress.hdf5"
    assert session.device == "OYWW" and session.adapter == "hci0"
    assert (session.filter_hpf, session.filter_lpf, session.filter_notch) == (True, False, "both")
    assert session.decoder_hand == "right" and session.visualize_decoder is False


def test_recording_metadata_describes_the_fixed_wrist_and_retargeter():
    from dex_teleop.omnigibson.hand_tracking_recording import HandTrackingRecordingSession

    args = launcher._parser().parse_args(["--hand-source", "quest", "--port", "9100"])
    worker = launcher.create_worker(args, articulation_source=_IdleSource())
    session = HandTrackingRecordingSession()

    launcher.set_recording_metadata(session, worker, args)

    metadata = session.writer_kwargs()["stream_metadata"]
    assert metadata["articulation.quest"]["endpoint"] == "udp://0.0.0.0:9100"
    fixed = metadata["wrist.fixed_wrist"]
    assert fixed["provider"].startswith("FixedWristSource")
    assert fixed["position"] == [0.0, 0.0, 0.0] and fixed["quaternion_xyzw"] == [0.0, 0.0, 0.0, 1.0]
    control = metadata["wrist.fixed_wrist.control"]
    assert control["maximum_skew_seconds"] == 0.0 and control["articulation_to_wrist"] is None
    retargeting = metadata["adaptive.quest+fixed_wrist"]
    assert retargeting["backend"] == "adaptive" and retargeting["hand_model"] == "sharpa"
    assert retargeting["configuration"]["file"] == "sharpa.yaml"
    assert retargeting["configuration"]["sha256"] != "unavailable"


def test_tracking_process_records_the_same_metadata_as_the_in_process_worker():
    from dex_teleop.omnigibson.hand_tracking_recording import HandTrackingRecordingSession
    from dex_teleop.runtime import ProcessTrackingWorker

    args = launcher._parser().parse_args(["--hand-source", "quest", "--port", "9100"])
    assert args.tracking_process is True
    in_process = HandTrackingRecordingSession()
    launcher.set_recording_metadata(in_process, launcher.create_worker(args, articulation_source=_IdleSource()), args)

    worker = ProcessTrackingWorker(partial(launcher.create_worker, args, articulation_source=_IdleSource()))
    worker.start()
    try:
        assert worker.retargeting_stream == "adaptive.quest+fixed_wrist"
        child = HandTrackingRecordingSession()
        launcher.set_recording_metadata(child, worker, args)
    finally:
        worker.close()

    assert child.writer_kwargs()["stream_metadata"] == in_process.writer_kwargs()["stream_metadata"]


def test_create_worker_pins_the_wrist_to_the_selected_finger_source():
    args = launcher._parser().parse_args(["--hand-source", "quest"])
    source = _IdleSource()

    worker = launcher.create_worker(args, articulation_source=source)

    assert set(worker.sources) == {"quest", FIXED_WRIST_SOURCE_NAME}
    assert worker.articulation_source == "quest"
    assert worker.wrist_source == FIXED_WRIST_SOURCE_NAME
    assert isinstance(worker.sources["quest"], FixedWristSource)
    assert worker.sources["quest"] is worker.sources[FIXED_WRIST_SOURCE_NAME]
    assert worker.sources["quest"].articulation_source is source
    assert worker.retargeting_stream == "adaptive.quest+fixed_wrist"
    assert worker.handedness == Handedness.RIGHT
    # URDF order differs from the execution order; the finger adapter maps by name.
    assert set(worker.retargeter.joint_names) == set(SHARPA_ACTION_JOINTS)
