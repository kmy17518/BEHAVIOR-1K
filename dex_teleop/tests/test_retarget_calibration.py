"""Operator settings for the landmark retargeter (--retarget-config) and its contact step after the low-pass."""

import copy
import importlib.util
from pathlib import Path

import numpy as np
import pytest
import yaml

from dex_teleop.retargeting import create_hand_retargeter
from dex_teleop.retargeting.joint_calibration import StepData, save_pairs
from dex_teleop.retargeting.landmark_calibration import (
    D1_MARGIN_MM,
    evaluate,
    fit_pinch_thresholds,
    measure,
    packaged_pinch_thresholds,
    report_lines,
)
from dex_teleop.retargeting.retargeter import LandmarkRetargeter, apply_operator_config

_TIPS = {"index": 8, "middle": 12, "ring": 16, "pinky": 20}


def _robot_landmarks(retargeter, qpos):
    """MediaPipe-21 points (m) from the robot itself: wrist = origin, then link1, link3, link4, tip of each finger."""

    optimizer = retargeter.optimizer
    points = optimizer.robot.compute_points_batch(qpos, optimizer.computed_link_indices, optimizer.computed_link_offsets)
    landmarks = np.zeros((21, 3))
    landmarks[0] = points[optimizer.origin_indices[0]]
    chain = (optimizer.link1_indices, optimizer.link3_indices, optimizer.link4_indices, optimizer.task_indices)
    for finger in range(optimizer.num_fingers):
        for joint, indices in enumerate(chain):
            landmarks[1 + 4 * finger + joint] = points[indices[finger]]
    return landmarks


def _tip_step(key, gaps_mm, hz=30.0):
    """A step whose glove skeleton only places the fingertips: row k of ``gaps_mm`` gives each finger's tip distance
    from the thumb tip (mm) in frame k."""

    gaps = np.asarray(gaps_mm, dtype=np.float64)
    landmarks = np.zeros((len(gaps), 21, 3))
    for j, finger in enumerate(_TIPS):
        direction = np.array([np.cos(j), np.sin(j), 0.3])
        landmarks[:, _TIPS[finger]] = gaps[:, [j]] / 1000.0 * direction / np.linalg.norm(direction)
    return StepData(key, np.arange(len(gaps)) / hz, np.zeros((len(gaps), 20)), np.zeros((len(gaps), 22)), landmarks)


def _pinches(holds_mm, frames=30, far=80.0):
    """'pinches': each finger in turn held at its gap for ``frames`` frames, the others ``far`` away."""

    rows = []
    for j, gap in enumerate(holds_mm):
        for _ in range(frames[j] if isinstance(frames, (list, tuple)) else frames):
            row = [far] * 4
            row[j] = gap
            rows.append(row)
    return _tip_step("pinches", rows)


def test_operator_config_merges_nested_settings_and_rejects_unknown_keys():
    base = LandmarkRetargeter.from_hand_model("sharpa").config
    before = copy.deepcopy(base)
    merged = apply_operator_config(
        base, {"retarget": {"pinch_thresholds": {"ring": {"d1": 2.5}}}, "calibration": {"created": "today"}}
    )
    assert merged["retarget"]["pinch_thresholds"]["ring"] == {"d1": 2.5, "d2": base["retarget"]["pinch_thresholds"]["ring"]["d2"]}
    assert merged["retarget"]["pinch_thresholds"]["index"] == base["retarget"]["pinch_thresholds"]["index"]
    assert base == before  # the base is not changed
    with pytest.raises(ValueError, match="retarget.w_shpae"):
        apply_operator_config(base, {"retarget": {"w_shpae": 1.0}})
    with pytest.raises(ValueError, match="retarget.pinch_thresholds.thumb"):
        apply_operator_config(base, {"retarget": {"pinch_thresholds": {"thumb": {"d1": 1.0}}}})
    with pytest.raises(ValueError, match="not operator settings"):
        apply_operator_config(base, {"optimizer": {"type": "x"}})


def test_create_hand_retargeter_lays_an_operator_file_over_the_packaged_config(tmp_path):
    path = tmp_path / "retarget_op.yaml"
    path.write_text(yaml.safe_dump({"retarget": {"pinch_thresholds": {"ring": {"d1": 2.5, "d2": 4.5}}}}))
    retargeter = create_hand_retargeter("adaptive", "sharpa", "right", retarget_config=str(path))
    packaged = create_hand_retargeter("adaptive", "sharpa", "right")
    ring = 2  # index, middle, ring, pinky
    assert retargeter.optimizer.d1[ring] == pytest.approx(2.5) and retargeter.optimizer.d2[ring] == pytest.approx(4.5)
    np.testing.assert_allclose(np.delete(retargeter.optimizer.d1, ring), np.delete(packaged.optimizer.d1, ring))
    with pytest.raises(ValueError, match="adaptive retargeter only"):
        create_hand_retargeter("joint", "sharpa", "right", retarget_config=str(path))
    with pytest.raises(FileNotFoundError):
        create_hand_retargeter("adaptive", "sharpa", "right", retarget_config=str(tmp_path / "missing.yaml"))


def test_contact_step_removes_an_overlap_the_filter_hands_it(monkeypatch):
    retargeter = LandmarkRetargeter.from_hand_model("sharpa")
    contact = retargeter.contact
    assert contact is not None and contact.allowance_m == pytest.approx(0.0005)  # configs/sharpa.yaml
    optimizer = retargeter.optimizer
    rng = np.random.default_rng(0)
    for _ in range(2000):  # a pose whose thumb pad sinks into a finger pad by more than 2 mm
        overlapping = rng.uniform(optimizer.opt_lower_bounds, optimizer.opt_upper_bounds)
        if contact.pad_distances(overlapping).min() < -0.002:
            break
    else:
        pytest.fail("no overlapping pose sampled")
    landmarks = _robot_landmarks(retargeter, np.zeros(len(retargeter.joint_names)))
    monkeypatch.setattr(optimizer, "solve", lambda keypoints: overlapping.copy())
    command = retargeter.retarget_landmarks(landmarks, timestamp=0.0)
    assert contact.pad_distances(command).min() >= -0.0005 - 2e-4
    off = copy.deepcopy(retargeter.config)
    off["contact"]["enabled"] = False
    plain = LandmarkRetargeter("sharpa", off, "right")
    assert plain.contact is None
    monkeypatch.setattr(plain.optimizer, "solve", lambda keypoints: overlapping.copy())
    np.testing.assert_allclose(plain.retarget_landmarks(landmarks, timestamp=0.0), overlapping)


def test_contact_step_is_skipped_for_the_left_hand():
    with pytest.warns(UserWarning, match="contact is ignored"):
        retargeter = LandmarkRetargeter.from_hand_model("sharpa", "left")
    assert retargeter.contact is None


def test_pinch_thresholds_widen_for_a_touch_past_the_packaged_band_only():
    packaged = packaged_pinch_thresholds()
    assert all(packaged[f] == {"d1": 2.0, "d2": 4.0} for f in packaged)  # the numbers below assume these
    steps = [
        # the ring's touch reaches past d1 - margin; the pinky held a touch for 5 frames only
        _pinches([12.0, 9.0, 18.0, 11.0], frames=[30, 30, 30, 5]),
        _tip_step("fist", [[35.0, 13.0, 60.0, 70.0]] * 30),
        _tip_step("thumb_side", [[31.0, 65.0, 85.0, 85.0]] * 30),
        _tip_step("free", [[5.0, 5.0, 5.0, 5.0]] * 30),  # free movement does not count as a clearance
    ]
    measured = measure(steps)
    assert measured["index"]["touch_gap_mm"] == pytest.approx(12.0)
    assert measured["index"]["clearance_mm"] == pytest.approx(31.0)
    assert measured["pinky"]["touch_gap_mm"] is None
    thresholds, notes = fit_pinch_thresholds(measured, packaged)
    # ring: d1 past its touch, the packaged 2 cm band beyond it
    assert thresholds["ring"] == {"d1": pytest.approx((18.0 + D1_MARGIN_MM) / 10.0), "d2": pytest.approx(4.3)}
    # index and middle touch well inside the packaged d1: kept (never lowered)
    assert thresholds["index"] == thresholds["middle"] == {"d1": 2.0, "d2": 4.0}
    # middle: the fist came within 13 mm, inside full pinch mode: a note
    assert any(note.startswith("middle:") and "13 mm" in note for note in notes)
    # pinky: too few held frames, the packaged thresholds, with a note
    assert thresholds["pinky"] == {"d1": 2.0, "d2": 4.0}
    assert measured["pinky"]["held_frames"] <= 5  # the frames entering and leaving the touch move fast: not held
    assert any(note.startswith("pinky:") and "held a touch" in note for note in notes)


def test_evaluate_scores_the_robot_and_reports(tmp_path):
    retargeter = LandmarkRetargeter.from_hand_model("sharpa")
    rng = np.random.default_rng(1)
    lower, upper = retargeter.optimizer.opt_lower_bounds, retargeter.optimizer.opt_upper_bounds
    poses = [lower + (upper - lower) * rng.uniform(0.1, 0.4, len(lower)) for _ in range(2)]
    frames = np.linspace(0.0, 1.0, 12)[:, None]
    qs = (1 - frames) * poses[0] + frames * poses[1]
    landmarks = np.stack([_robot_landmarks(retargeter, q) for q in qs])
    steps = [
        StepData(key, np.arange(len(qs)) / 30.0, np.zeros((len(qs), 20)), np.zeros((len(qs), 22)), landmarks)
        for key in ("pinches", "thumb_side", "open")
    ]
    result = evaluate(retargeter.config, steps)
    assert set(result["deepest_sinking"]) == {"index", "middle", "ring", "pinky"}
    assert result["solve_ms"]["median"] > 0.0
    lines = report_lines({"before": result, "after": result})
    assert any("Deepest" in line for line in lines) and any("Solve" in line for line in lines)


def test_fit_retarget_config_script_writes_a_file_the_retargeter_loads(tmp_path):
    path = Path(__file__).resolve().parents[1] / "scripts/fit_retarget_config.py"
    spec = importlib.util.spec_from_file_location("fit_retarget_config", path)
    script = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(script)
    joint_names = LandmarkRetargeter.from_hand_model("sharpa").joint_names
    steps = [_pinches([12.0, 9.0, 18.0, 11.0]), _tip_step("fist", [[35.0, 50.0, 60.0, 70.0]] * 30)]
    pairs = tmp_path / "joint_table_op.pairs.npz"
    save_pairs(pairs, joint_names, steps)
    output = tmp_path / "retarget_op.yaml"
    script.main([str(pairs), "--output", str(output), "--no-report"])
    written = yaml.safe_load(output.read_text())
    assert set(written) == {"retarget", "calibration"}
    assert written["retarget"]["pinch_thresholds"]["ring"]["d1"] == pytest.approx((18.0 + D1_MARGIN_MM) / 10.0)
    assert written["calibration"]["measured_mm"]["ring"]["touch_gap_mm"] == pytest.approx(18.0)
    loaded = create_hand_retargeter("adaptive", "sharpa", "right", retarget_config=str(output))
    assert loaded.optimizer.d1[2] == pytest.approx((18.0 + D1_MARGIN_MM) / 10.0)
    with pytest.raises(SystemExit, match="already exists"):
        script.main([str(pairs), "--output", str(output), "--no-report"])
    # a later fit starting from that file keeps it as the base
    again = tmp_path / "retarget_op2.yaml"
    script.main([str(pairs), "--output", str(again), "--no-report", "--retarget-config", str(output)])
    assert yaml.safe_load(again.read_text())["retarget"] == written["retarget"]


def _bench_snapshot(retargeter, t, phase):
    """A glove frame (skeleton from the robot itself, moving; MANUS ergonomics in the provenance) as the bench worker
    hands it over, with a zero command standing in for glove teleoperation's."""

    import json

    from dex_teleop.runtime.worker import RetargetingSnapshot
    from dex_teleop.tracking.manus_python_bridge import ERGONOMICS_ORDER_VERSION
    from dex_teleop.tracking.openxr import observation_to_hand_frame
    from dex_teleop.types import (
        FusedHandObservation,
        HandArticulationSample,
        Handedness,
        MEDIAPIPE_JOINT_NAMES,
        OPENXR_ANATOMICAL_WRIST_FRAME,
        RetargetedHandCommand,
        WristPoseSample,
    )

    lower, upper = retargeter.optimizer.opt_lower_bounds, retargeter.optimizer.opt_upper_bounds
    q = lower + (upper - lower) * (0.3 + 0.2 * np.sin(2 * np.pi * 0.3 * t + phase))
    articulation = HandArticulationSample(
        timestamp=t,
        handedness=Handedness.RIGHT,
        joint_positions=dict(zip(MEDIAPIPE_JOINT_NAMES, _robot_landmarks(retargeter, q))),
        source="manus_integrated",
        schema="mediapipe21",
        coordinate_frame=OPENXR_ANATOMICAL_WRIST_FRAME,
        provenance={
            "ergonomics_deg": json.dumps((20.0 + 10.0 * np.sin(t + phase[:20])).tolist()),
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
        t, Handedness.RIGHT, "sharpa", retargeter.joint_names, np.zeros(len(retargeter.joint_names))
    )
    return RetargetingSnapshot(frame=observation_to_hand_frame(observation), command=command, observation=observation)


def test_bench_retarget_calibration_records_fits_writes_and_previews(tmp_path, monkeypatch, capsys):
    from argparse import Namespace

    from dex_teleop.hand_bench import launcher
    from dex_teleop.retargeting.joint_calibration import load_pairs

    clock = {"t": 1000.0}
    monkeypatch.setattr(launcher.time, "monotonic", lambda: clock["t"])
    monkeypatch.setattr("subprocess.Popen", lambda command: pytest.fail("no report process expected"))
    output = tmp_path / "retarget_op.yaml"
    args = Namespace(calibrate_retarget=str(output), retarget_config=None, manus_calibration="right.mcal")
    run = launcher._RetargetCalibrationRun(args, auto=True)
    reference = run.start
    phase = np.random.default_rng(3).uniform(0, 2 * np.pi, len(reference.joint_names))
    while run.calibrating and clock["t"] < 1200.0:
        current = _bench_snapshot(reference, clock["t"], phase)
        result = run.snapshot(current)
        step = run.session.current_step
        if run.calibrating and step.display:  # the robot hand shows the step's pose; glove teleoperation is recorded
            assert result is not current and result.command.joint_names == reference.joint_names
        clock["t"] += 0.02
    assert not run.calibrating and output.is_file() and output.with_suffix(".pairs.npz").is_file()
    printed = capsys.readouterr().out
    assert "Calibration saved" in printed and "d1/d2" in printed and "--retarget-config" in printed
    written = yaml.safe_load(output.read_text())
    assert set(written["retarget"]) == {"pinch_thresholds"} and written["calibration"]["manus_calibration"] == "right.mcal"
    # the movements are saved with the glove skeleton, for refits and for the joint table (fit_joint_table.py --reteach)
    steps = load_pairs(output.with_suffix(".pairs.npz"), reference.joint_names)
    assert [step.key for step in steps][-2:] == ["pinches", "free"] and all(s.landmarks_m is not None for s in steps)
    # no touches in this fake movement: nothing changes, so no report process
    assert "Nothing to change" in printed and run.report_process is None

    current = _bench_snapshot(reference, clock["t"], phase)
    previewed = run.snapshot(current)
    assert previewed is not current and previewed.command.joint_names == reference.joint_names
    assert run.snapshot(current).command is previewed.command  # one solve per hand frame
    run.key("toggle")  # SPACE in the preview: the settings the calibration started from (the worker's command)
    assert "started from (configs/sharpa.yaml)" in capsys.readouterr().out
    current = _bench_snapshot(reference, clock["t"] + 0.02, phase)
    assert run.snapshot(current) is current


def test_bench_retarget_calibration_starts_the_report_in_a_separate_process(tmp_path, monkeypatch, capsys):
    from argparse import Namespace

    from dex_teleop.hand_bench import launcher

    started = []
    monkeypatch.setattr("subprocess.Popen", lambda command: started.append(command) or "process")
    start = tmp_path / "retarget_start.yaml"
    start.write_text(yaml.safe_dump({"retarget": {"w_pinch": 10.0}}))
    output = tmp_path / "retarget_op.yaml"
    args = Namespace(calibrate_retarget=str(output), retarget_config=str(start), manus_calibration=None)
    run = launcher._RetargetCalibrationRun(args, auto=True)
    run._start_report(tmp_path / "retarget_op.pairs.npz")
    (command,) = started
    assert command[2].endswith("scripts/fit_retarget_config.py") and "--report-only" in command
    assert command[command.index("--retarget-config") + 1] == str(output)
    assert command[command.index("--against") + 1] == str(start)
    assert run.report_process == "process"


def test_report_only_compares_two_settings_files(tmp_path, capsys):
    path = Path(__file__).resolve().parents[1] / "scripts/fit_retarget_config.py"
    spec = importlib.util.spec_from_file_location("fit_retarget_config", path)
    script = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(script)
    retargeter = LandmarkRetargeter.from_hand_model("sharpa")
    phase = np.random.default_rng(4).uniform(0, 2 * np.pi, len(retargeter.joint_names))
    lower, upper = retargeter.optimizer.opt_lower_bounds, retargeter.optimizer.opt_upper_bounds
    times = np.arange(10) / 30.0
    landmarks = np.stack(
        [_robot_landmarks(retargeter, lower + (upper - lower) * (0.3 + 0.2 * np.sin(t + phase))) for t in times]
    )
    steps = [StepData(key, times, np.zeros((10, 20)), np.zeros((10, 22)), landmarks) for key in ("pinches", "open")]
    pairs = tmp_path / "op.pairs.npz"
    save_pairs(pairs, retargeter.joint_names, steps)
    settings = tmp_path / "retarget_op.yaml"
    settings.write_text(yaml.safe_dump({"retarget": {"pinch_thresholds": {"ring": {"d1": 2.5, "d2": 4.5}}}}))
    script.main([str(pairs), "--report-only", "--retarget-config", str(settings), "--jobs", "1"])
    printed = capsys.readouterr().out
    assert "packaged" in printed and "retarget_op" in printed and "Deepest" in printed
    with pytest.raises(SystemExit, match="not both"):
        script.main([str(pairs), "--report-only", "--output", str(tmp_path / "x.yaml")])
    with pytest.raises(SystemExit, match="--output"):
        script.main([str(pairs)])
