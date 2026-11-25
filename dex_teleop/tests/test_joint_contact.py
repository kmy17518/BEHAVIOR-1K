import copy
import json
from pathlib import Path

import numpy as np
import pytest

from dex_teleop.emg.hand_model import ANGLE_NAMES
from dex_teleop.retargeting import create_hand_retargeter
from dex_teleop.retargeting.contact import PadContactRefiner
from dex_teleop.retargeting.joint import JointAngleRetargeter, parse_product
from dex_teleop.retargeting.joint_calibration import THUMB_PRODUCT_TERMS, StepData, fit_joint_table_to_teacher
from dex_teleop.retargeting.optimizer import LPFilter


def _table_without_contact():
    config = copy.deepcopy(create_hand_retargeter("joint", "sharpa", "right").config)
    config["contact"] = {"enabled": False}
    return JointAngleRetargeter("sharpa", config, "right")


def test_products_parse_and_add_to_the_row():
    assert parse_product("THUMB_IP_FE*THUMB_CMC_FE") == parse_product("THUMB_CMC_FE*THUMB_IP_FE")
    with pytest.raises(ValueError, match="joined by"):
        parse_product("THUMB_CMC_FE+THUMB_IP_FE")
    base = _table_without_contact()
    config = copy.deepcopy(base.config)
    config["joints"]["right_thumb_IP"] = {
        "angles": {"THUMB_IP_FE": 0.5},
        "products": {"THUMB_IP_FE*THUMB_IP_FE": 0.25},
        "offset_deg": 0.0,
    }
    table = JointAngleRetargeter("sharpa", config, "right")
    angles = np.zeros(len(ANGLE_NAMES))
    angles[ANGLE_NAMES.index("THUMB_IP_FE")] = 0.8
    k = table.joint_names.index("right_thumb_IP")
    assert table.map_angles(angles)[k] == pytest.approx(0.5 * 0.8 + 0.25 * 0.64)


def test_fit_learns_thumb_products_the_teacher_uses():
    base = _table_without_contact()
    teacher_config = copy.deepcopy(base.config)
    for name in base.joint_names:
        if "thumb" in name:
            teacher_config["joints"][name]["products"] = {
                "THUMB_CMC_FE*INDEX_PIP_FE": 0.6,
                "THUMB_MCP_FE*THUMB_MCP_FE": -0.4,
            }
    teacher = JointAngleRetargeter("sharpa", teacher_config, "right")
    rng = np.random.default_rng(2)
    steps = []
    for k in range(6):
        t = np.arange(300) / 50.0 + 100.0 * k
        angles = np.radians(
            35.0 + 30.0 * np.sin(2 * np.pi * rng.uniform(0.2, 0.6, 20) * t[:, None] + rng.uniform(0, 6, 20))
        )
        lp = LPFilter(0.2, reference_period=1 / 60.0)
        steps.append(
            StepData(f"s{k}", t, angles, np.stack([teacher.map_angles(lp.next(a, ti)) for a, ti in zip(angles, t)]))
        )

    with_products, fit_with = fit_joint_table_to_teacher(
        base.config, base.joint_names, steps, lower=base.lower, upper=base.upper
    )
    without, fit_without = fit_joint_table_to_teacher(
        base.config, base.joint_names, steps, lower=base.lower, upper=base.upper, thumb_products=False
    )
    thumb = [k for k, name in enumerate(base.joint_names) if "thumb" in name]

    def error(predictions):
        return np.degrees(np.abs(predictions["held_out"] - predictions["targets"]))[:, thumb].mean()

    assert error(fit_with) < 0.5 < error(fit_without)
    assert set(with_products["joints"]["right_thumb_CMC_FE"]["products"]) == set(THUMB_PRODUCT_TERMS)
    from dex_teleop.retargeting.joint_calibration import finger_thumb_terms

    angles, products = finger_thumb_terms("index")  # finger rows read the thumb too
    assert set(with_products["joints"]["right_index_MCP_FE"]["products"]) == set(products)
    assert set(angles) <= set(with_products["joints"]["right_index_MCP_FE"]["angles"])
    assert "products" not in with_products["joints"]["right_pinky_CMC"]
    assert "THUMB_CMC_FE*MIDDLE_PIP_FE" in finger_thumb_terms("middle")[1]


def _pinch_pose(names, thumb_cmc_fe=60.5):
    pose = {
        "thumb_CMC_FE": thumb_cmc_fe,
        "thumb_CMC_AA": 10.9,
        "thumb_MCP_FE": 16.4,
        "thumb_MCP_AA": -10.3,
        "thumb_IP": 15.1,
        "index_MCP_FE": 35.0,
        "index_PIP": 40.0,
        "index_DIP": 20.0,
    }
    return np.radians([pose.get(name.removeprefix("right_"), 0.0) for name in names])


def test_contact_leaves_a_hand_with_the_pads_apart_alone():
    refiner = PadContactRefiner()
    open_hand = np.zeros(len(refiner.joint_names))
    np.testing.assert_array_equal(refiner.refine(open_hand), open_hand)
    assert np.all(refiner.pulls(open_hand) == 0.0)


def _sinking_pinch(refiner):
    """A thumb pose (within the thumb's range) whose pad is 4 mm inside the index pad."""

    from scipy.optimize import minimize

    start = _pinch_pose(refiner.joint_names)
    thumb = [k for k, name in enumerate(refiner.joint_names) if "thumb" in name]

    def sink_by_4mm(x):
        q = start.copy()
        q[thumb] = x
        return (refiner.pad_distances(q)[0] + 0.004) ** 2 * 1e6

    x0 = np.clip(start[thumb], refiner.lower[thumb], refiner.upper[thumb])
    found = minimize(sink_by_4mm, x0, method="L-BFGS-B", bounds=list(zip(refiner.lower[thumb], refiner.upper[thumb])))
    sinking = start.copy()
    sinking[thumb] = found.x
    assert refiner.pad_distances(sinking)[0] < -0.003, "no sinking pinch found for the test"
    return sinking


def test_contact_turns_a_sinking_thumb_into_a_touch():
    refiner = PadContactRefiner()
    sinking = _sinking_pinch(refiner)
    refined = refiner.refine(sinking)
    # back to touching: no deeper than the compliant allowance (1 mm)
    assert -refiner.allowance_m - 0.0005 < refiner.pad_distances(refined)[0] < 0.001
    assert np.degrees(np.abs(refined - sinking)).max() < 10.0  # by a small change
    assert refined[refiner.joint_names.index("right_thumb_MCP_FE")] >= 0.0  # never bent backwards


def _near_pinch(refiner, gap_m=0.005):
    """A thumb pose whose pad is ``gap_m`` from the index pad (not touching yet)."""

    from scipy.optimize import minimize

    start = _pinch_pose(refiner.joint_names)
    thumb = [k for k, name in enumerate(refiner.joint_names) if "thumb" in name]

    def at_gap(x):
        q = start.copy()
        q[thumb] = x
        return (refiner.pad_distances(q)[0] - gap_m) ** 2 * 1e6

    x0 = np.clip(start[thumb], refiner.lower[thumb], refiner.upper[thumb])
    found = minimize(at_gap, x0, method="L-BFGS-B", bounds=list(zip(refiner.lower[thumb], refiner.upper[thumb])))
    near = start.copy()
    near[thumb] = found.x
    assert abs(refiner.pad_distances(near)[0] - gap_m) < 0.001
    return near


def test_contact_leaves_a_pinch_that_has_not_touched_yet_alone():
    refiner = PadContactRefiner()
    near = _near_pinch(refiner)
    np.testing.assert_array_equal(refiner.refine(near), near)  # no pull by default: nothing sticks


def test_contact_stops_the_pads_at_contact_at_once():
    refiner = PadContactRefiner()
    apart, sinking = _pinch_pose(refiner.joint_names, thumb_cmc_fe=20.0), _sinking_pinch(refiner)
    times = np.arange(10) / 60.0
    for q, t in zip([apart] * 5 + [sinking] * 5, times):
        out = refiner.refine(q, t)
        assert refiner.pad_distances(out)[0] > -0.0005  # never pressing in, from the first contact frame on


def test_contact_pull_closes_a_near_pinch_slowly_and_never_presses_in():
    refiner = PadContactRefiner({"attract": True})
    near = _near_pinch(refiner, 0.006)
    times = np.arange(120) / 60.0
    gaps = np.array([refiner.pad_distances(refiner.refine(near, t))[0] for t in times])
    assert gaps[0] > 0.005 and gaps[3] > 0.003  # no snap: the first frames barely move
    assert gaps[60] < 0.0015  # closed within about a second
    assert np.all(np.diff(gaps[:60]) <= 1e-4)  # steadily, without going back and forth
    assert gaps.min() > -0.0005  # and stopped at contact
    refiner.reset()
    assert refiner.pad_distances(refiner.refine(near, 10.0))[0] > 0.005  # a reset starts from no pull again


def test_contact_pull_flag_reaches_the_table():
    from dex_teleop.retargeting.joint import with_contact_pull

    pulled = create_hand_retargeter("joint", "sharpa", "right", contact_pull=True)
    assert pulled.contact is not None and pulled.contact.attract
    assert not create_hand_retargeter("joint", "sharpa", "right").contact.attract  # off by default
    config = with_contact_pull({"joints": {}, "contact": {"enabled": False}})
    assert config["contact"] == {"enabled": True, "attract": True}
    with pytest.raises(ValueError, match="joint retargeter only"):
        create_hand_retargeter("adaptive", "sharpa", "right", contact_pull=True)


def test_contact_with_pull_and_pad_facing_turns_the_pads_toward_each_other():
    facing = PadContactRefiner({"attract": True, "w_face": 30.0, "pull_smoothing": 1.0})
    plain = PadContactRefiner({"attract": True, "pull_smoothing": 1.0})
    sinking = _sinking_pinch(plain)
    _, normals = facing._faces(facing.refine(sinking), with_jacobians=False)
    _, plain_normals = plain._faces(plain.refine(sinking), with_jacobians=False)
    assert -(normals[0] @ normals[1]) > -(plain_normals[0] @ plain_normals[1])  # closer to facing than without


def test_pad_face_points_lie_on_the_pad_hulls():
    refiner = PadContactRefiner()
    optimizer = refiner.optimizer
    hulls = json.loads(
        (
            Path(__file__).resolve().parents[1] / "src/dex_teleop/retargeting/urdf/sharpa/right_pad_hulls.json"
        ).read_text()
    )
    for k, index in enumerate(optimizer.face_center_indices):
        vertices = np.asarray(hulls["thumb" if k == 0 else "finger"])
        assert np.min(np.linalg.norm(vertices - optimizer.computed_link_offsets[index], axis=1)) < 1e-9


def test_joint_retargeter_runs_the_contact_step_when_enabled(monkeypatch):
    from test_retargeting import _glove_provenance, _joint_observation

    table = create_hand_retargeter("joint", "sharpa", "right")
    assert table.contact is not None  # the packaged table enables it
    calls = []
    monkeypatch.setattr(table.contact, "refine", lambda q, timestamp=None: calls.append(q) or q + 0.001)
    command = table.retarget_observation(_joint_observation(_glove_provenance(IndexMCPStretch=20.0)))
    assert len(calls) == 1
    np.testing.assert_allclose(command.joint_positions, calls[0] + 0.001)
    assert _table_without_contact().contact is None


def test_no_path_bends_the_thumb_backwards():
    from dex_teleop.retargeting.retargeter import LandmarkRetargeter

    glove = LandmarkRetargeter.from_hand_model("sharpa").optimizer
    k = list(glove.robot.dof_joint_names).index("right_thumb_MCP_FE")
    assert glove.opt_lower_bounds[k] == 0.0  # glove teleoperation (configs/sharpa.yaml clamp_joint_lower)
    table = create_hand_retargeter("joint", "sharpa", "right")
    assert table.lower[table.joint_names.index("right_thumb_MCP_FE")] == 0.0
    refiner = PadContactRefiner()
    assert refiner.lower[refiner.joint_names.index("right_thumb_MCP_FE")] == 0.0
    angles = np.zeros(len(ANGLE_NAMES))
    angles[ANGLE_NAMES.index("THUMB_MCP_FE")] = -0.6  # a glove reading far below zero still maps to a straight thumb
    assert table.map_angles(angles)[table.joint_names.index("right_thumb_MCP_FE")] >= 0.0
