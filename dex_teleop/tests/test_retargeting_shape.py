import copy

import numpy as np
import pytest

from dex_teleop.retargeting.optimizer import BaseOptimizer
from dex_teleop.retargeting.retargeter import LandmarkRetargeter


def _optimizer(w_shape, w_pinch=0.0, w_pad=0.0, pad_overlap_allowance=0.0):
    config = copy.deepcopy(LandmarkRetargeter.from_hand_model("sharpa").config)
    config["retarget"].pop("clamp_joint_lower", None)  # the gradient checks sample poses over the full URDF range
    config["retarget"].update(
        w_shape=w_shape, w_pinch=w_pinch, w_pad=w_pad, pad_overlap_allowance=pad_overlap_allowance
    )
    return BaseOptimizer.from_config(config)


def _robot_landmarks(optimizer, qpos):
    """MediaPipe-21 points (m) taken from the robot itself: wrist = origin, then link1, link3, link4, tip."""

    points = optimizer.robot.compute_points_batch(
        qpos, optimizer.computed_link_indices, optimizer.computed_link_offsets
    )
    landmarks = np.zeros((21, 3))
    landmarks[0] = points[optimizer.origin_indices[0]]
    for finger in range(optimizer.num_fingers):
        chain = (optimizer.link1_indices, optimizer.link3_indices, optimizer.link4_indices, optimizer.task_indices)
        for joint, indices in enumerate(chain):
            landmarks[1 + 4 * finger + joint] = points[indices[finger]]
    return landmarks


def _terms(optimizer, landmarks):
    return (
        optimizer._compute_tip_vectors(landmarks, optimizer.scaling),
        optimizer._compute_tip_dirs(landmarks),
        optimizer._compute_full_hand_vectors(landmarks, optimizer.segment_scaling),
        optimizer._compute_pinch_alpha(landmarks),
        None,
    )


def _random_qpos(optimizer, seed):
    return np.random.default_rng(seed).uniform(optimizer.opt_lower_bounds, optimizer.opt_upper_bounds)


def test_shape_and_pinch_terms_are_off_by_default():
    config = copy.deepcopy(LandmarkRetargeter.from_hand_model("sharpa").config)
    for key in ("w_shape", "w_pinch", "w_pad", "pad_overlap_allowance", "w_face", "face_finger_scale", "face_thresholds"):
        config["retarget"].pop(key, None)
    optimizer = BaseOptimizer.from_config(config)
    assert optimizer.w_shape == 0.0 and optimizer.w_pinch == 0.0 and optimizer.w_pad == 0.0
    assert optimizer._compute_segment_dirs(np.zeros((21, 3))) is None
    assert optimizer.pad_frame_ids == []


def test_shape_term_vanishes_when_the_hand_has_the_robot_shape():
    on, off = _optimizer(10.0), _optimizer(0.0)
    qpos = _random_qpos(on, 0)
    landmarks = _robot_landmarks(on, qpos)
    segments = on._compute_segment_dirs(landmarks)
    loss_on, grad_on = on._loss_and_grad_analytical(qpos, *_terms(on, landmarks), segments)
    loss_off, grad_off = off._loss_and_grad_analytical(qpos, *_terms(off, landmarks))
    assert loss_on == pytest.approx(loss_off, abs=1e-9)
    np.testing.assert_allclose(grad_on, grad_off, atol=1e-6)


def test_pad_overlap_gradient_matches_finite_differences_when_pads_overlap():
    optimizer = _optimizer(0.0, w_pad=100.0)
    qpos = _random_qpos(optimizer, 38)  # a pose whose thumb pad penetrates a finger pad

    def pad_term(q):
        optimizer.robot.compute_points_batch(q, optimizer.computed_link_indices, optimizer.computed_link_offsets)
        return optimizer._pad_overlap_loss_and_grad(q)

    loss, grad = pad_term(qpos)
    assert loss > 0.0
    numeric = np.array([(pad_term(qpos + e)[0] - pad_term(qpos - e)[0]) / 2e-6 for e in np.eye(len(qpos)) * 1e-6])
    np.testing.assert_allclose(grad, numeric, rtol=1e-4, atol=1e-4)


def test_shape_pinch_and_pad_gradient_matches_finite_differences():
    # a negative allowance makes every thumb/finger sphere pair overlap, so the pad term is active everywhere
    optimizer = _optimizer(10.0, w_pinch=10.0, w_pad=100.0, pad_overlap_allowance=-5.0)
    landmarks = _robot_landmarks(optimizer, _random_qpos(optimizer, 1))
    terms, segments = list(_terms(optimizer, landmarks)), optimizer._compute_segment_dirs(landmarks)
    terms[3] = np.full(5, 0.6)  # alphas: every finger partly pinching, so the pinch term is active
    qpos = _random_qpos(optimizer, 2)
    _, grad = optimizer._loss_and_grad_analytical(qpos, *terms, segments)
    numeric = np.zeros_like(qpos)
    for k in range(len(qpos)):
        step = np.zeros_like(qpos)
        step[k] = 1e-6
        numeric[k] = (
            optimizer._loss_and_grad_analytical(qpos + step, *terms, segments)[0]
            - optimizer._loss_and_grad_analytical(qpos - step, *terms, segments)[0]
        ) / 2e-6
    np.testing.assert_allclose(grad, numeric, atol=1e-5)
