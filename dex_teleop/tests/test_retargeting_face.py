import copy

import numpy as np

from dex_teleop.retargeting.optimizer import BaseOptimizer
from dex_teleop.retargeting.retargeter import LandmarkRetargeter


def _optimizer(**retarget):
    config = copy.deepcopy(LandmarkRetargeter.from_hand_model("sharpa").config)
    config["retarget"].update(retarget)
    return BaseOptimizer.from_config(config)


def _normals(optimizer, qpos):
    points = optimizer.robot.compute_points_batch(
        qpos, optimizer.computed_link_indices, optimizer.computed_link_offsets
    )
    outward = points[optimizer.face_center_indices] - points[optimizer.face_inner_indices]
    return outward / np.linalg.norm(outward, axis=1, keepdims=True), points


def test_pad_facing_is_off_unless_configured():
    optimizer = _optimizer(w_face=0.0)
    assert optimizer.w_face == 0.0 and optimizer.face_center_indices == []


def test_pad_normals_point_out_of_each_pad_face_across_the_finger():
    optimizer = _optimizer(w_face=10.0)
    qpos = np.zeros(optimizer.num_joints)
    normals, points = _normals(optimizer, qpos)
    tips = points[optimizer.task_indices]
    dips = points[optimizer.link4_indices]
    for k in range(optimizer.num_fingers):
        along = (tips[k] - dips[k]) / np.linalg.norm(tips[k] - dips[k])
        assert abs(normals[k] @ along) < 0.35  # across the finger, not along it
    # the four straight fingers' pads face the same way (the palm side)
    assert np.all(normals[1:] @ normals[1] > 0.9)


def test_pad_facing_gradient_matches_finite_differences():
    optimizer = _optimizer(w_face=10.0, w_pinch=10.0, w_shape=10.0)
    rng = np.random.default_rng(4)
    landmark_q = rng.uniform(optimizer.opt_lower_bounds, optimizer.opt_upper_bounds)
    points = optimizer.robot.compute_points_batch(
        landmark_q, optimizer.computed_link_indices, optimizer.computed_link_offsets
    )
    landmarks = np.zeros((21, 3))
    landmarks[0] = points[optimizer.origin_indices[0]]
    for finger in range(optimizer.num_fingers):
        chain = (optimizer.link1_indices, optimizer.link3_indices, optimizer.link4_indices, optimizer.task_indices)
        for joint, indices in enumerate(chain):
            landmarks[1 + 4 * finger + joint] = points[indices[finger]]
    terms = [
        optimizer._compute_tip_vectors(landmarks, optimizer.scaling),
        optimizer._compute_tip_dirs(landmarks),
        optimizer._compute_full_hand_vectors(landmarks, optimizer.segment_scaling),
        np.full(5, 0.6),
        None,
    ]
    segments = optimizer._compute_segment_dirs(landmarks)
    optimizer._face_alphas = np.full(4, 0.7)  # every finger tip-pinching: the facing term is active
    qpos = rng.uniform(optimizer.opt_lower_bounds, optimizer.opt_upper_bounds)

    loss, grad = optimizer._loss_and_grad_analytical(qpos, *terms, segments)
    optimizer._face_alphas = np.zeros(4)
    assert optimizer._loss_and_grad_analytical(qpos, *terms, segments)[0] < loss  # the term adds to the loss
    optimizer._face_alphas = np.full(4, 0.7)
    numeric = np.zeros_like(qpos)
    for k in range(len(qpos)):
        step = np.zeros_like(qpos)
        step[k] = 1e-6
        numeric[k] = (
            optimizer._loss_and_grad_analytical(qpos + step, *terms, segments)[0]
            - optimizer._loss_and_grad_analytical(qpos - step, *terms, segments)[0]
        ) / 2e-6
    np.testing.assert_allclose(grad, numeric, atol=1e-5)
