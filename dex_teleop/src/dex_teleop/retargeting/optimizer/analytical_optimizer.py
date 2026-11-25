"""Adaptive optimizer with analytical gradients for hand retargeting.

Adapted from AnyDexRetarget (MIT License, Copyright (c) 2025 Shiquan Qiu).
See ``THIRD_PARTY_NOTICES.md``.
"""

from __future__ import annotations

import json
from pathlib import Path
import time
from typing import Optional
import warnings

import numpy as np

from .base_optimizer import BaseOptimizer
from .utils import M_TO_CM, TimingStats, huber_loss_np, huber_loss_grad_np


class AdaptiveOptimizerAnalytical(BaseOptimizer):
    """Adaptive optimizer with analytical (hand-written) gradients.

    Same loss function as AdaptiveOptimizer but uses hand-written gradients
    instead of autograd for faster performance.
    """

    def __init__(self, config: dict):
        """Initialize AdaptiveOptimizerAnalytical."""
        super().__init__(config)

        # Initialize timing stats
        self._timing = TimingStats()
        self._enable_timing = True

        retarget_config = config.get('retarget', {})

        # TipDirVec parameters
        self.huber_delta_dir = retarget_config.get('huber_delta_dir', 0.5)
        self.w_pos = retarget_config.get('w_pos', 1.0)
        self.w_dir = retarget_config.get('w_dir', 10.0)
        self.scaling = retarget_config.get('scaling', 1.0)
        self.project_tip_dir = retarget_config.get('project_tip_dir', False)

        # Shape: per-segment direction terms (base->PIP, PIP->DIP, DIP->tip) in every mode; 0 = off
        self.w_shape = float(retarget_config.get('w_shape', 0.0))
        # Pinch contact: thumb tip -> finger tip vector matches the human's, weighted by that finger's alpha; 0 = off
        self.w_pinch = float(retarget_config.get('w_pinch', 0.0))
        # Pad overlap: thumb pad spheres vs each finger's may overlap by at most pad_overlap_allowance (cm); 0 = off
        self.w_pad = float(retarget_config.get('w_pad', 0.0))
        self.pad_overlap_allowance = float(retarget_config.get('pad_overlap_allowance', 0.0))
        # Pad facing: while a finger tip-pinches the thumb (human thumb tip within face_thresholds of its tip), the
        # thumb pad and that finger's pad turn to face each other (outward normals opposite) instead of meeting at a
        # side; 0 = off. Needs the pad hulls.
        self.w_face = float(retarget_config.get('w_face', 0.0))
        # per non-thumb finger multipliers of w_face (default 1): a finger whose pinch the other terms hold at its side
        # needs a stronger pull
        face_scale = retarget_config.get('face_finger_scale', {}) or {}
        self.face_finger_scale = np.array(
            [float(face_scale.get(f, 1.0)) for f in ('index', 'middle', 'ring', 'pinky')[: self.num_fingers - 1]]
        )
        face_thresholds = retarget_config.get('face_thresholds', {})
        self.face_d1 = float(face_thresholds.get('d1', 1.5))
        self.face_d2 = float(face_thresholds.get('d2', 2.5))
        self._face_alphas: Optional[np.ndarray] = None

        # FullHandVec parameters
        self.w_full_hand = retarget_config.get('w_full_hand', 1.0)
        segment_scaling_config = retarget_config.get('segment_scaling', {})
        all_finger_names = ['thumb', 'index', 'middle', 'ring', 'pinky']
        # Select finger names based on num_fingers
        if self.num_fingers == 4:
            finger_names = ['thumb', 'index', 'middle', 'ring']
        else:
            finger_names = all_finger_names
        nf = self.num_fingers
        # For optimization: (nf, 3) - PIP, DIP, TIP only
        self.segment_scaling = np.ones((nf, 3), dtype=np.float64)
        # For visualization: (nf, 4) - MCP, PIP, DIP, TIP (full version)
        self.segment_scaling_full = np.ones((nf, 4), dtype=np.float64)
        for i, finger_name in enumerate(finger_names):
            if finger_name in segment_scaling_config:
                scales = np.array(segment_scaling_config[finger_name])
                if len(scales) == 4:
                    # 4-param format: [MCP, PIP, DIP, TIP]
                    self.segment_scaling_full[i] = scales
                    self.segment_scaling[i] = scales[1:4]  # PIP, DIP, TIP for optimization
                elif len(scales) == 3:
                    # 3-param format: [PIP, DIP, TIP] - assume MCP scale = 1.0
                    self.segment_scaling_full[i] = np.array([1.0, scales[0], scales[1], scales[2]])
                    self.segment_scaling[i] = scales

        # Pinch thresholds (for non-thumb fingers)
        pinch_config = retarget_config.get('pinch_thresholds', {})
        if self.num_fingers == 4:
            non_thumb_fingers = ['index', 'middle', 'ring']
        else:
            non_thumb_fingers = ['index', 'middle', 'ring', 'pinky']
        self.d1 = np.array([
            pinch_config.get(f, {}).get('d1', 2.0) for f in non_thumb_fingers
        ], dtype=np.float64)
        self.d2 = np.array([
            pinch_config.get(f, {}).get('d2', 4.0) for f in non_thumb_fingers
        ], dtype=np.float64)

        # Add link1 points for finger plane computation while preserving
        # possibly duplicated frame names with different local offsets.
        self.link1_indices = []
        extra_indices = []
        extra_names = []
        extra_offsets = []
        for name in self.link1_names:
            self.link1_indices.append(len(self.computed_link_indices) + len(extra_indices))
            extra_indices.append(self.robot.get_link_index(name))
            extra_names.append(name)
            extra_offsets.append(np.zeros(3, dtype=np.float64))

        self.computed_link_indices.extend(extra_indices)
        self.computed_link_names.extend(extra_names)
        self.computed_link_offsets = np.concatenate(
            [self.computed_link_offsets, np.asarray(extra_offsets, dtype=np.float64)],
            axis=0,
        )

        # Pad collision hulls (thumb first) for the pad overlap term: frame ids, hppfcl convex shapes in each link
        # frame, and a bounding sphere (local center, radius in m) to skip pairs that are far apart
        self.pad_frame_ids: list[int] = []
        self.pad_shapes = []
        self.pad_vertices: list[np.ndarray] = []
        self.pad_bounds: list[tuple[np.ndarray, float]] = []
        if self.w_pad > 0.0 and self.hand_side != 'right':
            warnings.warn("w_pad is ignored: pad collision hulls are defined for the right hand only", stacklevel=2)
            self.w_pad = 0.0
        if self.w_face > 0.0 and self.hand_side != 'right':
            warnings.warn("w_face is ignored: pad collision hulls are defined for the right hand only", stacklevel=2)
            self.w_face = 0.0
        if self.w_pad > 0.0 or self.w_face > 0.0:
            self._load_pad_hulls(config)
        self.face_center_indices: list[int] = []
        self.face_inner_indices: list[int] = []
        if self.w_face > 0.0:
            self._add_pad_face_points(config)

    def _compute_pinch_alpha(self, mediapipe_keypoints: np.ndarray) -> np.ndarray:
        """Compute alpha weights for each finger."""
        thumb_tip = mediapipe_keypoints[self.MP_TIP_INDICES[0]]
        # Use only the non-thumb finger indices that this hand has
        non_thumb_mp_indices = self.mp_finger_indices[1:]  # skip thumb
        finger_tips = np.array([mediapipe_keypoints[self.MP_TIP_INDICES[i]] for i in non_thumb_mp_indices])
        distances = np.linalg.norm(finger_tips - thumb_tip, axis=1) * M_TO_CM
        alphas_nt = np.clip((self.d2 - distances) / (self.d2 - self.d1 + 1e-8), 0.0, 1.0)
        alpha_thumb = np.max(alphas_nt)
        return np.concatenate([[alpha_thumb], alphas_nt])

    def _load_pad_hulls(self, config: dict) -> None:
        import hppfcl

        robot_type = config['robot']['type']
        spec = self.ROBOT_CONFIGS[robot_type].get('pad_hulls')
        if spec is None or len(spec['links']) != self.num_fingers:
            raise ValueError(f"w_pad needs pad_hulls for every finger; {robot_type!r} has none")
        path = Path(__file__).resolve().parents[1] / self.ROBOT_CONFIGS[robot_type]['urdf_subdir'] / spec['file']
        hulls = json.loads(path.read_text())
        for link, shape in zip(spec['links'], spec['shapes']):
            vertices = np.asarray(hulls[shape], dtype=np.float64)
            points = hppfcl.StdVec_Vec3f()
            for vertex in vertices:
                points.append(vertex)
            center = vertices.mean(axis=0)
            self.pad_vertices.append(vertices)
            self.pad_frame_ids.append(self.robot.get_link_index(link))
            self.pad_shapes.append(hppfcl.Convex.convexHull(points, False, None))
            self.pad_bounds.append((center, float(np.linalg.norm(vertices - center, axis=1).max())))
        self._hppfcl = hppfcl
        self._pad_request = hppfcl.DistanceRequest()
        self._pad_request.enable_signed_distance = True

    def _add_pad_face_points(self, config: dict, depth_m: float = 0.005) -> None:
        """Two points per pad, in its link frame: the middle of the pad face and ``depth_m`` inside it along the
        pad's outward normal. They join the computed points, so the facing term reuses their positions and
        Jacobians. The normal is where the pad moves when its last joint flexes from the zero pose."""

        import pinocchio as pin

        spec = self.ROBOT_CONFIGS[config['robot']['type']]['pad_hulls']
        joints = spec.get('flex_joints')
        if joints is None or len(joints) != self.num_fingers:
            raise ValueError("w_face needs flex_joints (each pad's last joint) in the robot's pad_hulls")
        model, data = self.robot.model, self.robot.data
        q0 = pin.neutral(model)
        for frame, (center, _), joint_name in zip(self.pad_frame_ids, self.pad_bounds, joints):
            pin.forwardKinematics(model, data, q0)
            pin.updateFramePlacements(model, data)
            placement = data.oMf[frame]
            rotation, before = placement.rotation.copy(), placement.rotation @ center + placement.translation
            q1 = q0.copy()
            q1[model.joints[model.getJointId(joint_name)].idx_q] = 0.05
            pin.forwardKinematics(model, data, q1)
            pin.updateFramePlacements(model, data)
            moved = data.oMf[frame].rotation @ center + data.oMf[frame].translation - before
            normal = rotation.T @ (moved / np.linalg.norm(moved))
            # the middle of the pad face, on its surface: the hull vertex nearest the ray out of the centre along the
            # normal (the hull's extent along the normal would float in front of a curved pad)
            vertices = self.pad_vertices[len(self.face_center_indices)]
            along = (vertices - center) @ normal
            off_ray = np.linalg.norm((vertices - center) - along[:, None] * normal[None], axis=1)
            face = vertices[int(np.argmin(np.where(along > 0.0, off_ray, np.inf)))]
            for offset, store in ((face, self.face_center_indices), (face - depth_m * normal, self.face_inner_indices)):
                store.append(len(self.computed_link_indices))
                self.computed_link_indices.append(frame)
                self.computed_link_names.append(model.frames[frame].name)
                self.computed_link_offsets = np.concatenate([self.computed_link_offsets, offset[None]], axis=0)
        pin.forwardKinematics(model, data, q0)
        pin.updateFramePlacements(model, data)

    def _face_alphas_from(self, mediapipe_keypoints: np.ndarray) -> np.ndarray:
        """Per non-thumb finger: 1 while the human thumb tip is within face d1 of its tip, 0 beyond d2."""

        thumb_tip = mediapipe_keypoints[self.MP_TIP_INDICES[0]]
        tips = np.array([mediapipe_keypoints[self.MP_TIP_INDICES[i]] for i in self.mp_finger_indices[1:]])
        distances = np.linalg.norm(tips - thumb_tip, axis=1) * M_TO_CM
        return np.clip((self.face_d2 - distances) / (self.face_d2 - self.face_d1 + 1e-8), 0.0, 1.0)

    def _pad_overlap_loss_and_grad(self, qpos: np.ndarray) -> tuple[float, np.ndarray]:
        """w_pad * (overlap - allowance)^2 summed over thumb/finger pad pairs, overlap = penetration depth (cm).

        Needs the robot's frame placements at qpos (computed by the caller's forward kinematics). The gradient
        follows the signed distance's witness points, each moving with its own pad.
        """
        hppfcl = self._hppfcl
        placements = [self.robot.data.oMf[frame] for frame in self.pad_frame_ids]
        loss, grad = 0.0, np.zeros(self.num_joints, dtype=np.float64)
        centers = [p.rotation @ c + p.translation for p, (c, _) in zip(placements, self.pad_bounds)]
        allowance_m = self.pad_overlap_allowance / M_TO_CM
        thumb = hppfcl.Transform3f(placements[0].rotation, placements[0].translation)
        for i in range(1, self.num_fingers):
            if np.linalg.norm(centers[i] - centers[0]) > self.pad_bounds[0][1] + self.pad_bounds[i][1] - allowance_m:
                continue
            result = hppfcl.DistanceResult()
            finger = hppfcl.Transform3f(placements[i].rotation, placements[i].translation)
            hppfcl.distance(self.pad_shapes[0], thumb, self.pad_shapes[i], finger, self._pad_request, result)
            overlap = -result.min_distance * M_TO_CM - self.pad_overlap_allowance
            if overlap <= 0.0:
                continue
            loss += self.w_pad * overlap ** 2
            p_thumb, p_finger = np.asarray(result.getNearestPoint1()), np.asarray(result.getNearestPoint2())
            local = [placements[0].rotation.T @ (p_thumb - placements[0].translation),
                     placements[i].rotation.T @ (p_finger - placements[i].translation)]
            J = self.robot.compute_all_jacobians_batch_with_offsets(
                qpos, [self.pad_frame_ids[0], self.pad_frame_ids[i]], np.asarray(local)
            )
            # signed distance d: dd/dq = n . (J_finger - J_thumb), n from the thumb pad to the finger pad. hppfcl's
            # normal has that direction for penetrating pads (checked against finite differences) but not for
            # separated ones (a negative allowance), where the witness points give it.
            if result.min_distance > 0.0:
                normal = (p_finger - p_thumb) / (np.linalg.norm(p_finger - p_thumb) + 1e-12)
            else:
                normal = np.asarray(result.normal)
            d_distance = normal @ (J[1] - J[0])
            grad += 2.0 * self.w_pad * overlap * (-M_TO_CM) * d_distance
        return loss, grad

    MP_BASE_INDICES = [1, 5, 9, 13, 17]  # thumb CMC, finger MCPs: the first point of each chain

    def _compute_segment_dirs(self, mediapipe_keypoints: np.ndarray) -> Optional[np.ndarray]:
        """(nf, 3, 3) unit directions of each finger's base->PIP, PIP->DIP and DIP->tip segments; None when off.

        The robot counterparts are link1->link3, link3->link4 and link4->tip. Directions do not depend on the
        hand's size, so these terms make the robot bend at the joints the human bends at, while the tip terms
        place the tips.
        """
        if self.w_shape <= 0.0:
            return None
        fingers = self.mp_finger_indices
        chain = np.stack([
            mediapipe_keypoints[[self.MP_BASE_INDICES[i] for i in fingers]],
            mediapipe_keypoints[[self.MP_PIP_INDICES[i] for i in fingers]],
            mediapipe_keypoints[[self.MP_DIP_INDICES[i] for i in fingers]],
            mediapipe_keypoints[[self.MP_TIP_INDICES[i] for i in fingers]],
        ], axis=1)
        segments = np.diff(chain, axis=1)
        return segments / (np.linalg.norm(segments, axis=2, keepdims=True) + 1e-8)

    def solve(
        self,
        mediapipe_keypoints: np.ndarray,
        last_qpos: Optional[np.ndarray] = None,
    ) -> np.ndarray:
        """Solve for joint angles."""
        if self._enable_timing:
            t_total_start = time.perf_counter()
            t_preprocess_start = time.perf_counter()
            self._timing.start_frame()

        mediapipe_keypoints = np.asarray(mediapipe_keypoints, dtype=np.float64)
        if mediapipe_keypoints.shape != (21, 3):
            raise ValueError(f"Expected shape (21, 3), got {mediapipe_keypoints.shape}")

        reg_qpos = self._get_reg_qpos(last_qpos)
        init_qpos = self._get_init_qpos(last_qpos)

        alphas = self._compute_pinch_alpha(mediapipe_keypoints)
        self._face_alphas = self._face_alphas_from(mediapipe_keypoints) if self.w_face > 0.0 else None
        target_tip_vectors = self._compute_tip_vectors(mediapipe_keypoints, self.scaling)
        target_tip_dirs = self._compute_tip_dirs(mediapipe_keypoints)
        target_full_hand_vectors = self._compute_full_hand_vectors(
            mediapipe_keypoints, self.segment_scaling
        )
        target_segment_dirs = self._compute_segment_dirs(mediapipe_keypoints)

        if self._enable_timing:
            self._timing.preprocess_ms += (time.perf_counter() - t_preprocess_start) * 1000
            t_nlopt_start = time.perf_counter()

        objective_fn = self._get_objective_analytical(
            target_tip_vectors, target_tip_dirs, target_full_hand_vectors, alphas, reg_qpos, target_segment_dirs
        )
        result = self._run_optimization(objective_fn, init_qpos)

        if self._enable_timing:
            self._timing.nlopt_ms += (time.perf_counter() - t_nlopt_start) * 1000
            self._timing.total_ms += (time.perf_counter() - t_total_start) * 1000
            self._timing.call_count += 1
            self._timing.end_frame(self.opt.get_numevals())

        return result

    def compute_cost(
        self,
        qpos: np.ndarray,
        mediapipe_keypoints: np.ndarray,
    ) -> float:
        """Compute cost for given joint angles."""
        alphas = self._compute_pinch_alpha(mediapipe_keypoints)
        self._face_alphas = self._face_alphas_from(mediapipe_keypoints) if self.w_face > 0.0 else None
        target_tip_vectors = self._compute_tip_vectors(mediapipe_keypoints, self.scaling)
        target_tip_dirs = self._compute_tip_dirs(mediapipe_keypoints)
        target_full_hand_vectors = self._compute_full_hand_vectors(
            mediapipe_keypoints, self.segment_scaling
        )
        loss, _ = self._loss_and_grad_analytical(
            qpos, target_tip_vectors, target_tip_dirs, target_full_hand_vectors, alphas, None,
            self._compute_segment_dirs(np.asarray(mediapipe_keypoints, dtype=np.float64)),
        )
        return float(loss)

    def _loss_and_grad_analytical(
        self,
        qpos: np.ndarray,
        target_tip_vectors: np.ndarray,
        target_tip_dirs: np.ndarray,
        target_full_hand_vectors: np.ndarray,
        alphas: np.ndarray,
        last_qpos: Optional[np.ndarray],
        target_segment_dirs: Optional[np.ndarray] = None,
    ) -> tuple[float, np.ndarray]:
        """Compute loss and gradient analytically."""
        qpos = np.asarray(qpos, dtype=np.float64)

        # Forward kinematics
        if self._enable_timing:
            t_fk_start = time.perf_counter()

        positions = self.robot.compute_points_batch(
            qpos,
            self.computed_link_indices,
            self.computed_link_offsets,
        ) * M_TO_CM

        if self._enable_timing:
            self._timing.fk_ms += (time.perf_counter() - t_fk_start) * 1000
            t_jac_start = time.perf_counter()

        # Get Jacobians (num_links, 3, nq) - already in world frame
        Js = self.robot.compute_all_jacobians_batch_with_offsets(
            qpos,
            self.computed_link_indices,
            self.computed_link_offsets,
        ) * M_TO_CM

        if self._enable_timing:
            self._timing.jacobian_ms += (time.perf_counter() - t_jac_start) * 1000
            t_grad_start = time.perf_counter()

        nf = self.num_fingers

        # Extract positions
        origin_pos = positions[self.origin_indices]  # (nf, 3)
        task_pos = positions[self.task_indices]  # (nf, 3)
        link3_pos = positions[self.link3_indices]  # (nf, 3)
        link4_pos = positions[self.link4_indices]  # (nf, 3)
        wrist_pos = positions[self.origin_indices[0]]  # (3,)

        # Get Jacobians for each link type
        J_origin = Js[self.origin_indices]  # (nf, 3, nq)
        J_task = Js[self.task_indices]  # (nf, 3, nq)
        J_link3 = Js[self.link3_indices]  # (nf, 3, nq)
        J_link4 = Js[self.link4_indices]  # (nf, 3, nq)
        J_wrist = Js[self.origin_indices[0]]  # (3, nq)

        total_loss = 0.0
        total_grad = np.zeros(self.num_joints, dtype=np.float64)

        # === Tip Position Loss ===
        robot_tip_vec = task_pos - origin_pos  # (nf, 3)
        diff_pos = robot_tip_vec - target_tip_vectors  # (nf, 3)
        dist_pos = np.linalg.norm(diff_pos, axis=1)  # (nf,)
        loss_tip_pos = huber_loss_np(dist_pos, self.huber_delta)  # (nf,)

        huber_grad_pos = huber_loss_grad_np(dist_pos, self.huber_delta)  # (nf,)
        diff_normed_pos = diff_pos / (dist_pos[:, None] + 1e-8)  # (nf, 3)
        for i in range(nf):
            grad_coeff = alphas[i] * self.w_pos * huber_grad_pos[i]
            J_diff = J_task[i] - J_origin[i]  # (3, nq)
            total_grad += grad_coeff * (diff_normed_pos[i] @ J_diff)

        # === Tip Direction Loss ===
        robot_tip_dir_vec = task_pos - link4_pos  # (nf, 3)
        robot_tip_dir_norm = np.linalg.norm(robot_tip_dir_vec, axis=1, keepdims=True)  # (nf, 1)
        robot_tip_dirs = robot_tip_dir_vec / (robot_tip_dir_norm + 1e-8)  # (nf, 3)

        diff_dir = robot_tip_dirs - target_tip_dirs  # (nf, 3)
        dist_dir = np.linalg.norm(diff_dir, axis=1)  # (nf,)
        loss_tip_dir = huber_loss_np(dist_dir, self.huber_delta_dir)  # (nf,)

        huber_grad_dir = huber_loss_grad_np(dist_dir, self.huber_delta_dir)  # (nf,)
        diff_normed_dir = diff_dir / (dist_dir[:, None] + 1e-8)  # (nf, 3)
        for i in range(nf):
            grad_coeff = alphas[i] * self.w_dir * huber_grad_dir[i]
            u = robot_tip_dirs[i]  # (3,)
            n = robot_tip_dir_norm[i, 0]  # scalar
            J_norm = (np.eye(3) - np.outer(u, u)) / (n + 1e-8)  # (3, 3)
            J_diff = J_task[i] - J_link4[i]  # (3, nq)
            total_grad += grad_coeff * (diff_normed_dir[i] @ J_norm @ J_diff)

        # === Full Hand Vec Loss ===
        robot_pip_vec = link3_pos - wrist_pos  # (nf, 3)
        robot_dip_vec = link4_pos - wrist_pos  # (nf, 3)
        robot_tip_vec_full = task_pos - wrist_pos  # (nf, 3)

        target_pip = target_full_hand_vectors[:nf]
        target_dip = target_full_hand_vectors[nf:2*nf]
        target_tip = target_full_hand_vectors[2*nf:3*nf]

        diff_pip = robot_pip_vec - target_pip
        diff_dip = robot_dip_vec - target_dip
        diff_tip = robot_tip_vec_full - target_tip

        dist_pip = np.linalg.norm(diff_pip, axis=1)
        dist_dip = np.linalg.norm(diff_dip, axis=1)
        dist_tip = np.linalg.norm(diff_tip, axis=1)

        loss_pip = huber_loss_np(dist_pip, self.huber_delta)
        loss_dip = huber_loss_np(dist_dip, self.huber_delta)
        loss_tip_full = huber_loss_np(dist_tip, self.huber_delta)
        loss_full_hand = (loss_pip + loss_dip + loss_tip_full) / 3.0  # (nf,)

        huber_grad_pip = huber_loss_grad_np(dist_pip, self.huber_delta)
        huber_grad_dip = huber_loss_grad_np(dist_dip, self.huber_delta)
        huber_grad_tip = huber_loss_grad_np(dist_tip, self.huber_delta)

        diff_normed_pip = diff_pip / (dist_pip[:, None] + 1e-8)
        diff_normed_dip = diff_dip / (dist_dip[:, None] + 1e-8)
        diff_normed_tip = diff_tip / (dist_tip[:, None] + 1e-8)

        for i in range(nf):
            grad_coeff = (1.0 - alphas[i]) * self.w_full_hand / 3.0
            total_grad += grad_coeff * huber_grad_pip[i] * (diff_normed_pip[i] @ (J_link3[i] - J_wrist))
            total_grad += grad_coeff * huber_grad_dip[i] * (diff_normed_dip[i] @ (J_link4[i] - J_wrist))
            total_grad += grad_coeff * huber_grad_tip[i] * (diff_normed_tip[i] @ (J_task[i] - J_wrist))

        # === Total Loss ===
        loss_tip_dir_vec = self.w_pos * loss_tip_pos + self.w_dir * loss_tip_dir
        loss_full = self.w_full_hand * loss_full_hand
        loss_per_finger = alphas * loss_tip_dir_vec + (1.0 - alphas) * loss_full
        total_loss = np.sum(loss_per_finger)

        # === Pinch contact Loss: thumb tip -> finger tip, weighted by each finger's alpha ===
        if self.w_pinch > 0.0:
            # target_tip_vectors are wrist -> tip, so their difference is the human thumb tip -> finger tip
            diff_pinch = (task_pos[1:] - task_pos[0]) - (target_tip_vectors[1:] - target_tip_vectors[0])  # (nf-1, 3)
            dist_pinch = np.linalg.norm(diff_pinch, axis=1)
            total_loss += self.w_pinch * np.sum(alphas[1:] * huber_loss_np(dist_pinch, self.huber_delta))
            coeff = self.w_pinch * alphas[1:] * huber_loss_grad_np(dist_pinch, self.huber_delta)
            diff_normed_pinch = diff_pinch / (dist_pinch[:, None] + 1e-8)
            total_grad += np.einsum('f,fk,fkq->q', coeff, diff_normed_pinch, J_task[1:] - J_task[0])

        # === Pad overlap Loss: thumb pad vs each finger pad (collision hulls), every mode ===
        if self.w_pad > 0.0:
            pad_loss, pad_grad = self._pad_overlap_loss_and_grad(qpos)
            total_loss += pad_loss
            total_grad += pad_grad

        # === Pad facing Loss: while a finger tip-pinches, its pad normal and the thumb's point at each other ===
        if self.w_face > 0.0 and self._face_alphas is not None and np.any(self._face_alphas > 0.0):
            centers, inners = positions[self.face_center_indices], positions[self.face_inner_indices]  # (nf, 3) cm
            J_face = Js[self.face_center_indices] - Js[self.face_inner_indices]  # (nf, 3, nq)
            outward = centers - inners
            length = np.linalg.norm(outward, axis=1, keepdims=True)  # (nf, 1)
            normals = outward / (length + 1e-8)
            # d(normal)/dq = (I - n n^T) / |v| dv/dq
            d_normals = np.einsum('fkl,flq->fkq', (np.eye(3)[None] - normals[:, :, None] * normals[:, None, :]) / (length[:, :, None] + 1e-8), J_face)
            opposed = normals[0][None] + normals[1:]  # (nf-1, 3): zero when the pads face each other
            weights = self.w_face * self.face_finger_scale * self._face_alphas
            total_loss += float(np.sum(weights * np.sum(opposed ** 2, axis=1)))
            total_grad += np.einsum('f,fk,fkq->q', 2.0 * weights, opposed, d_normals[0][None] + d_normals[1:])

        # === Shape (segment direction) Loss, every mode ===
        if target_segment_dirs is not None and self.w_shape > 0.0:
            link1_pos = positions[self.link1_indices]  # (nf, 3)
            J_link1 = Js[self.link1_indices]  # (nf, 3, nq)
            chain_pos = np.stack([link1_pos, link3_pos, link4_pos, task_pos], axis=1)  # (nf, 4, 3)
            chain_J = np.stack([J_link1, J_link3, J_link4, J_task], axis=1)  # (nf, 4, 3, nq)
            seg = chain_pos[:, 1:] - chain_pos[:, :-1]  # (nf, 3, 3)
            seg_norm = np.linalg.norm(seg, axis=2, keepdims=True)  # (nf, 3, 1)
            seg_dir = seg / (seg_norm + 1e-8)
            diff_seg = seg_dir - target_segment_dirs  # (nf, 3, 3)
            dist_seg = np.linalg.norm(diff_seg, axis=2)  # (nf, 3)
            total_loss += self.w_shape * np.sum(huber_loss_np(dist_seg, self.huber_delta_dir))
            huber_grad_seg = huber_loss_grad_np(dist_seg, self.huber_delta_dir)  # (nf, 3)
            diff_normed_seg = diff_seg / (dist_seg[..., None] + 1e-8)
            # d(seg_dir)/d(seg) = (I - u u^T) / |seg|, applied to the row vector diff_normed_seg
            projected = (diff_normed_seg - np.sum(diff_normed_seg * seg_dir, axis=2, keepdims=True) * seg_dir) / (
                seg_norm + 1e-8
            )
            total_grad += self.w_shape * np.einsum(
                'fs,fsk,fskq->q', huber_grad_seg, projected, chain_J[:, 1:] - chain_J[:, :-1]
            )

        # === Regularization ===
        if last_qpos is not None:
            total_loss += self.norm_delta * np.sum((qpos - last_qpos) ** 2)
            total_grad += 2.0 * self.norm_delta * (qpos - last_qpos)

        if self._enable_timing:
            self._timing.gradient_ms += (time.perf_counter() - t_grad_start) * 1000

        return total_loss, total_grad

    def get_timing_stats(self) -> TimingStats:
        """Get timing statistics."""
        return self._timing

    def reset_timing_stats(self):
        """Reset timing statistics."""
        self._timing.reset()

    def set_timing_enabled(self, enabled: bool):
        """Enable or disable timing instrumentation."""
        self._enable_timing = enabled

    def _get_objective_analytical(
        self,
        target_tip_vectors: np.ndarray,
        target_tip_dirs: np.ndarray,
        target_full_hand_vectors: np.ndarray,
        alphas: np.ndarray,
        last_qpos: Optional[np.ndarray],
        target_segment_dirs: Optional[np.ndarray] = None,
    ):
        """Create NLopt objective function with analytical gradient.

        The objective operates on independent joints only (num_opt_vars).
        Mimic joints are expanded internally before FK.
        """
        target_tip_vectors = np.asarray(target_tip_vectors, dtype=np.float64)
        target_tip_dirs = np.asarray(target_tip_dirs, dtype=np.float64)
        target_full_hand_vectors = np.asarray(target_full_hand_vectors, dtype=np.float64)
        alphas = np.asarray(alphas, dtype=np.float64)
        if last_qpos is not None:
            last_qpos = np.asarray(last_qpos, dtype=np.float64)

        def objective(x, grad_out):
            opt_vars = np.asarray(x, dtype=np.float64)
            # Expand independent vars to full qpos
            full_qpos = self.expand_to_full_qpos(opt_vars)

            loss, full_grad = self._loss_and_grad_analytical(
                full_qpos, target_tip_vectors, target_tip_dirs, target_full_hand_vectors, alphas, last_qpos,
                target_segment_dirs,
            )
            if grad_out.size > 0:
                # Map gradient back to independent joints
                grad_out[:] = self.map_gradient_to_independent(full_grad)
            # Record iteration loss for plotting
            if self._enable_timing:
                self._timing.record_iter_loss(float(loss))
            return float(loss)

        return objective
