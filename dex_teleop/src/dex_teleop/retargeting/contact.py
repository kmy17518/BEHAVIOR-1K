"""Pad contact for the joint retargeter: the pads stop at contact, and optionally near pinches close slowly.

A table of the 20 joint angles places the thumb within a degree or two of glove teleoperation, but contact needs
millimetres: the errors of the thumb's and the finger's joints add up at the pads, so a pinch from the table can sink
into the finger pad (v6 calibration re-taught, held out: up to 6.0 / 0.3 / 9.8 / 0.0 mm, index / middle / ring /
pinky). Glove teleoperation avoids it by checking the robot's pad hulls every frame; this step does the same after the
table, on the robot alone (no hand model), so it serves the EMG decoder too.

Every frame it stops the pads at contact: when the thumb pad overlaps a finger pad (their hulls, beyond
``allowance_mm``, default 0) the thumb and that finger's bending joints move at once by the least change (``stay``, per
rad^2) that brings them back to touching (``w_pad`` per cm^2 of depth); otherwise the pose is the table's. On the v6
calibration (thumb sweep, key pinch, pinches, fist; v7 table): no sinking (0.00 mm), the frame-to-frame back-and-forth
at contact p95 4.8 deg (the table's own 4.2), and a pinch closes exactly as far as the table closes it (124 of glove
teleoperation's 244 touch frames).

``attract`` (the launchers' ``--contact-pull``, off by default) also draws pads within ``engage_mm`` together
(``w_contact`` per cm^2 between the middles of the pad faces, fading to nothing at ``release_mm``; ``w_face`` would also
turn them to face each other), slowly: the pull is low-passed, ``pull_smoothing`` of what remains per 1/60 s (0.065, a
~0.25 s time constant, starting from no pull), into the pinch and back out of it, and each frame's solve starts from
the previous one's. The overlap is still removed at once afterwards, so the pads never press into each other. On the
same data: 232 of 244 touches closed, no sinking, back-and-forth at contact p95 4.4 deg. Applied at once
(``pull_smoothing: 1``) it closed all 244 but jittered (p95 15.7 deg; before the warm start 46 deg: it trembled).
Earlier tuning (v3 calibration, with pad facing, before the thumb's backward bend was forbidden): engage 10 / release
20 mm; w_face 30 with middle and ring x3 gave 100 / 100 / 29 / 100% pad-to-pad; tilting the finger toward the thumb
(move_finger_spread) brought neighbouring fingers to 10-11 mm; engage 15 / release 25 mm made 1.4% stray touches.
"""

from __future__ import annotations

from copy import deepcopy
from pathlib import Path

import numpy as np
import yaml

_CONFIG = Path(__file__).resolve().parent / "configs" / "sharpa.yaml"
FINGERS = ("thumb", "index", "middle", "ring", "pinky")


class PadContactRefiner:
    def __init__(self, settings: dict | None = None, hand_side: str = "right") -> None:
        from dex_teleop.retargeting.optimizer import BaseOptimizer

        settings = dict(settings or {})
        # attract: also pull pads that are near (within engage_mm) together. Off: only pads that overlap are moved
        # apart, to touching; the pinch is otherwise the table's, with no snapping shut before the contact
        self.attract = bool(settings.get("attract", False))
        self.engage_m = float(settings.get("engage_mm", 10.0)) / 1000.0
        self.release_m = float(settings.get("release_mm", 20.0)) / 1000.0
        if not 0.0 <= self.engage_m < self.release_m:
            raise ValueError("contact: need 0 <= engage_mm < release_mm")
        self.stay = float(settings.get("stay", 10.0))
        self.w_contact = float(settings.get("w_contact", 10.0))
        # pad facing: off by default since glove teleoperation's is (it needs the thumb bent backwards on Sharpa)
        self.w_face = float(settings.get("w_face", 0.0))
        scale = dict(settings.get("face_finger_scale") or {})
        self.face_scale = np.array([float(scale.get(finger, 1.0)) for finger in FINGERS[1:]])
        self.max_iterations = int(settings.get("max_iterations", 40))
        # stop at contact: overlap beyond allowance_mm (default 0) is removed at once, every frame, in every mode
        self.allowance_m = float(settings.get("allowance_mm", 0.0)) / 1000.0
        # the pull (attract) goes slowly: its correction is low-passed, pull_smoothing of the remaining correction
        # per 1/60 s (0.065 ~ 0.25 s time constant; 1 = at once), both into the pinch and back out of it
        pull_smoothing = float(settings.get("pull_smoothing", 0.065))
        if not 0.0 < pull_smoothing <= 1.0:
            raise ValueError("contact: pull_smoothing must be in (0, 1]")
        from dex_teleop.retargeting.optimizer import LPFilter

        self._pull_filter = LPFilter(pull_smoothing, reference_period=1.0 / 60.0) if pull_smoothing < 1.0 else None
        self._last_pull: np.ndarray | None = None  # the previous frame's pull, where the next solve starts
        config = deepcopy(yaml.safe_load(_CONFIG.read_text()))
        retarget = config.setdefault("retarget", {})
        retarget["w_pad"] = float(settings.get("w_pad", retarget.get("w_pad") or 300.0))
        retarget["pad_overlap_allowance"] = self.allowance_m * 100.0  # cm, as the pad term takes it
        retarget["w_face"] = max(float(retarget.get("w_face") or 0.0), 1.0)  # builds the pad face points
        config.setdefault("optimizer", {})["hand_side"] = hand_side
        config.setdefault("robot", {})["type"] = "sharpa"
        robot_defaults = BaseOptimizer.ROBOT_CONFIGS["sharpa"]
        config["robot"]["urdf_path"] = str(
            Path(__file__).resolve().parent / robot_defaults["urdf_subdir"] / robot_defaults["urdf_file"][hand_side]
        )
        self.optimizer = BaseOptimizer.from_config(config)
        if self.optimizer.w_pad <= 0.0 or not self.optimizer.face_center_indices:
            raise ValueError("contact needs the Sharpa pad hulls (right hand only)")
        self.robot = self.optimizer.robot
        self.joint_names = tuple(self.robot.dof_joint_names)
        # glove teleoperation's joint range (configs/sharpa.yaml clamp_joint_lower: no backward bend of the thumb)
        self.lower, self.upper = self.optimizer.opt_lower_bounds.copy(), self.optimizer.opt_upper_bounds.copy()
        indices, offsets = self.optimizer.computed_link_indices, self.optimizer.computed_link_offsets
        self._point_ids = [
            indices[i] for i in (*self.optimizer.face_center_indices, *self.optimizer.face_inner_indices)
        ]
        self._point_offsets = offsets[[*self.optimizer.face_center_indices, *self.optimizer.face_inner_indices]]
        # which joints the step may move: the thumb's, and the pinching finger's (its sideways MCP_AA only with
        # move_finger_spread, since tilting a finger toward the thumb pushes it into its neighbour)
        move_spread = bool(settings.get("move_finger_spread", False))
        self._joints = {
            finger: [
                k
                for k, name in enumerate(self.joint_names)
                if f"_{finger}_" in name and (finger == "thumb" or move_spread or not name.endswith("_MCP_AA"))
            ]
            for finger in FINGERS
        }

    def _faces(self, q: np.ndarray, with_jacobians: bool):
        points = self.robot.compute_points_batch(q, self._point_ids, self._point_offsets) * 100.0  # cm
        centers, inners = points[:5], points[5:]
        outward = centers - inners
        length = np.linalg.norm(outward, axis=1, keepdims=True)
        normals = outward / (length + 1e-12)
        if not with_jacobians:
            return centers, normals
        J = self.robot.compute_all_jacobians_batch_with_offsets(q, self._point_ids, self._point_offsets) * 100.0
        J_centers = J[:5]
        projector = (np.eye(3)[None] - normals[:, :, None] * normals[:, None, :]) / (length[:, :, None] + 1e-12)
        J_normals = np.einsum("fkl,flq->fkq", projector, J[:5] - J[5:])
        return centers, normals, J_centers, J_normals

    def pad_distances(self, q: np.ndarray) -> np.ndarray:
        """Signed distance (m) between the thumb pad and each finger pad (index, middle, ring, pinky); negative is
        overlap. Sets the robot's frames to ``q``."""

        hppfcl, optimizer = self.optimizer._hppfcl, self.optimizer
        self.robot.compute_points_batch(np.asarray(q, dtype=np.float64), self._point_ids[:1], self._point_offsets[:1])
        placements = [self.robot.data.oMf[frame] for frame in optimizer.pad_frame_ids]
        thumb = hppfcl.Transform3f(placements[0].rotation, placements[0].translation)
        distances = np.zeros(len(placements) - 1)
        for i in range(1, len(placements)):
            result = hppfcl.DistanceResult()
            finger = hppfcl.Transform3f(placements[i].rotation, placements[i].translation)
            hppfcl.distance(
                optimizer.pad_shapes[0], thumb, optimizer.pad_shapes[i], finger, optimizer._pad_request, result
            )
            distances[i - 1] = result.min_distance
        return distances

    def pulls(self, q: np.ndarray) -> np.ndarray:
        """Per finger (index, middle, ring, pinky): how strongly the thumb is pulled onto its pad, 0 to 1, from how
        close the pads are (their hulls: a sinking or side-on thumb counts as close)."""

        distance = self.pad_distances(q)
        return np.clip((self.release_m - distance) / (self.release_m - self.engage_m), 0.0, 1.0)

    def refine(self, q: np.ndarray, timestamp: float | None = None) -> np.ndarray:
        """The pose with the pads stopped at contact (overlap removed at once) and, with ``attract``, near pads
        drawn slowly together first (the pull low-passed over the ``timestamp`` s, each call one frame)."""

        q0 = np.clip(np.asarray(q, dtype=np.float64), self.lower, self.upper)
        posed = q0
        if self.attract:
            start = None if self._last_pull is None else q0 + self._last_pull
            pull = self._solve(q0, pull=True, start=start) - q0
            self._last_pull = pull
            if self._pull_filter is not None:
                if not self._pull_filter.is_init:  # start from no pull, so the first frame does not snap either
                    self._pull_filter.next(np.zeros_like(pull), timestamp)
                pull = self._pull_filter.next(pull, timestamp)
            posed = np.clip(q0 + pull, self.lower, self.upper)
        return self._solve(posed, pull=False)  # stop at contact

    def reset(self) -> None:
        self._last_pull = None
        if self._pull_filter is not None:
            self._pull_filter.reset()

    def _solve(self, q0: np.ndarray, pull: bool, start: np.ndarray | None = None) -> np.ndarray:
        """With ``pull``: near pads drawn together (and kept from overlapping); without: only an overlap beyond the
        allowance removed, by the least change."""

        from scipy.optimize import minimize

        distance = self.pad_distances(q0)
        if pull:
            weights = np.clip((self.release_m - distance) / (self.release_m - self.engage_m), 0.0, 1.0)
            near = distance < self.release_m
        else:
            weights = np.zeros_like(distance)
            near = distance < -self.allowance_m
        if not weights.any() and not near.any():
            return q0  # nothing to touch, nothing overlapping: the pose as it is
        active = list(self._joints["thumb"])
        for finger, close in zip(FINGERS[1:], near):
            if close:
                active += self._joints[finger]
        active = np.array(sorted(set(active)))

        def objective(x):
            q_ = q0.copy()
            q_[active] = x
            centers, normals, J_c, J_n = self._faces(q_, with_jacobians=True)
            gap = centers[1:] - centers[0]  # (4, 3) cm
            facing = normals[1:] + normals[0]
            loss = self.stay * float(np.sum((x - q0[active]) ** 2))
            grad = np.zeros(len(q_))
            grad[active] += 2.0 * self.stay * (x - q0[active])
            face_weights = self.w_face * self.face_scale * weights
            loss += float(
                np.sum(weights * self.w_contact * np.sum(gap**2, axis=1) + face_weights * np.sum(facing**2, axis=1))
            )
            grad += np.einsum("f,fk,fkq->q", 2.0 * self.w_contact * weights, gap, J_c[1:] - J_c[0][None])
            grad += np.einsum("f,fk,fkq->q", 2.0 * face_weights, facing, J_n[1:] + J_n[0][None])
            pad_loss, pad_grad = self.optimizer._pad_overlap_loss_and_grad(q_)  # frames are at q_ (set above)
            return loss + pad_loss, (grad + pad_grad)[active]

        x0 = q0[active] if start is None else np.clip(start[active], self.lower[active], self.upper[active])
        result = minimize(
            objective,
            x0,
            jac=True,
            method="L-BFGS-B",
            bounds=list(zip(self.lower[active], self.upper[active])),
            options={"maxiter": self.max_iterations},
        )
        refined = q0.copy()
        refined[active] = np.clip(result.x, self.lower[active], self.upper[active])
        return refined


__all__ = ["PadContactRefiner"]
