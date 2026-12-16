"""Strictly separated diagnostics for Hand Tracking Perception and Robot Pose Feasibility.

Keeps perception failures (identity switches, detection loss, landmark confidence, palm/finger
discontinuities, occlusion recovery, overlap stability) completely separate from robot kinematic
and dynamic feasibility failures (IK convergence/residual, joint limits, velocity/acceleration
limits, self-collisions, unreachable targets, and retargeting adaptation error).
"""

from __future__ import annotations

from dataclasses import asdict, dataclass, field
import numpy as np

from imitation.perception import (
    HandObservation,
    PerceptionResult,
    compute_finger_bend_angles_3d,
    compute_palm_basis_3d,
)
from imitation.retargeting import PoseFeasibilityReport, RetargetResult


def _geodesic_angle_rad(r_a: np.ndarray, r_b: np.ndarray) -> float:
    tr = float(np.trace(r_a.T @ r_b))
    return float(np.arccos(float(np.clip(0.5 * (tr - 1.0), -1.0, 1.0))))


@dataclass
class HandTrackingSummary:
    """Summary of hand perception and identity stability metrics."""

    total_frames: int = 0
    left_right_identity_switches: int = 0
    handedness_override_events: int = 0
    ambiguous_identity_frames: int = 0
    ambiguous_identity_rate: float = 0.0
    hand_detection_loss_frames: int = 0
    hand_detection_loss_rate: float = 0.0
    left_detection_rate: float = 0.0
    right_detection_rate: float = 0.0
    mean_landmark_confidence: float = 0.0
    min_landmark_confidence: float = 0.0
    palm_orientation_discontinuities: int = 0
    max_palm_orientation_jump_rad: float = 0.0
    finger_angle_discontinuities: int = 0
    max_finger_angle_jump_rad: float = 0.0
    occlusion_recovery_events: int = 0
    mean_recovery_time_after_occlusion_s: float = 0.0
    max_recovery_time_after_occlusion_s: float = 0.0
    overlap_frames: int = 0
    overlap_mean_landmark_jitter_m: float = 0.0
    overlap_valid_tracking_rate: float = 0.0
    unintended_neutral_resets: int = 0
    left_in_frame_frames: int = 0
    right_in_frame_frames: int = 0
    left_out_of_frame_frames: int = 0
    right_out_of_frame_frames: int = 0
    left_in_frame_detection_rate: float = 0.0
    right_in_frame_detection_rate: float = 0.0
    left_fresh_detection_rate: float = 0.0
    right_fresh_detection_rate: float = 0.0

    def to_dict(self) -> dict[str, float | int]:
        return asdict(self)


@dataclass
class RobotFeasibilitySummary:
    """Summary of robot kinematic/dynamic feasibility and constrained retargeting metrics."""

    total_frames: int = 0
    ik_success_rate: float = 0.0
    mean_ik_residual_error_m: float = 0.0
    max_ik_residual_error_m: float = 0.0
    joint_limit_violation_frames: int = 0
    joint_limit_violation_rate: float = 0.0
    velocity_violation_frames: int = 0
    acceleration_violation_frames: int = 0
    self_collision_events: int = 0
    hand_to_hand_collision_avoidance_events: int = 0
    torso_collision_avoidance_events: int = 0
    finger_collision_avoidance_events: int = 0
    singularity_events: int = 0
    unreachable_target_frames: int = 0
    unreachable_target_frequency: float = 0.0
    achievable_pose_rate: float = 0.0
    mean_retargeting_adaptation_error_rad: float = 0.0
    max_retargeting_adaptation_error_rad: float = 0.0
    mean_bimanual_wrist_pos_error_m: float = 0.0
    mean_bimanual_wrist_ori_error_rad: float = 0.0
    head_actuated: bool = False
    head_imitation_mode: str = "unsupported_no_neck_joints"
    mean_head_yaw_error_rad: float = 0.0
    unintended_neutral_resets: int = 0
    ik_failure_count: int = 0
    ik_failure_cause_counts: dict[str, int] = field(default_factory=dict)
    ik_failure_samples: list[dict[str, object]] = field(default_factory=list)

    def to_dict(self) -> dict[str, object]:
        return asdict(self)


class HandTrackingDiagnostics:
    """Accumulates perception-only hand tracking, identity, discontinuity, and overlap stability metrics."""

    PALM_DISCONTINUITY_RAD = 0.55
    FINGER_DISCONTINUITY_RAD = 0.55

    def __init__(self) -> None:
        self.reset()

    def reset(self) -> None:
        self._total_frames = 0
        self._identity_switches = 0
        self._handedness_overrides = 0
        self._ambiguous_frames = 0
        self._loss_frames = 0
        self._left_present_frames = 0
        self._right_present_frames = 0
        self._left_fresh_frames = 0
        self._right_fresh_frames = 0
        self._left_in_frame_frames = 0
        self._right_in_frame_frames = 0
        self._left_det_in_frame = 0
        self._right_det_in_frame = 0
        self._lm_conf_samples: list[float] = []
        self._min_lm_conf = 1.0
        self._palm_disc_count = 0
        self._max_palm_jump = 0.0
        self._finger_disc_count = 0
        self._max_finger_jump = 0.0
        self._recovery_times_s: list[float] = []
        self._overlap_frames = 0
        self._overlap_jitter_samples: list[float] = []
        self._overlap_valid_frames = 0

        self._prev_palm: dict[str, np.ndarray | None] = {"left": None, "right": None}
        self._prev_fingers: dict[str, np.ndarray | None] = {"left": None, "right": None}
        self._prev_pts_3d: dict[str, np.ndarray | None] = {"left": None, "right": None}
        self._prev_wrist_2d: dict[str, np.ndarray | None] = {"left": None, "right": None}
        self._prev_fresh_wrist_2d: dict[str, tuple[np.ndarray, float] | None] = {"left": None, "right": None}
        self._occ_start_t: dict[str, float | None] = {"left": None, "right": None}

    def _update_single_hand(
        self,
        side: str,
        hand: HandObservation | None,
        timestamp: float,
        overlap_active: bool,
    ) -> None:
        if hand is None:
            if self._occ_start_t[side] is None:
                self._occ_start_t[side] = timestamp
            self._prev_palm[side] = None
            self._prev_fingers[side] = None
            self._prev_pts_3d[side] = None
            return

        if side == "left":
            self._left_present_frames += 1
        else:
            self._right_present_frames += 1

        lm_conf = getattr(hand, "landmark_confidence", None)
        if lm_conf is not None and len(lm_conf) == 21:
            mean_c = float(np.mean(lm_conf))
            min_c = float(np.min(lm_conf))
        else:
            mean_c = float(np.clip(hand.score, 0.0, 1.0))
            min_c = mean_c
        self._lm_conf_samples.append(mean_c)
        self._min_lm_conf = min(self._min_lm_conf, min_c)

        # Occlusion recovery tracking
        is_occ = bool(getattr(hand, "is_occluded", False) or hand.is_held or overlap_active)
        if is_occ:
            if self._occ_start_t[side] is None:
                self._occ_start_t[side] = timestamp
        elif self._occ_start_t[side] is not None and hand.tracking_valid:
            rec_s = max(0.0, float(timestamp) - float(self._occ_start_t[side]))
            self._recovery_times_s.append(rec_s)
            self._occ_start_t[side] = None

        # Palm basis discontinuity
        palm = getattr(hand, "palm_basis", None)
        if palm is None:
            palm, _ = compute_palm_basis_3d(hand.landmarks_3d, side)
        if palm is not None and self._prev_palm[side] is not None:
            p_jump = _geodesic_angle_rad(self._prev_palm[side], palm)
            self._max_palm_jump = max(self._max_palm_jump, p_jump)
            if p_jump > self.PALM_DISCONTINUITY_RAD:
                self._palm_disc_count += 1
        self._prev_palm[side] = palm.copy() if palm is not None else None

        # Finger bend discontinuity
        f_ang = compute_finger_bend_angles_3d(hand.landmarks_3d)
        if self._prev_fingers[side] is not None:
            f_jump = float(np.max(np.abs(f_ang - self._prev_fingers[side])))
            self._max_finger_jump = max(self._max_finger_jump, f_jump)
            if f_jump > self.FINGER_DISCONTINUITY_RAD:
                self._finger_disc_count += 1
        self._prev_fingers[side] = f_ang

        # Overlap 3D tracking stability (landmark jitter)
        if overlap_active and self._prev_pts_3d[side] is not None:
            jitter_m = float(np.mean(np.linalg.norm(hand.landmarks_3d - self._prev_pts_3d[side], axis=-1)))
            self._overlap_jitter_samples.append(jitter_m)
        self._prev_pts_3d[side] = hand.landmarks_3d.copy()
        self._prev_wrist_2d[side] = hand.landmarks_2d[0, :2].copy()

    def update(self, obs: PerceptionResult) -> None:
        self._total_frames += 1

        if bool(getattr(obs, "hand_handedness_override_event", False)):
            self._handedness_overrides += 1
        is_ambig = bool(getattr(obs, "hand_identity_ambiguous", False))
        if is_ambig:
            self._ambiguous_frames += 1

        # Count genuine identity switches separately from ambiguous frames
        if not is_ambig:
            explicit_switch = bool(getattr(obs, "hand_identity_switch_event", False))
            if explicit_switch:
                self._identity_switches += 1
            elif (
                obs.left_hand is not None
                and obs.right_hand is not None
                and getattr(obs.left_hand, "is_fresh", True)
                and getattr(obs.right_hand, "is_fresh", True)
                and not getattr(obs.left_hand, "identity_ambiguous", False)
                and not getattr(obs.right_hand, "identity_ambiguous", False)
                and self._prev_fresh_wrist_2d["left"] is not None
                and self._prev_fresh_wrist_2d["right"] is not None
            ):
                prev_l, t_l = self._prev_fresh_wrist_2d["left"]
                prev_r, t_r = self._prev_fresh_wrist_2d["right"]
                if 0.0 <= (obs.timestamp - t_l) <= 0.35 and 0.0 <= (obs.timestamp - t_r) <= 0.35:
                    cur_l = obs.left_hand.landmarks_2d[0, :2]
                    cur_r = obs.right_hand.landmarks_2d[0, :2]
                    direct_cost = float(np.linalg.norm(cur_l - prev_l) + np.linalg.norm(cur_r - prev_r))
                    swapped_cost = float(np.linalg.norm(cur_l - prev_r) + np.linalg.norm(cur_r - prev_l))
                    if swapped_cost + 0.08 < direct_cost:
                        self._identity_switches += 1

        if (
            obs.left_hand is not None
            and getattr(obs.left_hand, "is_fresh", True)
            and not getattr(obs.left_hand, "identity_ambiguous", False)
        ):
            self._prev_fresh_wrist_2d["left"] = (obs.left_hand.landmarks_2d[0, :2].copy(), float(obs.timestamp))
        if (
            obs.right_hand is not None
            and getattr(obs.right_hand, "is_fresh", True)
            and not getattr(obs.right_hand, "identity_ambiguous", False)
        ):
            self._prev_fresh_wrist_2d["right"] = (obs.right_hand.landmarks_2d[0, :2].copy(), float(obs.timestamp))

        if obs.left_hand is None or obs.right_hand is None:
            self._loss_frames += 1

        overlap_active = bool(getattr(obs, "hands_overlapping", False))
        if overlap_active:
            self._overlap_frames += 1
            if (obs.left_hand is not None and obs.left_hand.tracking_valid) or (
                obs.right_hand is not None and obs.right_hand.tracking_valid
            ):
                self._overlap_valid_frames += 1

        if obs.left_hand is not None and getattr(obs.left_hand, "is_fresh", True):
            self._left_fresh_frames += 1
        if obs.right_hand is not None and getattr(obs.right_hand, "is_fresh", True):
            self._right_fresh_frames += 1

        l_in = bool(getattr(obs, "left_hand_in_frame", False))
        r_in = bool(getattr(obs, "right_hand_in_frame", False))
        if l_in:
            self._left_in_frame_frames += 1
            if obs.left_hand is not None:
                self._left_det_in_frame += 1
        if r_in:
            self._right_in_frame_frames += 1
            if obs.right_hand is not None:
                self._right_det_in_frame += 1

        self._update_single_hand("left", obs.left_hand, obs.timestamp, overlap_active)
        self._update_single_hand("right", obs.right_hand, obs.timestamp, overlap_active)

    def summary(self) -> HandTrackingSummary:
        n = max(self._total_frames, 1)
        ov_n = max(self._overlap_frames, 1)
        return HandTrackingSummary(
            total_frames=self._total_frames,
            left_right_identity_switches=self._identity_switches,
            handedness_override_events=self._handedness_overrides,
            ambiguous_identity_frames=self._ambiguous_frames,
            ambiguous_identity_rate=float(self._ambiguous_frames) / n,
            hand_detection_loss_frames=self._loss_frames,
            hand_detection_loss_rate=float(self._loss_frames) / n,
            left_detection_rate=float(self._left_present_frames) / n,
            right_detection_rate=float(self._right_present_frames) / n,
            mean_landmark_confidence=float(np.mean(self._lm_conf_samples)) if self._lm_conf_samples else 0.0,
            min_landmark_confidence=float(self._min_lm_conf) if self._lm_conf_samples else 0.0,
            palm_orientation_discontinuities=self._palm_disc_count,
            max_palm_orientation_jump_rad=float(self._max_palm_jump),
            finger_angle_discontinuities=self._finger_disc_count,
            max_finger_angle_jump_rad=float(self._max_finger_jump),
            occlusion_recovery_events=len(self._recovery_times_s),
            mean_recovery_time_after_occlusion_s=(
                float(np.mean(self._recovery_times_s)) if self._recovery_times_s else 0.0
            ),
            max_recovery_time_after_occlusion_s=(
                float(np.max(self._recovery_times_s)) if self._recovery_times_s else 0.0
            ),
            overlap_frames=self._overlap_frames,
            overlap_mean_landmark_jitter_m=(
                float(np.mean(self._overlap_jitter_samples)) if self._overlap_jitter_samples else 0.0
            ),
            overlap_valid_tracking_rate=(
                float(self._overlap_valid_frames) / ov_n if self._overlap_frames > 0 else 1.0
            ),
            left_in_frame_frames=self._left_in_frame_frames,
            right_in_frame_frames=self._right_in_frame_frames,
            left_out_of_frame_frames=max(0, self._total_frames - self._left_in_frame_frames),
            right_out_of_frame_frames=max(0, self._total_frames - self._right_in_frame_frames),
            left_in_frame_detection_rate=(
                float(self._left_det_in_frame) / self._left_in_frame_frames if self._left_in_frame_frames > 0 else 0.0
            ),
            right_in_frame_detection_rate=(
                float(self._right_det_in_frame) / self._right_in_frame_frames if self._right_in_frame_frames > 0 else 0.0
            ),
            left_fresh_detection_rate=float(self._left_fresh_frames) / n,
            right_fresh_detection_rate=float(self._right_fresh_frames) / n,
        )


class RobotFeasibilityDiagnostics:
    """Accumulates robot-only kinematic/dynamic feasibility, IK, collision, and adaptation metrics."""

    def __init__(self) -> None:
        self.reset()

    def reset(self) -> None:
        self._total_frames = 0
        self._ik_success_frames = 0
        self._ik_residuals_m: list[float] = []
        self._limit_viol_frames = 0
        self._vel_viol_frames = 0
        self._acc_viol_frames = 0
        self._self_col_events = 0
        self._h2h_avoid_events = 0
        self._torso_avoid_events = 0
        self._finger_avoid_events = 0
        self._singularity_events = 0
        self._unreachable_frames = 0
        self._achievable_frames = 0
        self._adaptation_errors_rad: list[float] = []
        self._bimanual_pos_errors_m: list[float] = []
        self._bimanual_ori_errors_rad: list[float] = []
        self._head_yaw_errors_rad: list[float] = []
        self._head_actuated = False
        self._head_mode = "unsupported_no_neck_joints"
        self._unintended_neutral_resets = 0
        self._ik_failure_count = 0
        self._ik_failure_causes: dict[str, int] = {}
        self._ik_failure_samples: list[dict[str, object]] = []

    def update(self, ret: RetargetResult) -> None:
        self._total_frames += 1
        feas: PoseFeasibilityReport | None = ret.feasibility
        if feas is None:
            self._ik_residuals_m.append(float(ret.ik_position_error_m))
            if ret.ik_position_error_m <= 0.045:
                self._ik_success_frames += 1
                self._achievable_frames += 1
            else:
                self._unreachable_frames += 1
            self._adaptation_errors_rad.append(0.0)
            return

        if feas.left_arm_ik_converged and feas.right_arm_ik_converged:
            self._ik_success_frames += 1
        self._ik_residuals_m.append(float(feas.target_residual_m))
        if feas.joint_limit_violations:
            self._limit_viol_frames += 1
        if feas.velocity_limited_joints:
            self._vel_viol_frames += 1
        if feas.acceleration_limited_joints:
            self._acc_viol_frames += 1
        if feas.self_collision_detected:
            self._self_col_events += 1
        if feas.hand_to_hand_collision_avoided:
            self._h2h_avoid_events += 1
        if feas.torso_collision_avoided:
            self._torso_avoid_events += 1
        if getattr(feas, "finger_collision_avoided", False):
            self._finger_avoid_events += 1
        if feas.left_arm_singularity or feas.right_arm_singularity:
            self._singularity_events += 1
        if not (feas.left_arm_reachable and feas.right_arm_reachable):
            self._unreachable_frames += 1
        if feas.pose_achievable:
            self._achievable_frames += 1
        self._adaptation_errors_rad.append(float(feas.total_adaptation_error_rad))
        self._head_actuated = bool(getattr(feas, "head_actuated", False))
        self._head_mode = str(getattr(feas, "head_imitation_mode", "unsupported_no_neck_joints"))
        if getattr(ret, "head_target_rpy", None) is not None:
            self._head_yaw_errors_rad.append(float(getattr(feas, "head_yaw_error_rad", 0.0)))
        bi = getattr(ret, "bimanual", None)
        if bi is not None and bi.bimanual_active:
            self._bimanual_pos_errors_m.append(float(bi.relative_wrist_pos_error_m))
            self._bimanual_ori_errors_rad.append(float(bi.relative_wrist_ori_error_rad))
        l_st = getattr(ret, "left_hand_state", None)
        r_st = getattr(ret, "right_hand_state", None)
        self._unintended_neutral_resets = (
            (int(l_st.unintended_neutral_resets) if l_st is not None else 0)
            + (int(r_st.unintended_neutral_resets) if r_st is not None else 0)
        )
        for rec in getattr(feas, "ik_failure_records", []) or []:
            self._ik_failure_count += 1
            c_key = str(getattr(rec, "failure_cause", "unknown"))
            self._ik_failure_causes[c_key] = self._ik_failure_causes.get(c_key, 0) + 1
            if len(self._ik_failure_samples) < 25:
                self._ik_failure_samples.append(asdict(rec))

    def summary(self) -> RobotFeasibilitySummary:
        n = max(self._total_frames, 1)
        return RobotFeasibilitySummary(
            total_frames=self._total_frames,
            ik_success_rate=float(self._ik_success_frames) / n,
            mean_ik_residual_error_m=float(np.mean(self._ik_residuals_m)) if self._ik_residuals_m else 0.0,
            max_ik_residual_error_m=float(np.max(self._ik_residuals_m)) if self._ik_residuals_m else 0.0,
            joint_limit_violation_frames=self._limit_viol_frames,
            joint_limit_violation_rate=float(self._limit_viol_frames) / n,
            velocity_violation_frames=self._vel_viol_frames,
            acceleration_violation_frames=self._acc_viol_frames,
            self_collision_events=self._self_col_events,
            hand_to_hand_collision_avoidance_events=self._h2h_avoid_events,
            torso_collision_avoidance_events=self._torso_avoid_events,
            finger_collision_avoidance_events=self._finger_avoid_events,
            singularity_events=self._singularity_events,
            unreachable_target_frames=self._unreachable_frames,
            unreachable_target_frequency=float(self._unreachable_frames) / n,
            achievable_pose_rate=float(self._achievable_frames) / n,
            mean_retargeting_adaptation_error_rad=(
                float(np.mean(self._adaptation_errors_rad)) if self._adaptation_errors_rad else 0.0
            ),
            max_retargeting_adaptation_error_rad=(
                float(np.max(self._adaptation_errors_rad)) if self._adaptation_errors_rad else 0.0
            ),
            mean_bimanual_wrist_pos_error_m=(
                float(np.mean(self._bimanual_pos_errors_m)) if self._bimanual_pos_errors_m else 0.0
            ),
            mean_bimanual_wrist_ori_error_rad=(
                float(np.mean(self._bimanual_ori_errors_rad)) if self._bimanual_ori_errors_rad else 0.0
            ),
            head_actuated=self._head_actuated,
            head_imitation_mode=self._head_mode,
            mean_head_yaw_error_rad=(
                float(np.mean(self._head_yaw_errors_rad)) if self._head_yaw_errors_rad else 0.0
            ),
            unintended_neutral_resets=int(self._unintended_neutral_resets),
            ik_failure_count=int(self._ik_failure_count),
            ik_failure_cause_counts=dict(self._ik_failure_causes),
            ik_failure_samples=list(self._ik_failure_samples),
        )
