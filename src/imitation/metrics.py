"""Quantitative telemetry, evaluation metrics, trajectory plotting, and episode-based dataset recording & replay."""

from __future__ import annotations

from collections import deque
from dataclasses import asdict, dataclass, field
from datetime import datetime, timezone
import json
from pathlib import Path
import time
import uuid
import numpy as np

from imitation.dataset import (
    COORDINATE_CONVENTION_SPEC,
    DATASET_SCHEMA_VERSION,
    DemonstrationQualityAssessor,
    EpisodeValidator,
    validate_safe_episode_id,
)


@dataclass
class FrameMetrics:
    timestamp: float
    fps: float
    capture_ms: float
    perception_ms: float
    retarget_ms: float
    control_ms: float
    sim_render_ms: float
    total_ms: float
    ik_position_error_m: float
    ik_orientation_error_rad: float
    joint_tracking_rmse_rad: float
    peak_joint_error_rad: float
    stationary_jitter_rad: float
    mean_joint_velocity: float
    mean_joint_acceleration: float
    mean_joint_jerk: float
    joint_limit_warnings: list[str]
    controller_saturation_ratio: float
    pose_detected: bool
    left_hand_detected: bool
    right_hand_detected: bool
    mean_landmark_confidence: float
    occlusion_warning: bool
    occlusion_duration_s: float
    recovery_time_s: float
    frame_drops: int
    collision_count: int
    replan_event: bool = False
    rejected_target_event: bool = False
    degradation_mode: str = "nominal"
    left_grip_pct: float = 0.0
    right_grip_pct: float = 0.0
    left_force_n: float = 0.0
    right_force_n: float = 0.0
    left_sim_contact_n: float = 0.0
    right_sim_contact_n: float = 0.0


class MetricsTracker:
    """Computes comprehensive quantitative robotics metrics (latency, tracking RMSE, jitter, replans, rejections, collisions)."""

    def __init__(self, window_size: int = 60) -> None:
        self._frame_times: deque[float] = deque(maxlen=window_size)
        self._latencies_ms: deque[float] = deque(maxlen=window_size)
        self._ik_errors_m: deque[float] = deque(maxlen=window_size)
        self._ori_errors_rad: deque[float] = deque(maxlen=window_size)
        self._track_rmses_rad: deque[float] = deque(maxlen=window_size)
        self._raw_ik_rmses_rad: deque[float] = deque(maxlen=window_size)
        self._peak_joint_error_rad: float = 0.0
        self._stationary_jitters: deque[float] = deque(maxlen=window_size)
        self._velocities: deque[float] = deque(maxlen=window_size)
        self._accelerations: deque[float] = deque(maxlen=window_size)
        self._jerks: deque[float] = deque(maxlen=window_size)
        self._confidences: deque[float] = deque(maxlen=window_size)
        self._saturations: deque[float] = deque(maxlen=window_size)
        self._peak_force_n: float = 0.0
        self._total_frames: int = 0
        self._feasible_frames: int = 0
        self._occluded_frames: int = 0
        self._frame_drops: int = 0
        self._total_collisions: int = 0
        self._total_replans: int = 0
        self._total_rejected_targets: int = 0
        self._velocity_violations: int = 0
        self._acceleration_violations: int = 0

        self._occlusion_start_t: float | None = None
        self._current_occlusion_dur_s: float = 0.0
        self._max_occlusion_dur_s: float = 0.0
        self._last_occlusion_end_t: float | None = None
        self._last_recovery_time_s: float = 0.0

        self._prev_q: np.ndarray | None = None
        self._prev_v: np.ndarray | None = None
        self._prev_a: np.ndarray | None = None
        self._prev_t: float | None = None

    def update(
        self,
        *,
        timestamp: float,
        q_actual: np.ndarray,
        capture_ms: float,
        perception_ms: float,
        retarget_ms: float,
        sim_render_ms: float,
        ik_position_error_m: float,
        joint_limit_warnings: list[str],
        pose_detected: bool,
        left_hand_detected: bool,
        right_hand_detected: bool,
        occlusion_warning: bool,
        control_ms: float = 0.0,
        ik_orientation_error_rad: float = 0.0,
        q_desired: np.ndarray | None = None,
        q_filtered: np.ndarray | None = None,
        controller_saturation_ratio: float = 0.0,
        mean_landmark_confidence: float = 1.0,
        collision_count: int = 0,
        replan_event: bool = False,
        rejected_target_event: bool = False,
        degradation_mode: str = "nominal",
        max_velocity_limit: float = 12.0,
        max_acceleration_limit: float = 100.0,
        left_grip_ratio: float = 0.0,
        right_grip_ratio: float = 0.0,
        left_force_n: float = 0.0,
        right_force_n: float = 0.0,
        left_sim_contact_n: float = 0.0,
        right_sim_contact_n: float = 0.0,
    ) -> FrameMetrics:
        now = time.perf_counter()
        self._frame_times.append(now)
        if len(self._frame_times) >= 2:
            span = self._frame_times[-1] - self._frame_times[0]
            fps = (len(self._frame_times) - 1) / max(span, 1e-6)
        else:
            fps = 0.0

        total_ms = capture_ms + perception_ms + retarget_ms + control_ms + sim_render_ms
        self._latencies_ms.append(total_ms)
        self._ik_errors_m.append(ik_position_error_m)
        self._ori_errors_rad.append(ik_orientation_error_rad)
        self._confidences.append(mean_landmark_confidence)
        self._saturations.append(controller_saturation_ratio)
        self._peak_force_n = max(self._peak_force_n, float(left_force_n), float(right_force_n))
        self._total_collisions += int(collision_count)
        if replan_event:
            self._total_replans += 1
        if rejected_target_event:
            self._total_rejected_targets += 1

        q_arr = np.asarray(q_actual, dtype=np.float64)
        ref_q = np.asarray(q_filtered if q_filtered is not None else (q_desired if q_desired is not None else q_arr), dtype=np.float64)
        track_err = ref_q - q_arr
        track_rmse = float(np.sqrt(np.mean(track_err ** 2)))
        peak_err = float(np.max(np.abs(track_err)))
        self._track_rmses_rad.append(track_rmse)
        self._peak_joint_error_rad = max(self._peak_joint_error_rad, peak_err)

        if q_desired is not None:
            raw_err = np.asarray(q_desired, dtype=np.float64) - q_arr
            self._raw_ik_rmses_rad.append(float(np.sqrt(np.mean(raw_err ** 2))))

        mean_vel = 0.0
        mean_acc = 0.0
        mean_jerk = 0.0
        stat_jitter = 0.0

        if self._prev_q is not None and self._prev_t is not None:
            dt = max(timestamp - self._prev_t, 1e-4)
            if dt > 0.085:  # Frame interval > 85ms (< 12 FPS) counts as a frame drop
                self._frame_drops += 1
            dq = np.abs(q_arr - self._prev_q)
            v = (q_arr - self._prev_q) / dt
            mean_vel = float(np.mean(np.abs(v)))
            if float(np.max(np.abs(v))) > max_velocity_limit + 1e-3:
                self._velocity_violations += 1
            if mean_vel < 0.08:
                stat_jitter = float(np.mean(dq))
                self._stationary_jitters.append(stat_jitter)

            if self._prev_v is not None:
                a = (v - self._prev_v) / dt
                mean_acc = float(np.mean(np.abs(a)))
                if float(np.max(np.abs(a))) > max_acceleration_limit + 1e-2:
                    self._acceleration_violations += 1
                if self._prev_a is not None:
                    j = (a - self._prev_a) / dt
                    mean_jerk = float(np.mean(np.abs(j)))
                self._prev_a = a
            self._prev_v = v
        self._prev_q = q_arr.copy()
        self._prev_t = timestamp

        self._velocities.append(mean_vel)
        self._accelerations.append(mean_acc)
        self._jerks.append(mean_jerk)

        # Occlusion duration and recovery time tracking
        if occlusion_warning:
            if self._occlusion_start_t is None:
                self._occlusion_start_t = timestamp
            self._current_occlusion_dur_s = max(0.0, timestamp - self._occlusion_start_t)
            self._max_occlusion_dur_s = max(self._max_occlusion_dur_s, self._current_occlusion_dur_s)
            self._last_occlusion_end_t = timestamp
        else:
            if self._occlusion_start_t is not None:
                self._occlusion_start_t = None
                self._current_occlusion_dur_s = 0.0
            if self._last_occlusion_end_t is not None and track_rmse < 0.05:
                self._last_recovery_time_s = max(0.0, timestamp - self._last_occlusion_end_t)
                self._last_occlusion_end_t = None

        self._total_frames += 1
        if len(joint_limit_warnings) == 0:
            self._feasible_frames += 1
        if occlusion_warning:
            self._occluded_frames += 1

        return FrameMetrics(
            timestamp=timestamp,
            fps=fps,
            capture_ms=capture_ms,
            perception_ms=perception_ms,
            retarget_ms=retarget_ms,
            control_ms=control_ms,
            sim_render_ms=sim_render_ms,
            total_ms=total_ms,
            ik_position_error_m=ik_position_error_m,
            ik_orientation_error_rad=ik_orientation_error_rad,
            joint_tracking_rmse_rad=track_rmse,
            peak_joint_error_rad=peak_err,
            stationary_jitter_rad=stat_jitter,
            mean_joint_velocity=mean_vel,
            mean_joint_acceleration=mean_acc,
            mean_joint_jerk=mean_jerk,
            joint_limit_warnings=joint_limit_warnings,
            controller_saturation_ratio=controller_saturation_ratio,
            pose_detected=pose_detected,
            left_hand_detected=left_hand_detected,
            right_hand_detected=right_hand_detected,
            mean_landmark_confidence=mean_landmark_confidence,
            occlusion_warning=occlusion_warning,
            occlusion_duration_s=self._current_occlusion_dur_s,
            recovery_time_s=self._last_recovery_time_s,
            frame_drops=self._frame_drops,
            collision_count=collision_count,
            replan_event=replan_event,
            rejected_target_event=rejected_target_event,
            degradation_mode=degradation_mode,
            left_grip_pct=float(left_grip_ratio) * 100.0,
            right_grip_pct=float(right_grip_ratio) * 100.0,
            left_force_n=float(left_force_n),
            right_force_n=float(right_force_n),
            left_sim_contact_n=float(left_sim_contact_n),
            right_sim_contact_n=float(right_sim_contact_n),
        )

    def summary(self) -> dict[str, float]:
        n = max(self._total_frames, 1)
        return {
            "total_frames": float(self._total_frames),
            "avg_latency_ms": float(np.mean(self._latencies_ms)) if self._latencies_ms else 0.0,
            "avg_ik_error_cm": (
                float(np.mean(self._ik_errors_m)) * 100.0 if self._ik_errors_m else 0.0
            ),
            "avg_ori_error_rad": float(np.mean(self._ori_errors_rad)) if self._ori_errors_rad else 0.0,
            "avg_tracking_rmse_rad": float(np.mean(self._track_rmses_rad)) if self._track_rmses_rad else 0.0,
            "avg_raw_ik_rmse_rad": float(np.mean(self._raw_ik_rmses_rad)) if self._raw_ik_rmses_rad else 0.0,
            "peak_joint_error_rad": float(self._peak_joint_error_rad),
            "stationary_jitter_rad": float(np.mean(self._stationary_jitters)) if self._stationary_jitters else 0.0,
            "avg_velocity_rad_s": float(np.mean(self._velocities)) if self._velocities else 0.0,
            "avg_acceleration_rad_s2": float(np.mean(self._accelerations)) if self._accelerations else 0.0,
            "avg_jerk": float(np.mean(self._jerks)) if self._jerks else 0.0,
            "feasibility_pct": 100.0 * self._feasible_frames / n,
            "occlusion_pct": 100.0 * self._occluded_frames / n,
            "max_occlusion_duration_s": float(self._max_occlusion_dur_s),
            "recovery_time_s": float(self._last_recovery_time_s),
            "frame_drops": float(self._frame_drops),
            "avg_confidence": float(np.mean(self._confidences)) if self._confidences else 0.0,
            "avg_saturation_pct": 100.0 * (float(np.mean(self._saturations)) if self._saturations else 0.0),
            "total_collisions": float(self._total_collisions),
            "total_replans": float(self._total_replans),
            "total_rejected_targets": float(self._total_rejected_targets),
            "velocity_violations": float(self._velocity_violations),
            "acceleration_violations": float(self._acceleration_violations),
            "peak_grip_force_n": float(self._peak_force_n),
        }


@dataclass
class TrajectoryRecorder:
    """Versioned Schema v2.0 Demonstration Episode Recorder with Full Lifecycle State Machine.

    Lifecycle States (`status`):
      - `"idle"` (initial state, automatically transitions to `"recording"` on `start()` or first `append()`)
      - `"recording"` (actively appending synchronized frames)
      - `"paused"` (`append()` is a clean no-op until `resume()` is called)
      - `"stopped"` (recording finalized, ready to `save()` or `discard()`)
      - `"saved"` (persisted to `.npz` + `.meta.json`)
      - `"discarded"` (buffers cleared without writing to disk)
    """

    joint_names: list[str]
    task_label: str = "free_imitation"
    camera_metadata: str = "monocular_rgb_640x480"
    recording_conditions: str = "single_camera_monocular_cpu"
    episode_id: str = field(
        default_factory=lambda: f"ep_{datetime.now(timezone.utc).strftime('%Y%m%d_%H%M%S')}_{uuid.uuid4().hex[:6]}"
    )
    schema_version: str = DATASET_SCHEMA_VERSION
    coordinate_convention: str = COORDINATE_CONVENTION_SPEC
    status: str = "recording"
    created_at_utc: str = field(default_factory=lambda: datetime.now(timezone.utc).isoformat())
    paused_segments_count: int = 0

    timestamps: list[float] = field(default_factory=list)
    control_timestamps: list[float] = field(default_factory=list)
    frame_indices: list[int] = field(default_factory=list)
    human_pose_3d: list[np.ndarray] = field(default_factory=list)
    human_pose_2d: list[np.ndarray] = field(default_factory=list)
    pose_confidence: list[np.ndarray] = field(default_factory=list)
    pose_visibility: list[np.ndarray] = field(default_factory=list)
    left_hand_3d: list[np.ndarray] = field(default_factory=list)
    right_hand_3d: list[np.ndarray] = field(default_factory=list)
    hand_scores: list[np.ndarray] = field(default_factory=list)

    q_target: list[np.ndarray] = field(default_factory=list)  # Raw IK targets
    ik_error_m: list[float] = field(default_factory=list)
    ik_orientation_error_rad: list[float] = field(default_factory=list)

    q_filtered: list[np.ndarray] = field(default_factory=list)  # Generated trajectory reference position (q_ref)
    v_ref: list[np.ndarray] = field(default_factory=list)  # Generated trajectory reference velocity (v_ref)
    a_ref: list[np.ndarray] = field(default_factory=list)  # Generated trajectory reference acceleration (a_ref)
    j_ref: list[np.ndarray] = field(default_factory=list)  # Generated trajectory reference jerk (j_ref)

    q_ctrl_cmd: list[np.ndarray] = field(default_factory=list)  # Controller actuator target command
    applied_torques_nm: list[np.ndarray] = field(default_factory=list)  # Controller PD torques (Nm)
    controller_saturation_ratio: list[float] = field(default_factory=list)

    q_actual: list[np.ndarray] = field(default_factory=list)  # Actual simulated robot joint position
    q_dot_actual: list[np.ndarray] = field(default_factory=list)  # Actual simulated robot joint velocity
    tracking_error_rad: list[np.ndarray] = field(default_factory=list)  # Per-joint tracking error (q_ref - q_actual)
    joint_confidence: list[np.ndarray] = field(default_factory=list)  # Per-joint perception confidence

    replan_event: list[bool] = field(default_factory=list)
    rejected_target_event: list[bool] = field(default_factory=list)
    limit_clipped_count: list[int] = field(default_factory=list)
    velocity_limited: list[bool] = field(default_factory=list)
    acceleration_limited: list[bool] = field(default_factory=list)
    jerk_limited: list[bool] = field(default_factory=list)
    degradation_mode: list[str] = field(default_factory=list)

    grip_aperture: list[np.ndarray] = field(default_factory=list)  # (2,) [left_grip_ratio, right_grip_ratio]
    finger_forces_n: list[np.ndarray] = field(default_factory=list)  # (10,) virtual impedance proxy in N
    simulated_contact_forces_n: list[np.ndarray] = field(default_factory=list)  # (2,) real MuJoCo contact force in N
    occlusion_flag: list[bool] = field(default_factory=list)
    sample_valid: list[bool] = field(default_factory=list)

    def start(self, task_label: str | None = None, recording_conditions: str | None = None) -> None:
        """Starts or restarts a clean episode recording lifecycle."""
        self._clear_buffers()
        if task_label is not None:
            self.task_label = task_label
        if recording_conditions is not None:
            self.recording_conditions = recording_conditions
        self.episode_id = f"ep_{datetime.now(timezone.utc).strftime('%Y%m%d_%H%M%S')}_{uuid.uuid4().hex[:6]}"
        self.created_at_utc = datetime.now(timezone.utc).isoformat()
        self.paused_segments_count = 0
        self.status = "recording"

    def pause(self) -> None:
        """Pauses recording; subsequent `append()` calls are ignored until `resume()`."""
        if self.status == "recording":
            self.status = "paused"
            self.paused_segments_count += 1

    def resume(self) -> None:
        """Resumes a paused recording."""
        if self.status == "paused":
            self.status = "recording"

    def stop(self) -> None:
        """Stops recording and freezes buffers prior to `save()` or `discard()`."""
        if self.status in ("recording", "paused"):
            self.status = "stopped"

    def discard(self) -> None:
        """Explicitly discards the current in-memory recording without writing to disk."""
        self._clear_buffers()
        self.status = "discarded"

    def _clear_buffers(self) -> None:
        for lst in (
            self.timestamps,
            self.control_timestamps,
            self.frame_indices,
            self.human_pose_3d,
            self.human_pose_2d,
            self.pose_confidence,
            self.pose_visibility,
            self.left_hand_3d,
            self.right_hand_3d,
            self.hand_scores,
            self.q_target,
            self.ik_error_m,
            self.ik_orientation_error_rad,
            self.q_filtered,
            self.v_ref,
            self.a_ref,
            self.j_ref,
            self.q_ctrl_cmd,
            self.applied_torques_nm,
            self.controller_saturation_ratio,
            self.q_actual,
            self.q_dot_actual,
            self.tracking_error_rad,
            self.joint_confidence,
            self.replan_event,
            self.rejected_target_event,
            self.limit_clipped_count,
            self.velocity_limited,
            self.acceleration_limited,
            self.jerk_limited,
            self.degradation_mode,
            self.grip_aperture,
            self.finger_forces_n,
            self.simulated_contact_forces_n,
            self.occlusion_flag,
            self.sample_valid,
        ):
            lst.clear()

    def append(
        self,
        timestamp: float,
        pose_3d: np.ndarray | None,
        q_target: np.ndarray,
        q_actual: np.ndarray,
        ik_error_m: float,
        occlusion_flag: bool,
        *,
        frame_index: int | None = None,
        control_timestamp: float | None = None,
        pose_2d: np.ndarray | None = None,
        pose_conf: np.ndarray | None = None,
        pose_vis: np.ndarray | None = None,
        left_hand_pts: np.ndarray | None = None,
        right_hand_pts: np.ndarray | None = None,
        left_hand_score: float = 0.0,
        right_hand_score: float = 0.0,
        ik_orientation_error_rad: float = 0.0,
        q_filtered: np.ndarray | None = None,
        v_ref: np.ndarray | None = None,
        a_ref: np.ndarray | None = None,
        j_ref: np.ndarray | None = None,
        q_ctrl_cmd: np.ndarray | None = None,
        applied_torques_nm: np.ndarray | None = None,
        q_dot_actual: np.ndarray | None = None,
        tracking_error_rad: np.ndarray | None = None,
        joint_confidence: np.ndarray | None = None,
        replan_event: bool = False,
        rejected_target_event: bool = False,
        limit_clipped_count: int = 0,
        velocity_limited: bool = False,
        acceleration_limited: bool = False,
        jerk_limited: bool = False,
        degradation_mode: str = "nominal",
        controller_saturation_ratio: float = 0.0,
        left_grip_ratio: float = 0.0,
        right_grip_ratio: float = 0.0,
        left_finger_forces_n: np.ndarray | None = None,
        right_finger_forces_n: np.ndarray | None = None,
        left_sim_contact_n: float = 0.0,
        right_sim_contact_n: float = 0.0,
        tracking_valid: bool = True,
    ) -> bool:
        """Appends one synchronized sample when `status == 'recording'`. Returns False if paused/stopped/discarded."""
        if self.status != "recording":
            return False

        self.timestamps.append(float(timestamp))
        self.control_timestamps.append(float(timestamp if control_timestamp is None else control_timestamp))
        self.frame_indices.append(int(len(self.timestamps) - 1 if frame_index is None else frame_index))

        if pose_3d is None:
            self.human_pose_3d.append(np.full((33, 3), np.nan, dtype=np.float32))
            is_pose_finite = False
        else:
            p_arr = np.asarray(pose_3d, dtype=np.float32)
            self.human_pose_3d.append(p_arr)
            is_pose_finite = bool(np.all(np.isfinite(p_arr)))

        self.human_pose_2d.append(
            np.full((33, 3), np.nan, dtype=np.float32) if pose_2d is None else np.asarray(pose_2d, dtype=np.float32)
        )
        p_vis_arr = np.zeros(33, dtype=np.float32) if pose_vis is None else np.asarray(pose_vis, dtype=np.float32)
        p_conf_arr = p_vis_arr.copy() if pose_conf is None else np.asarray(pose_conf, dtype=np.float32)
        self.pose_visibility.append(p_vis_arr)
        self.pose_confidence.append(p_conf_arr)

        self.left_hand_3d.append(
            np.full((21, 3), np.nan, dtype=np.float32) if left_hand_pts is None else np.asarray(left_hand_pts, dtype=np.float32)
        )
        self.right_hand_3d.append(
            np.full((21, 3), np.nan, dtype=np.float32) if right_hand_pts is None else np.asarray(right_hand_pts, dtype=np.float32)
        )
        lh_sc = float(left_hand_score) if left_hand_pts is not None and left_hand_score == 0.0 else float(left_hand_score)
        if left_hand_pts is not None and lh_sc == 0.0:
            lh_sc = 0.95
        rh_sc = float(right_hand_score)
        if right_hand_pts is not None and rh_sc == 0.0:
            rh_sc = 0.95
        self.hand_scores.append(np.array([lh_sc, rh_sc], dtype=np.float32))

        qt = np.asarray(q_target, dtype=np.float32)
        qa = np.asarray(q_actual, dtype=np.float32)
        qf = qt.copy() if q_filtered is None else np.asarray(q_filtered, dtype=np.float32)
        vr = np.zeros_like(qf) if v_ref is None else np.asarray(v_ref, dtype=np.float32)
        ar = np.zeros_like(qf) if a_ref is None else np.asarray(a_ref, dtype=np.float32)
        jr = np.zeros_like(qf) if j_ref is None else np.asarray(j_ref, dtype=np.float32)
        qcmd = qf.copy() if q_ctrl_cmd is None else np.asarray(q_ctrl_cmd, dtype=np.float32)
        tau = np.zeros_like(qa) if applied_torques_nm is None else np.asarray(applied_torques_nm, dtype=np.float32)
        qd = np.zeros_like(qa) if q_dot_actual is None else np.asarray(q_dot_actual, dtype=np.float32)
        terr = (qf - qa) if tracking_error_rad is None else np.asarray(tracking_error_rad, dtype=np.float32)
        jconf = np.ones_like(qt) if joint_confidence is None else np.asarray(joint_confidence, dtype=np.float32)

        self.q_target.append(qt)
        self.ik_error_m.append(float(ik_error_m))
        self.ik_orientation_error_rad.append(float(ik_orientation_error_rad))
        self.q_filtered.append(qf)
        self.v_ref.append(vr)
        self.a_ref.append(ar)
        self.j_ref.append(jr)
        self.q_ctrl_cmd.append(qcmd)
        self.applied_torques_nm.append(tau)
        self.controller_saturation_ratio.append(float(controller_saturation_ratio))
        self.q_actual.append(qa)
        self.q_dot_actual.append(qd)
        self.tracking_error_rad.append(terr)
        self.joint_confidence.append(jconf)

        self.replan_event.append(bool(replan_event))
        self.rejected_target_event.append(bool(rejected_target_event))
        self.limit_clipped_count.append(int(limit_clipped_count))
        self.velocity_limited.append(bool(velocity_limited))
        self.acceleration_limited.append(bool(acceleration_limited))
        self.jerk_limited.append(bool(jerk_limited))
        self.degradation_mode.append(str(degradation_mode))

        self.grip_aperture.append(np.array([left_grip_ratio, right_grip_ratio], dtype=np.float32))
        lf = np.zeros(5, dtype=np.float32) if left_finger_forces_n is None else np.asarray(left_finger_forces_n, dtype=np.float32)
        rf = np.zeros(5, dtype=np.float32) if right_finger_forces_n is None else np.asarray(right_finger_forces_n, dtype=np.float32)
        self.finger_forces_n.append(np.concatenate([lf, rf]))
        self.simulated_contact_forces_n.append(np.array([left_sim_contact_n, right_sim_contact_n], dtype=np.float32))
        self.occlusion_flag.append(bool(occlusion_flag))

        valid = bool(
            tracking_valid
            and is_pose_finite
            and np.all(np.isfinite(qt))
            and np.all(np.isfinite(qa))
            and ik_error_m < 0.15
        )
        self.sample_valid.append(valid)
        return True

    def save(
        self,
        path: str | Path,
        *,
        allow_overwrite: bool = True,
        write_meta_json: bool = True,
    ) -> Path:
        """Saves Schema v2.0 `.npz` file and optional `.meta.json` sidecar with validation & quality assessment."""
        if self.status == "discarded":
            raise RuntimeError("Cannot save a discarded TrajectoryRecorder episode.")
        validate_safe_episode_id(self.episode_id)
        out = Path(path)
        if out.exists() and not allow_overwrite:
            raise FileExistsError(f"Episode file already exists: {out}")
        out.parent.mkdir(parents=True, exist_ok=True)
        n_j = len(self.joint_names)
        self.status = "saved"

        np.savez_compressed(
            out,
            schema_version=np.array(self.schema_version),
            episode_id=np.array(self.episode_id),
            recording_status=np.array(self.status),
            created_at_utc=np.array(self.created_at_utc),
            coordinate_convention=np.array(self.coordinate_convention),
            recording_conditions=np.array(self.recording_conditions),
            paused_segments_count=np.array(self.paused_segments_count, dtype=np.int32),
            joint_names=np.array(self.joint_names),
            task_label=np.array(self.task_label),
            camera_metadata=np.array(self.camera_metadata),
            timestamps=np.array(self.timestamps, dtype=np.float64),
            control_timestamps=np.array(self.control_timestamps, dtype=np.float64),
            frame_indices=np.array(self.frame_indices, dtype=np.int32),
            human_pose_3d=np.stack(self.human_pose_3d) if self.human_pose_3d else np.empty((0, 33, 3), dtype=np.float32),
            human_pose_2d=np.stack(self.human_pose_2d) if self.human_pose_2d else np.empty((0, 33, 3), dtype=np.float32),
            pose_confidence=np.stack(self.pose_confidence) if self.pose_confidence else np.empty((0, 33), dtype=np.float32),
            pose_visibility=np.stack(self.pose_visibility) if self.pose_visibility else np.empty((0, 33), dtype=np.float32),
            left_hand_3d=np.stack(self.left_hand_3d) if self.left_hand_3d else np.empty((0, 21, 3), dtype=np.float32),
            right_hand_3d=np.stack(self.right_hand_3d) if self.right_hand_3d else np.empty((0, 21, 3), dtype=np.float32),
            hand_scores=np.stack(self.hand_scores) if self.hand_scores else np.empty((0, 2), dtype=np.float32),
            q_target=np.stack(self.q_target) if self.q_target else np.empty((0, n_j), dtype=np.float32),
            ik_error_m=np.array(self.ik_error_m, dtype=np.float32),
            ik_orientation_error_rad=np.array(self.ik_orientation_error_rad, dtype=np.float32),
            q_filtered=np.stack(self.q_filtered) if self.q_filtered else np.empty((0, n_j), dtype=np.float32),
            q_ref=np.stack(self.q_filtered) if self.q_filtered else np.empty((0, n_j), dtype=np.float32),
            v_ref=np.stack(self.v_ref) if self.v_ref else np.empty((0, n_j), dtype=np.float32),
            a_ref=np.stack(self.a_ref) if self.a_ref else np.empty((0, n_j), dtype=np.float32),
            j_ref=np.stack(self.j_ref) if self.j_ref else np.empty((0, n_j), dtype=np.float32),
            q_ctrl_cmd=np.stack(self.q_ctrl_cmd) if self.q_ctrl_cmd else np.empty((0, n_j), dtype=np.float32),
            applied_torques_nm=np.stack(self.applied_torques_nm) if self.applied_torques_nm else np.empty((0, n_j), dtype=np.float32),
            controller_saturation_ratio=np.array(self.controller_saturation_ratio, dtype=np.float32),
            q_actual=np.stack(self.q_actual) if self.q_actual else np.empty((0, n_j), dtype=np.float32),
            q_dot_actual=np.stack(self.q_dot_actual) if self.q_dot_actual else np.empty((0, n_j), dtype=np.float32),
            tracking_error_rad=np.stack(self.tracking_error_rad) if self.tracking_error_rad else np.empty((0, n_j), dtype=np.float32),
            joint_confidence=np.stack(self.joint_confidence) if self.joint_confidence else np.empty((0, n_j), dtype=np.float32),
            replan_event=np.array(self.replan_event, dtype=bool),
            rejected_target_event=np.array(self.rejected_target_event, dtype=bool),
            limit_clipped_count=np.array(self.limit_clipped_count, dtype=np.int32),
            velocity_limited=np.array(self.velocity_limited, dtype=bool),
            acceleration_limited=np.array(self.acceleration_limited, dtype=bool),
            jerk_limited=np.array(self.jerk_limited, dtype=bool),
            degradation_mode=np.array(self.degradation_mode),
            grip_aperture=np.stack(self.grip_aperture) if self.grip_aperture else np.empty((0, 2), dtype=np.float32),
            finger_forces_n=np.stack(self.finger_forces_n) if self.finger_forces_n else np.empty((0, 10), dtype=np.float32),
            simulated_contact_forces_n=(
                np.stack(self.simulated_contact_forces_n) if self.simulated_contact_forces_n else np.empty((0, 2), dtype=np.float32)
            ),
            occlusion_flag=np.array(self.occlusion_flag, dtype=bool),
            sample_valid=np.array(self.sample_valid, dtype=bool),
        )

        if write_meta_json:
            val_rep = EpisodeValidator(expected_joint_names=self.joint_names).validate(out)
            qual_rep = DemonstrationQualityAssessor().assess(out, validation_report=val_rep)
            meta_p = out.with_suffix(".meta.json")
            meta_payload = {
                "episode_id": self.episode_id,
                "schema_version": self.schema_version,
                "recording_status": self.status,
                "task_label": self.task_label,
                "recording_conditions": self.recording_conditions,
                "coordinate_convention": self.coordinate_convention,
                "created_at_utc": self.created_at_utc,
                "start_timestamp_s": float(self.timestamps[0]) if self.timestamps else 0.0,
                "end_timestamp_s": float(self.timestamps[-1]) if self.timestamps else 0.0,
                "duration_s": val_rep.duration_s,
                "frame_count": val_rep.num_frames,
                "paused_segments_count": self.paused_segments_count,
                "num_joints": n_j,
                " validation": asdict(val_rep),
                "validation": asdict(val_rep),
                "quality": asdict(qual_rep),
            }
            meta_payload.pop(" validation", None)
            meta_p.write_text(json.dumps(meta_payload, indent=2), encoding="utf-8")

        return out

    @staticmethod
    def validate_episode(path: str | Path) -> dict[str, object]:
        """Validates a recorded `.npz` episode file using `EpisodeValidator` and `DemonstrationQualityAssessor`."""
        val_rep = EpisodeValidator().validate(path)
        qual_rep = DemonstrationQualityAssessor().assess(path, validation_report=val_rep)
        d = np.load(Path(path), allow_pickle=False)
        valid_mask = d["sample_valid"] if "sample_valid" in d else np.ones(val_rep.num_frames, dtype=bool)
        return {
            "episode_id": val_rep.episode_id,
            "schema_version": val_rep.schema_version,
            "version_compatible": val_rep.version_compatible,
            "is_valid": val_rep.is_valid,
            "num_frames": val_rep.num_frames,
            "num_joints": val_rep.num_joints,
            "duration_s": val_rep.duration_s,
            "timestamps_monotonic": val_rep.timestamps_monotonic,
            "duplicate_timestamp_count": val_rep.duplicate_timestamp_count,
            "valid_sample_ratio": float(np.mean(valid_mask)) if val_rep.num_frames > 0 else 0.0,
            "has_hand_landmarks": "left_hand_3d" in d and "right_hand_3d" in d,
            "has_filtered_targets": "q_filtered" in d or "q_ref" in d,
            "has_reference_velocity": "v_ref" in d,
            "has_controller_commands": "q_ctrl_cmd" in d and "applied_torques_nm" in d,
            "errors": val_rep.errors,
            "warnings": val_rep.warnings,
            "quality_classification": qual_rep.classification,
            "quality_score": qual_rep.overall_score,
        }


def save_trajectory_comparison_plot(npz_path: str | Path, output_png: str | Path) -> Path:
    """Generates a 6-panel Phase-7 Episode Audit & Replay Visualization Plot:
    Panels 1-4: Target Joint Positions (`q_target`) vs Reference Trajectory (`q_ref`) vs Actual Simulator Positions (`q_actual`)
    Panel 5: RMS Tracking Error (`||q_ref - q_actual||`) & IK Error (`ik_error_m`) over time
    Panel 6: Mean Perception Confidence & Safety Events (Replans, Rejected Targets, Occlusion, Saturation)
    """
    d = np.load(Path(npz_path), allow_pickle=False)
    ts = d["timestamps"]
    qt = d["q_target"]
    qf = d["q_ref"] if "q_ref" in d else (d["q_filtered"] if "q_filtered" in d else qt)
    qa = d["q_actual"]
    replans = d["replan_event"] if "replan_event" in d else np.zeros(len(ts), dtype=bool)
    rejects = d["rejected_target_event"] if "rejected_target_event" in d else np.zeros(len(ts), dtype=bool)
    occlusions = d["occlusion_flag"] if "occlusion_flag" in d else np.zeros(len(ts), dtype=bool)
    sat_ratio = d["controller_saturation_ratio"] if "controller_saturation_ratio" in d else np.zeros(len(ts), dtype=np.float32)
    ik_err = d["ik_error_m"] if "ik_error_m" in d else np.zeros(len(ts), dtype=np.float32)
    p_conf = (
        np.nanmean(d["pose_confidence"], axis=1)
        if "pose_confidence" in d and d["pose_confidence"].ndim == 2
        else (
            np.nanmean(d["pose_visibility"], axis=1)
            if "pose_visibility" in d and d["pose_visibility"].ndim == 2
            else np.ones(len(ts), dtype=np.float32)
        )
    )
    names = [str(x) for x in d["joint_names"]]
    schema_v = str(d["schema_version"]) if "schema_version" in d else "1.0"
    ep_id = str(d["episode_id"]) if "episode_id" in d else Path(npz_path).stem

    import cv2

    w, h = 1180, 980
    canvas = np.full((h, w, 3), (24, 26, 32), dtype=np.uint8)
    cv2.putText(
        canvas,
        f"DEMONSTRATION EPISODE AUDIT (Schema v{schema_v} | {ep_id}): TARGET vs REFERENCE vs ACTUAL + SAFETY",
        (24, 32),
        cv2.FONT_HERSHEY_SIMPLEX,
        0.56,
        (235, 240, 250),
        2,
        cv2.LINE_AA,
    )

    # Legend
    cv2.line(canvas, (24, 52), (58, 52), (80, 150, 255), 2, cv2.LINE_AA)
    cv2.putText(canvas, "IK Target (q_target)", (64, 57), cv2.FONT_HERSHEY_SIMPLEX, 0.42, (80, 150, 255), 1, cv2.LINE_AA)
    cv2.line(canvas, (235, 52), (269, 52), (255, 200, 60), 2, cv2.LINE_AA)
    cv2.putText(canvas, "Trajectory Ref (q_ref)", (275, 57), cv2.FONT_HERSHEY_SIMPLEX, 0.42, (255, 200, 60), 1, cv2.LINE_AA)
    cv2.line(canvas, (465, 52), (499, 52), (90, 240, 130), 2, cv2.LINE_AA)
    cv2.putText(canvas, "Actual Sim (q_actual)", (505, 57), cv2.FONT_HERSHEY_SIMPLEX, 0.42, (90, 240, 130), 1, cv2.LINE_AA)
    cv2.putText(
        canvas,
        f"Frames: {len(ts)} | Replans: {int(np.sum(replans))} | Rejected: {int(np.sum(rejects))} | Occluded: {int(np.sum(occlusions))}",
        (700, 57),
        cv2.FONT_HERSHEY_SIMPLEX,
        0.41,
        (200, 210, 225),
        1,
        cv2.LINE_AA,
    )

    target_check = ["left_shoulder_pitch_joint", "left_elbow_joint", "right_shoulder_pitch_joint", "left_hand_index_0_joint"]
    plot_idxs = [names.index(jn) if jn in names else i for i, jn in enumerate(target_check)]

    n = len(ts)
    for row, j_idx in enumerate(plot_idxs):
        y0 = 74 + row * 144
        y1 = y0 + 124
        x0, x1 = 70, w - 30
        cv2.rectangle(canvas, (x0, y0), (x1, y1), (36, 40, 48), -1)
        cv2.rectangle(canvas, (x0, y0), (x1, y1), (70, 75, 88), 1)

        j_name = names[j_idx] if j_idx < len(names) else f"joint_{j_idx}"
        rmse_ref = float(np.sqrt(np.mean((qf[:, j_idx] - qa[:, j_idx]) ** 2))) if n > 0 else 0.0
        rmse_ik = float(np.sqrt(np.mean((qt[:, j_idx] - qa[:, j_idx]) ** 2))) if n > 0 else 0.0
        cv2.putText(
            canvas,
            f"{j_name}  (Ref->Actual RMSE: {rmse_ref:.4f} rad | RawIK->Actual RMSE: {rmse_ik:.4f} rad)",
            (x0 + 10, y0 + 19),
            cv2.FONT_HERSHEY_SIMPLEX,
            0.44,
            (215, 220, 235),
            1,
            cv2.LINE_AA,
        )

        if n >= 2:
            vals = np.concatenate([qt[:, j_idx], qf[:, j_idx], qa[:, j_idx]])
            vmin, vmax = float(np.min(vals)) - 0.08, float(np.max(vals)) + 0.08
            if abs(vmax - vmin) < 1e-4:
                vmax = vmin + 0.2

            def to_pts(series: np.ndarray) -> np.ndarray:
                xs = np.linspace(x0 + 8, x1 - 8, n).astype(np.int32)
                ys = (y1 - 8 - ((series - vmin) / (vmax - vmin)) * (y1 - y0 - 30)).astype(np.int32)
                return np.column_stack([xs, ys]).reshape(-1, 1, 2)

            cv2.polylines(canvas, [to_pts(qt[:, j_idx])], False, (80, 150, 255), 1, cv2.LINE_AA)
            cv2.polylines(canvas, [to_pts(qf[:, j_idx])], False, (255, 200, 60), 2, cv2.LINE_AA)
            cv2.polylines(canvas, [to_pts(qa[:, j_idx])], False, (90, 240, 130), 2, cv2.LINE_AA)

    # Panel 5: Per-frame Tracking Error RMSE & IK Position Error
    y0_5, y1_5 = 652, 782
    x0, x1 = 70, w - 30
    cv2.rectangle(canvas, (x0, y0_5), (x1, y1_5), (36, 40, 48), -1)
    cv2.rectangle(canvas, (x0, y0_5), (x1, y1_5), (70, 75, 88), 1)
    frame_track_rmse = np.sqrt(np.mean((qf - qa) ** 2, axis=1)) if n > 0 else np.zeros(0)
    mean_tr_rmse = float(np.mean(frame_track_rmse)) if n > 0 else 0.0
    mean_ik_cm = float(np.mean(ik_err) * 100.0) if n > 0 else 0.0
    cv2.putText(
        canvas,
        f"Tracking Error RMSE (cyan, mean={mean_tr_rmse:.4f} rad) & IK Wrist Error (magenta, mean={mean_ik_cm:.2f} cm)",
        (x0 + 10, y0_5 + 19),
        cv2.FONT_HERSHEY_SIMPLEX,
        0.44,
        (215, 220, 235),
        1,
        cv2.LINE_AA,
    )
    if n >= 2:
        xs = np.linspace(x0 + 8, x1 - 8, n).astype(np.int32)
        emax = max(float(np.max(frame_track_rmse)), float(np.max(ik_err)), 0.05) * 1.15
        ys_tr = (y1_5 - 8 - np.clip(frame_track_rmse / emax, 0.0, 1.0) * (y1_5 - y0_5 - 30)).astype(np.int32)
        ys_ik = (y1_5 - 8 - np.clip(ik_err / emax, 0.0, 1.0) * (y1_5 - y0_5 - 30)).astype(np.int32)
        cv2.polylines(canvas, [np.column_stack([xs, ys_tr]).reshape(-1, 1, 2)], False, (255, 220, 80), 2, cv2.LINE_AA)
        cv2.polylines(canvas, [np.column_stack([xs, ys_ik]).reshape(-1, 1, 2)], False, (230, 110, 255), 1, cv2.LINE_AA)

    # Panel 6: Perception Confidence & Safety Events (Replans, Rejections, Saturation, Occlusion)
    y0_6, y1_6 = 804, 944
    cv2.rectangle(canvas, (x0, y0_6), (x1, y1_6), (36, 40, 48), -1)
    cv2.rectangle(canvas, (x0, y0_6), (x1, y1_6), (70, 75, 88), 1)
    mean_c = float(np.nanmean(p_conf)) if n > 0 else 0.0
    cv2.putText(
        canvas,
        f"Perception Confidence (green, mean={mean_c:.2f}) | Actuator Saturation (orange) | Safety Events (red=reject/occ, blue=replan)",
        (x0 + 10, y0_6 + 19),
        cv2.FONT_HERSHEY_SIMPLEX,
        0.43,
        (215, 220, 235),
        1,
        cv2.LINE_AA,
    )
    if n >= 2:
        xs = np.linspace(x0 + 8, x1 - 8, n).astype(np.int32)
        conf_clean = np.clip(np.nan_to_num(p_conf, nan=0.0), 0.0, 1.0)
        ys_conf = (y1_6 - 10 - conf_clean * (y1_6 - y0_6 - 34)).astype(np.int32)
        ys_sat = (y1_6 - 10 - np.clip(sat_ratio, 0.0, 1.0) * (y1_6 - y0_6 - 34)).astype(np.int32)
        cv2.polylines(canvas, [np.column_stack([xs, ys_conf]).reshape(-1, 1, 2)], False, (100, 240, 140), 2, cv2.LINE_AA)
        cv2.polylines(canvas, [np.column_stack([xs, ys_sat]).reshape(-1, 1, 2)], False, (60, 160, 255), 1, cv2.LINE_AA)
        for i in range(n):
            if replans[i]:
                cv2.circle(canvas, (int(xs[i]), y1_6 - 12), 2, (255, 200, 60), -1)
            if rejects[i] or occlusions[i]:
                cv2.line(canvas, (int(xs[i]), y0_6 + 26), (int(xs[i]), y1_6 - 8), (70, 70, 250), 1)

    out_p = Path(output_png)
    out_p.parent.mkdir(parents=True, exist_ok=True)
    cv2.imwrite(str(out_p), canvas)
    return out_p
