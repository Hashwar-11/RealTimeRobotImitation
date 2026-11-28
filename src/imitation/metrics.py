"""Quantitative telemetry, evaluation metrics, trajectory plotting, and episode-based dataset recording & replay."""

from __future__ import annotations

from collections import deque
from dataclasses import dataclass, field
from pathlib import Path
import time
import numpy as np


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
    """Episode-based synchronized dataset recorder with trajectory reference states, velocities, and replan/rejection telemetry."""

    joint_names: list[str]
    task_label: str = "free_imitation"
    camera_metadata: str = "monocular_rgb_640x480"
    timestamps: list[float] = field(default_factory=list)
    control_timestamps: list[float] = field(default_factory=list)
    human_pose_3d: list[np.ndarray] = field(default_factory=list)
    pose_visibility: list[np.ndarray] = field(default_factory=list)
    left_hand_3d: list[np.ndarray] = field(default_factory=list)
    right_hand_3d: list[np.ndarray] = field(default_factory=list)
    q_target: list[np.ndarray] = field(default_factory=list)  # Raw IK targets
    q_filtered: list[np.ndarray] = field(default_factory=list)  # Generated trajectory reference position (q_ref)
    v_ref: list[np.ndarray] = field(default_factory=list)  # Generated trajectory reference velocity (v_ref)
    q_actual: list[np.ndarray] = field(default_factory=list)  # Actual simulated robot joint position
    q_dot_actual: list[np.ndarray] = field(default_factory=list)  # Actual simulated robot joint velocity
    tracking_error_rad: list[np.ndarray] = field(default_factory=list)  # Per-joint tracking error (q_ref - q_actual)
    joint_confidence: list[np.ndarray] = field(default_factory=list)  # Per-joint perception confidence
    replan_event: list[bool] = field(default_factory=list)
    rejected_target_event: list[bool] = field(default_factory=list)
    controller_saturation_ratio: list[float] = field(default_factory=list)
    grip_aperture: list[np.ndarray] = field(default_factory=list)  # (2,) [left_grip_ratio, right_grip_ratio]
    finger_forces_n: list[np.ndarray] = field(default_factory=list)  # (10,) virtual impedance proxy in N
    simulated_contact_forces_n: list[np.ndarray] = field(default_factory=list)  # (2,) real MuJoCo contact force in N
    ik_error_m: list[float] = field(default_factory=list)
    occlusion_flag: list[bool] = field(default_factory=list)
    sample_valid: list[bool] = field(default_factory=list)

    def append(
        self,
        timestamp: float,
        pose_3d: np.ndarray | None,
        q_target: np.ndarray,
        q_actual: np.ndarray,
        ik_error_m: float,
        occlusion_flag: bool,
        *,
        control_timestamp: float | None = None,
        pose_vis: np.ndarray | None = None,
        left_hand_pts: np.ndarray | None = None,
        right_hand_pts: np.ndarray | None = None,
        q_filtered: np.ndarray | None = None,
        v_ref: np.ndarray | None = None,
        q_dot_actual: np.ndarray | None = None,
        tracking_error_rad: np.ndarray | None = None,
        joint_confidence: np.ndarray | None = None,
        replan_event: bool = False,
        rejected_target_event: bool = False,
        controller_saturation_ratio: float = 0.0,
        left_grip_ratio: float = 0.0,
        right_grip_ratio: float = 0.0,
        left_finger_forces_n: np.ndarray | None = None,
        right_finger_forces_n: np.ndarray | None = None,
        left_sim_contact_n: float = 0.0,
        right_sim_contact_n: float = 0.0,
        tracking_valid: bool = True,
    ) -> None:
        self.timestamps.append(float(timestamp))
        self.control_timestamps.append(float(timestamp if control_timestamp is None else control_timestamp))
        if pose_3d is None:
            self.human_pose_3d.append(np.full((33, 3), np.nan, dtype=np.float32))
            is_pose_finite = False
        else:
            p_arr = np.asarray(pose_3d, dtype=np.float32)
            self.human_pose_3d.append(p_arr)
            is_pose_finite = bool(np.all(np.isfinite(p_arr)))

        self.pose_visibility.append(
            np.zeros(33, dtype=np.float32) if pose_vis is None else np.asarray(pose_vis, dtype=np.float32)
        )
        self.left_hand_3d.append(
            np.full((21, 3), np.nan, dtype=np.float32) if left_hand_pts is None else np.asarray(left_hand_pts, dtype=np.float32)
        )
        self.right_hand_3d.append(
            np.full((21, 3), np.nan, dtype=np.float32) if right_hand_pts is None else np.asarray(right_hand_pts, dtype=np.float32)
        )

        qt = np.asarray(q_target, dtype=np.float32)
        qa = np.asarray(q_actual, dtype=np.float32)
        qf = qt.copy() if q_filtered is None else np.asarray(q_filtered, dtype=np.float32)
        vr = np.zeros_like(qf) if v_ref is None else np.asarray(v_ref, dtype=np.float32)
        qd = np.zeros_like(qa) if q_dot_actual is None else np.asarray(q_dot_actual, dtype=np.float32)
        terr = (qf - qa) if tracking_error_rad is None else np.asarray(tracking_error_rad, dtype=np.float32)
        jconf = np.ones_like(qt) if joint_confidence is None else np.asarray(joint_confidence, dtype=np.float32)

        self.q_target.append(qt)
        self.q_filtered.append(qf)
        self.v_ref.append(vr)
        self.q_actual.append(qa)
        self.q_dot_actual.append(qd)
        self.tracking_error_rad.append(terr)
        self.joint_confidence.append(jconf)
        self.replan_event.append(bool(replan_event))
        self.rejected_target_event.append(bool(rejected_target_event))
        self.controller_saturation_ratio.append(float(controller_saturation_ratio))

        self.grip_aperture.append(np.array([left_grip_ratio, right_grip_ratio], dtype=np.float32))
        lf = np.zeros(5, dtype=np.float32) if left_finger_forces_n is None else np.asarray(left_finger_forces_n, dtype=np.float32)
        rf = np.zeros(5, dtype=np.float32) if right_finger_forces_n is None else np.asarray(right_finger_forces_n, dtype=np.float32)
        self.finger_forces_n.append(np.concatenate([lf, rf]))
        self.simulated_contact_forces_n.append(np.array([left_sim_contact_n, right_sim_contact_n], dtype=np.float32))
        self.ik_error_m.append(float(ik_error_m))
        self.occlusion_flag.append(bool(occlusion_flag))

        valid = bool(
            tracking_valid
            and is_pose_finite
            and np.all(np.isfinite(qt))
            and np.all(np.isfinite(qa))
            and ik_error_m < 0.15
        )
        self.sample_valid.append(valid)

    def save(self, path: str | Path) -> Path:
        out = Path(path)
        out.parent.mkdir(parents=True, exist_ok=True)
        n_j = len(self.joint_names)
        np.savez_compressed(
            out,
            joint_names=np.array(self.joint_names),
            task_label=np.array(self.task_label),
            camera_metadata=np.array(self.camera_metadata),
            timestamps=np.array(self.timestamps, dtype=np.float64),
            control_timestamps=np.array(self.control_timestamps, dtype=np.float64),
            human_pose_3d=np.stack(self.human_pose_3d) if self.human_pose_3d else np.empty((0, 33, 3), dtype=np.float32),
            pose_visibility=np.stack(self.pose_visibility) if self.pose_visibility else np.empty((0, 33), dtype=np.float32),
            left_hand_3d=np.stack(self.left_hand_3d) if self.left_hand_3d else np.empty((0, 21, 3), dtype=np.float32),
            right_hand_3d=np.stack(self.right_hand_3d) if self.right_hand_3d else np.empty((0, 21, 3), dtype=np.float32),
            q_target=np.stack(self.q_target) if self.q_target else np.empty((0, n_j), dtype=np.float32),
            q_filtered=np.stack(self.q_filtered) if self.q_filtered else np.empty((0, n_j), dtype=np.float32),
            q_ref=np.stack(self.q_filtered) if self.q_filtered else np.empty((0, n_j), dtype=np.float32),
            v_ref=np.stack(self.v_ref) if self.v_ref else np.empty((0, n_j), dtype=np.float32),
            q_actual=np.stack(self.q_actual) if self.q_actual else np.empty((0, n_j), dtype=np.float32),
            q_dot_actual=np.stack(self.q_dot_actual) if self.q_dot_actual else np.empty((0, n_j), dtype=np.float32),
            tracking_error_rad=np.stack(self.tracking_error_rad) if self.tracking_error_rad else np.empty((0, n_j), dtype=np.float32),
            joint_confidence=np.stack(self.joint_confidence) if self.joint_confidence else np.empty((0, n_j), dtype=np.float32),
            replan_event=np.array(self.replan_event, dtype=bool),
            rejected_target_event=np.array(self.rejected_target_event, dtype=bool),
            controller_saturation_ratio=np.array(self.controller_saturation_ratio, dtype=np.float32),
            grip_aperture=np.stack(self.grip_aperture) if self.grip_aperture else np.empty((0, 2), dtype=np.float32),
            finger_forces_n=np.stack(self.finger_forces_n) if self.finger_forces_n else np.empty((0, 10), dtype=np.float32),
            simulated_contact_forces_n=(
                np.stack(self.simulated_contact_forces_n) if self.simulated_contact_forces_n else np.empty((0, 2), dtype=np.float32)
            ),
            ik_error_m=np.array(self.ik_error_m, dtype=np.float32),
            occlusion_flag=np.array(self.occlusion_flag, dtype=bool),
            sample_valid=np.array(self.sample_valid, dtype=bool),
        )
        return out

    @staticmethod
    def validate_episode(path: str | Path) -> dict[str, object]:
        """Validates a recorded `.npz` episode file for synchronization, monotonicity, and valid sample ratio."""
        d = np.load(Path(path), allow_pickle=False)
        ts = d["timestamps"]
        q_act = d["q_actual"]
        n = len(ts)
        monotonic = bool(n <= 1 or np.all(np.diff(ts) >= -1e-9))
        valid_mask = d["sample_valid"] if "sample_valid" in d else np.ones(n, dtype=bool)
        return {
            "num_frames": n,
            "num_joints": int(q_act.shape[1]) if q_act.ndim == 2 else 0,
            "timestamps_monotonic": monotonic,
            "valid_sample_ratio": float(np.mean(valid_mask)) if n > 0 else 0.0,
            "has_hand_landmarks": "left_hand_3d" in d and "right_hand_3d" in d,
            "has_filtered_targets": "q_filtered" in d,
            "has_reference_velocity": "v_ref" in d,
        }


def save_trajectory_comparison_plot(npz_path: str | Path, output_png: str | Path) -> Path:
    """Generates a 4-panel visual comparison plot of:
    1. Raw IK target (`q_target`)
    2. Generated trajectory reference (`q_ref` / `q_filtered`)
    3. Actual simulated joint position (`q_actual`)
    Plus replan/rejection event markers and tracking RMSE annotations.
    """
    d = np.load(Path(npz_path), allow_pickle=False)
    ts = d["timestamps"]
    qt = d["q_target"]
    qf = d["q_ref"] if "q_ref" in d else (d["q_filtered"] if "q_filtered" in d else qt)
    qa = d["q_actual"]
    replans = d["replan_event"] if "replan_event" in d else np.zeros(len(ts), dtype=bool)
    rejects = d["rejected_target_event"] if "rejected_target_event" in d else np.zeros(len(ts), dtype=bool)
    names = [str(x) for x in d["joint_names"]]

    import cv2

    w, h = 1140, 740
    canvas = np.full((h, w, 3), (24, 26, 32), dtype=np.uint8)
    cv2.putText(
        canvas,
        "TRAJECTORY AUDIT: RAW IK TARGET vs GENERATED REFERENCE vs ACTUAL ROBOT JOINTS",
        (24, 34),
        cv2.FONT_HERSHEY_SIMPLEX,
        0.62,
        (235, 240, 250),
        2,
        cv2.LINE_AA,
    )

    # Legend
    cv2.line(canvas, (24, 54), (60, 54), (80, 150, 255), 2, cv2.LINE_AA)
    cv2.putText(canvas, "Raw IK Target (q_target)", (68, 59), cv2.FONT_HERSHEY_SIMPLEX, 0.44, (80, 150, 255), 1, cv2.LINE_AA)
    cv2.line(canvas, (285, 54), (321, 54), (255, 200, 60), 2, cv2.LINE_AA)
    cv2.putText(canvas, "Generated Trajectory Ref (q_ref)", (329, 59), cv2.FONT_HERSHEY_SIMPLEX, 0.44, (255, 200, 60), 1, cv2.LINE_AA)
    cv2.line(canvas, (600, 54), (636, 54), (90, 240, 130), 2, cv2.LINE_AA)
    cv2.putText(canvas, "Actual Simulated Joint (q_actual)", (644, 59), cv2.FONT_HERSHEY_SIMPLEX, 0.44, (90, 240, 130), 1, cv2.LINE_AA)
    cv2.putText(
        canvas,
        f"Replans: {int(np.sum(replans))} | Rejected Jumps: {int(np.sum(rejects))}",
        (915, 59),
        cv2.FONT_HERSHEY_SIMPLEX,
        0.42,
        (200, 210, 225),
        1,
        cv2.LINE_AA,
    )

    target_check = ["left_shoulder_pitch_joint", "left_elbow_joint", "right_shoulder_pitch_joint", "left_hand_index_0_joint"]
    plot_idxs = [names.index(jn) if jn in names else i for i, jn in enumerate(target_check)]

    n = len(ts)
    for row, j_idx in enumerate(plot_idxs):
        y0 = 80 + row * 156
        y1 = y0 + 132
        x0, x1 = 70, w - 30
        cv2.rectangle(canvas, (x0, y0), (x1, y1), (36, 40, 48), -1)
        cv2.rectangle(canvas, (x0, y0), (x1, y1), (70, 75, 88), 1)

        j_name = names[j_idx] if j_idx < len(names) else f"joint_{j_idx}"
        rmse_ref = float(np.sqrt(np.mean((qf[:, j_idx] - qa[:, j_idx]) ** 2))) if n > 0 else 0.0
        rmse_ik = float(np.sqrt(np.mean((qt[:, j_idx] - qa[:, j_idx]) ** 2))) if n > 0 else 0.0
        cv2.putText(
            canvas,
            f"{j_name}  (Ref->Actual RMSE: {rmse_ref:.4f} rad | RawIK->Actual RMSE: {rmse_ik:.4f} rad)",
            (x0 + 10, y0 + 20),
            cv2.FONT_HERSHEY_SIMPLEX,
            0.45,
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
                ys = (y1 - 10 - ((series - vmin) / (vmax - vmin)) * (y1 - y0 - 34)).astype(np.int32)
                return np.column_stack([xs, ys]).reshape(-1, 1, 2)

            cv2.polylines(canvas, [to_pts(qt[:, j_idx])], False, (80, 150, 255), 1, cv2.LINE_AA)
            cv2.polylines(canvas, [to_pts(qf[:, j_idx])], False, (255, 200, 60), 2, cv2.LINE_AA)
            cv2.polylines(canvas, [to_pts(qa[:, j_idx])], False, (90, 240, 130), 2, cv2.LINE_AA)

    out_p = Path(output_png)
    out_p.parent.mkdir(parents=True, exist_ok=True)
    cv2.imwrite(str(out_p), canvas)
    return out_p
