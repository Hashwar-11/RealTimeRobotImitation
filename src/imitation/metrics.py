"""Real-time telemetry, evaluation metrics, and force-aware dataset trajectory logging."""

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
    sim_render_ms: float
    total_ms: float
    ik_position_error_m: float
    joint_limit_warnings: list[str]
    mean_joint_jerk: float
    pose_detected: bool
    left_hand_detected: bool
    right_hand_detected: bool
    occlusion_warning: bool
    left_grip_pct: float = 0.0
    right_grip_pct: float = 0.0
    left_force_n: float = 0.0
    right_force_n: float = 0.0


class MetricsTracker:
    """Computes rolling FPS, stage latency, smoothness (jerk), feasibility rates, and grip force stats."""

    def __init__(self, window_size: int = 60) -> None:
        self._frame_times: deque[float] = deque(maxlen=window_size)
        self._latencies_ms: deque[float] = deque(maxlen=window_size)
        self._ik_errors_m: deque[float] = deque(maxlen=window_size)
        self._jerks: deque[float] = deque(maxlen=window_size)
        self._peak_force_n: float = 0.0
        self._total_frames: int = 0
        self._feasible_frames: int = 0
        self._occluded_frames: int = 0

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
        left_grip_ratio: float = 0.0,
        right_grip_ratio: float = 0.0,
        left_force_n: float = 0.0,
        right_force_n: float = 0.0,
    ) -> FrameMetrics:
        now = time.perf_counter()
        self._frame_times.append(now)
        if len(self._frame_times) >= 2:
            span = self._frame_times[-1] - self._frame_times[0]
            fps = (len(self._frame_times) - 1) / max(span, 1e-6)
        else:
            fps = 0.0

        total_ms = capture_ms + perception_ms + retarget_ms + sim_render_ms
        self._latencies_ms.append(total_ms)
        self._ik_errors_m.append(ik_position_error_m)
        self._peak_force_n = max(self._peak_force_n, float(left_force_n), float(right_force_n))

        mean_jerk = 0.0
        q_arr = np.asarray(q_actual, dtype=np.float64)
        if self._prev_q is not None and self._prev_t is not None:
            dt = max(timestamp - self._prev_t, 1e-4)
            v = (q_arr - self._prev_q) / dt
            if self._prev_v is not None:
                a = (v - self._prev_v) / dt
                if self._prev_a is not None:
                    j = (a - self._prev_a) / dt
                    mean_jerk = float(np.mean(np.abs(j)))
                self._prev_a = a
            self._prev_v = v
        self._prev_q = q_arr.copy()
        self._prev_t = timestamp
        self._jerks.append(mean_jerk)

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
            sim_render_ms=sim_render_ms,
            total_ms=total_ms,
            ik_position_error_m=ik_position_error_m,
            joint_limit_warnings=joint_limit_warnings,
            mean_joint_jerk=mean_jerk,
            pose_detected=pose_detected,
            left_hand_detected=left_hand_detected,
            right_hand_detected=right_hand_detected,
            occlusion_warning=occlusion_warning,
            left_grip_pct=float(left_grip_ratio) * 100.0,
            right_grip_pct=float(right_grip_ratio) * 100.0,
            left_force_n=float(left_force_n),
            right_force_n=float(right_force_n),
        )

    def summary(self) -> dict[str, float]:
        n = max(self._total_frames, 1)
        return {
            "total_frames": float(self._total_frames),
            "avg_latency_ms": float(np.mean(self._latencies_ms)) if self._latencies_ms else 0.0,
            "avg_ik_error_cm": (
                float(np.mean(self._ik_errors_m)) * 100.0 if self._ik_errors_m else 0.0
            ),
            "avg_jerk": float(np.mean(self._jerks)) if self._jerks else 0.0,
            "feasibility_pct": 100.0 * self._feasible_frames / n,
            "occlusion_pct": 100.0 * self._occluded_frames / n,
            "peak_grip_force_n": float(self._peak_force_n),
        }


@dataclass
class TrajectoryRecorder:
    """Records synchronized human-to-robot trajectories + 5-finger grip aperture & force (N) to `.npz`."""

    joint_names: list[str]
    timestamps: list[float] = field(default_factory=list)
    human_pose_3d: list[np.ndarray] = field(default_factory=list)
    q_target: list[np.ndarray] = field(default_factory=list)
    q_actual: list[np.ndarray] = field(default_factory=list)
    grip_aperture: list[np.ndarray] = field(default_factory=list)  # (2,) [left_grip_ratio, right_grip_ratio]
    finger_forces_n: list[np.ndarray] = field(default_factory=list)  # (10,) [5 left fingers, 5 right fingers] in N
    ik_error_m: list[float] = field(default_factory=list)
    occlusion_flag: list[bool] = field(default_factory=list)

    def append(
        self,
        timestamp: float,
        pose_3d: np.ndarray | None,
        q_target: np.ndarray,
        q_actual: np.ndarray,
        ik_error_m: float,
        occlusion_flag: bool,
        left_grip_ratio: float = 0.0,
        right_grip_ratio: float = 0.0,
        left_finger_forces_n: np.ndarray | None = None,
        right_finger_forces_n: np.ndarray | None = None,
    ) -> None:
        self.timestamps.append(float(timestamp))
        if pose_3d is None:
            self.human_pose_3d.append(np.full((33, 3), np.nan, dtype=np.float32))
        else:
            self.human_pose_3d.append(np.asarray(pose_3d, dtype=np.float32))
        self.q_target.append(np.asarray(q_target, dtype=np.float32))
        self.q_actual.append(np.asarray(q_actual, dtype=np.float32))
        self.grip_aperture.append(np.array([left_grip_ratio, right_grip_ratio], dtype=np.float32))
        lf = np.zeros(5, dtype=np.float32) if left_finger_forces_n is None else np.asarray(left_finger_forces_n, dtype=np.float32)
        rf = np.zeros(5, dtype=np.float32) if right_finger_forces_n is None else np.asarray(right_finger_forces_n, dtype=np.float32)
        self.finger_forces_n.append(np.concatenate([lf, rf]))
        self.ik_error_m.append(float(ik_error_m))
        self.occlusion_flag.append(bool(occlusion_flag))

    def save(self, path: str | Path) -> Path:
        out = Path(path)
        out.parent.mkdir(parents=True, exist_ok=True)
        np.savez_compressed(
            out,
            joint_names=np.array(self.joint_names),
            timestamps=np.array(self.timestamps, dtype=np.float64),
            human_pose_3d=np.stack(self.human_pose_3d) if self.human_pose_3d else np.empty((0, 33, 3)),
            q_target=np.stack(self.q_target) if self.q_target else np.empty((0, len(self.joint_names))),
            q_actual=np.stack(self.q_actual) if self.q_actual else np.empty((0, len(self.joint_names))),
            grip_aperture=np.stack(self.grip_aperture) if self.grip_aperture else np.empty((0, 2)),
            finger_forces_n=np.stack(self.finger_forces_n) if self.finger_forces_n else np.empty((0, 10)),
            ik_error_m=np.array(self.ik_error_m, dtype=np.float32),
            occlusion_flag=np.array(self.occlusion_flag, dtype=bool),
        )
        return out
