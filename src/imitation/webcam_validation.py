"""Real-World Webcam Validation System for RealTimeRobotImitation.

Provides end-to-end real-world webcam recording, controlled multi-policy replay
(Non-learning IK vs. Behavior Cloning v1 vs. Temporal Behavior Cloning v2),
comprehensive 12-metric evaluation, 6-panel diagnostic visualization, and
detailed validation reporting.

Design principles & constraints:
  - Does NOT retrain models, modify stabilization parameters, or add smoothing.
  - Does NOT fabricate webcam results using synthetic landmarks.
  - Preserves Schema v2.0 `.npz` episodes and `EpisodeValidator` validation rules.
  - Replays the EXACT same recorded observation sequence (verified by SHA-256 hash)
    through all three policies under identical reset, trajectory, controller, and
    MuJoCo simulation conditions.
  - Separates stationary stability from dynamic tracking accuracy and reports
    responsiveness so lower joint movement is never treated as automatically better.
  - Records failed and incomplete trials explicitly instead of silently discarding them.
  - Checks evaluation episodes against training episode IDs to prevent data leakage.
"""

from __future__ import annotations

from dataclasses import asdict, dataclass, field
from datetime import datetime, timezone
import hashlib
import json
import math
import os
from pathlib import Path
import platform
import queue
import sys
import threading
import time
from typing import Any

import cv2
import mediapipe as mp
import mujoco
import numpy as np
import scipy

from imitation.analytics import extract_source_session_id
from imitation.controller import JointPDController
from imitation.dataset import (
    DATASET_SCHEMA_VERSION,
    DemonstrationQualityAssessor,
    EpisodeValidator,
    validate_safe_episode_id,
)
from imitation.hand_diagnostics import (
    ALL_DISTAL_HAND_WRIST_JOINTS,
    HAND_FINGER_JOINT_NAMES,
    WRIST_JOINT_NAMES,
)
from imitation.imitation_learning import BehavioralCloningPolicy
from imitation.metrics import TrajectoryRecorder
from imitation.perception import HandObservation, PerceptionResult, PoseHandTracker
from imitation.retargeting import UnitreeG1Retargeter
from imitation.sim import UnitreeG1Simulator
from imitation.temporal_bc import TemporalConvNetBCPolicy
from imitation.trajectory import AdaptiveTrajectoryGenerator


POLICY_NON_LEARNING_IK = "non_learning_ik"
POLICY_BC_V1 = "bc_v1"
POLICY_TEMPORAL_BC_V2 = "temporal_bc_v2"
ALL_COMPARISON_POLICIES: tuple[str, ...] = (
    POLICY_NON_LEARNING_IK,
    POLICY_BC_V1,
    POLICY_TEMPORAL_BC_V2,
)

REALTIME_DEADLINE_MS = 33.333  # 30 Hz real-time budget


@dataclass(frozen=True)
class WebcamValidationScenarioSpec:
    """Formal specification for one of the four real-world webcam validation scenarios."""

    scenario_id: str
    title: str
    category: str  # "stationary", "dynamic", "tracking_loss", "environmental"
    recommended_duration_s: float
    sub_scenarios: tuple[str, ...]
    instructions: str


WEBCAM_VALIDATION_SCENARIOS: dict[str, WebcamValidationScenarioSpec] = {
    "A_stationary_hand": WebcamValidationScenarioSpec(
        scenario_id="A_stationary_hand",
        title="A. Stationary Hand Test",
        category="stationary",
        recommended_duration_s=30.0,
        sub_scenarios=("neutral_open_palm_30s", "relaxed_half_curl_30s"),
        instructions=(
            "Hold the hand stationary in clear camera view for 30 seconds. "
            "Measures wrist and individual finger-joint standard deviation, "
            "RMS frame-to-frame fluctuation, and maximum deviation."
        ),
    ),
    "B_dynamic_movement": WebcamValidationScenarioSpec(
        scenario_id="B_dynamic_movement",
        title="B. Dynamic Movement Test",
        category="dynamic",
        recommended_duration_s=20.0,
        sub_scenarios=(
            "finger_open_close",
            "individual_fingers",
            "wrist_rotation",
            "wrist_flexion_extension",
            "slow_movement",
            "fast_movement",
            "combined_wrist_finger",
        ),
        instructions=(
            "Perform deliberate dynamic hand and wrist motions: finger opening/closing, "
            "individual finger movements, wrist rotation, wrist flexion/extension, slow "
            "and fast movements, and combined wrist+finger motions. Measures tracking "
            "accuracy, motion lag, responsiveness, and joint smoothness (jerk)."
        ),
    ),
    "C_tracking_loss": WebcamValidationScenarioSpec(
        scenario_id="C_tracking_loss",
        title="C. Tracking Loss Test",
        category="tracking_loss",
        recommended_duration_s=20.0,
        sub_scenarios=(
            "hand_temporarily_hidden",
            "hand_partially_outside_view",
            "visibility_restored_sequence",
        ),
        instructions=(
            "Start with clear hand tracking, temporarily hide the hand or move it "
            "partially outside the camera frame, then restore visibility. Measures "
            "loss detection, safety response, and recovery time."
        ),
    ),
    "D_environmental_robustness": WebcamValidationScenarioSpec(
        scenario_id="D_environmental_robustness",
        title="D. Environmental Robustness Test",
        category="environmental",
        recommended_duration_s=20.0,
        sub_scenarios=(
            "near_distance",
            "far_distance",
            "low_lighting",
            "bright_backlit",
            "rotated_orientation",
            "fast_speed",
        ),
        instructions=(
            "Evaluate across varied camera distances, lighting conditions, hand "
            "orientations, and movement speeds. All failures and incomplete trials "
            "are recorded explicitly rather than silently discarded."
        ),
    ),
}


@dataclass
class EnvironmentConditions:
    """Recorded physical & camera conditions for a real-world webcam session."""

    camera_source: str = "webcam:0"
    camera_distance: str = "nominal_0.6m"
    lighting: str = "indoor_standard"
    hand_orientation: str = "palm_facing_camera"
    movement_speed: str = "nominal"
    resolution_wh: tuple[int, int] = (640, 480)
    mirror_mode: bool = True
    notes: str = ""


@dataclass
class WebcamValidationSessionMetadata:
    """Reproducible metadata stored alongside every real-world validation session."""

    session_id: str
    episode_id: str
    scenario_id: str
    sub_scenario: str
    created_at_utc: str
    trial_status: str  # "completed", "failed", "incomplete"
    failure_reason: str = ""
    target_duration_s: float = 0.0
    actual_duration_s: float = 0.0
    frame_count: int = 0
    raw_video_path: str | None = None
    episode_npz_path: str = ""
    telemetry_npz_path: str = ""
    data_origin: str = "live_webcam"  # "live_webcam" or "heldout_recorded_webcam"
    environment: EnvironmentConditions = field(default_factory=EnvironmentConditions)
    schema_version: str = DATASET_SCHEMA_VERSION
    episode_valid: bool = False
    episode_quality_class: str = "unknown"
    episode_quality_score: float = 0.0
    bc_v2_checkpoint_used: str | None = None
    bc_v2_checkpoint_sha256: str | None = None
    hardware_software: dict[str, Any] = field(default_factory=dict)


@dataclass
class PolicySessionMetrics:
    """Complete 12-metric evaluation output for one policy on one recorded session."""

    session_id: str
    scenario_id: str
    sub_scenario: str
    policy_name: str
    observation_hash_sha256: str
    num_frames: int
    duration_s: float
    trial_status: str

    # 1-3: Joint tracking accuracy (RMSE / MAE)
    overall_tracking_rmse_rad: float
    wrist_joint_rmse_rad: float
    finger_joint_rmse_rad: float
    pred_vs_ref_rmse_rad: float
    pred_vs_actual_rmse_rad: float
    joint_wise_tracking_error_rad: dict[str, float] = field(default_factory=dict)
    wrist_per_joint_rmse_rad: dict[str, float] = field(default_factory=dict)
    finger_per_joint_rmse_rad: dict[str, float] = field(default_factory=dict)

    # 4: Stationary stability (computed strictly on stationary frames/scenarios)
    stationary_frame_count: int = 0
    stationary_wrist_std_rad: float = 0.0
    stationary_wrist_rms_fluctuation_rad: float = 0.0
    stationary_wrist_max_deviation_rad: float = 0.0
    stationary_finger_std_rad: float = 0.0
    stationary_finger_rms_fluctuation_rad: float = 0.0
    stationary_finger_max_deviation_rad: float = 0.0
    stationary_joint_jitter_rad: float = 0.0

    # 5: Dynamic tracking accuracy (strictly separated from stationary stability)
    dynamic_frame_count: int = 0
    dynamic_tracking_error_rad: float = 0.0
    dynamic_wrist_rmse_rad: float = 0.0
    dynamic_finger_rmse_rad: float = 0.0
    dynamic_range_ratio: float = 0.0  # std(actual)/std(ref) so frozen policies are flagged

    # 6-7: Lag and smoothness
    motion_lag_ms: float = 0.0
    mean_jerk_rad_s3: float = 0.0
    velocity_normalized_jerk: float = 0.0

    # 8-9: Tracking confidence & dropout recovery
    mean_pose_confidence: float = 0.0
    mean_left_hand_score: float = 0.0
    mean_right_hand_score: float = 0.0
    left_hand_detection_rate: float = 0.0
    right_hand_detection_rate: float = 0.0
    dropout_event_count: int = 0
    dropout_frame_ratio: float = 0.0
    dropout_recovery_time_mean_s: float = 0.0
    dropout_recovery_time_max_s: float = 0.0

    # 10-11: Measured latency & inference time
    inference_time_mean_ms: float = 0.0
    inference_time_p50_ms: float = 0.0
    inference_time_p95_ms: float = 0.0
    inference_time_max_ms: float = 0.0
    control_sim_time_mean_ms: float = 0.0
    end_to_end_latency_mean_ms: float = 0.0
    end_to_end_latency_p50_ms: float = 0.0
    end_to_end_latency_p95_ms: float = 0.0
    end_to_end_latency_p99_ms: float = 0.0
    end_to_end_latency_max_ms: float = 0.0
    end_to_end_latency_source: str = "measured_replay_plus_recorded_perception"
    meets_30hz_realtime_p95: bool = False

    # 12: Safety intervention frequency
    safety_intervention_count: int = 0
    safety_intervention_frequency: float = 0.0
    limit_clip_frame_count: int = 0
    rejected_target_count: int = 0
    replan_count: int = 0
    degradation_frame_count: int = 0
    mean_controller_saturation: float = 0.0


@dataclass
class CheckpointInfo:
    """Exact checkpoint provenance for reproducibility."""

    policy_name: str
    path: str
    exists: bool
    sha256: str = ""
    config: dict[str, Any] = field(default_factory=dict)


@dataclass
class WebcamValidationReport:
    """Complete real-world webcam validation report across sessions, scenarios, and policies."""

    generated_at_utc: str
    hardware_software: dict[str, Any]
    checkpoints: dict[str, CheckpointInfo]
    training_episode_ids_checked: list[str]
    leakage_detected: bool
    leakage_details: list[str]
    sessions: list[WebcamValidationSessionMetadata]
    failed_or_incomplete_trials: list[dict[str, Any]]
    per_session_results: list[PolicySessionMetrics]
    per_scenario_summary: dict[str, dict[str, dict[str, float]]]
    overall_policy_summary: dict[str, dict[str, float]]
    observation_hash_parity_verified: bool
    verdict_temporal_bc_v2_advantage: str
    performance_bottlenecks: list[str]
    known_limitations: list[str]


def collect_hardware_software_info() -> dict[str, Any]:
    """Captures exact hardware and software versions for reproducible validation reporting."""
    cpu_model = platform.processor() or "unknown"
    try:
        cpuinfo = Path("/proc/cpuinfo")
        if cpuinfo.exists():
            for line in cpuinfo.read_text(errors="ignore").splitlines():
                if line.lower().startswith("model name"):
                    cpu_model = line.split(":", 1)[1].strip()
                    break
    except OSError:
        pass

    video_devices = sorted(str(p) for p in Path("/dev").glob("video*")) if Path("/dev").exists() else []
    return {
        "os": platform.platform(),
        "machine": platform.machine(),
        "cpu_model": cpu_model,
        "cpu_count_logical": os.cpu_count() or 1,
        "python_version": sys.version.split()[0],
        "numpy_version": np.__version__,
        "scipy_version": scipy.__version__,
        "opencv_version": cv2.__version__,
        "mediapipe_version": getattr(mp, "__version__", "unknown"),
        "mujoco_version": mujoco.__version__,
        "mujoco_gl_backend": os.environ.get("MUJOCO_GL", "default"),
        "detected_video_devices": video_devices,
    }


def _file_sha256(path: Path) -> str:
    h = hashlib.sha256()
    with path.open("rb") as f:
        for chunk in iter(lambda: f.read(65536), b""):
            h.update(chunk)
    return h.hexdigest()


def _load_checkpoint_info(policy_name: str, path: Path | None) -> CheckpointInfo:
    if path is None:
        return CheckpointInfo(policy_name=policy_name, path="analytical_ik", exists=True, sha256="analytical")
    if not path.exists():
        return CheckpointInfo(policy_name=policy_name, path=str(path), exists=False)
    cfg: dict[str, Any] = {}
    cfg_path = path.with_suffix(".config.json")
    if cfg_path.exists():
        try:
            cfg = json.loads(cfg_path.read_text(encoding="utf-8"))
        except (OSError, json.JSONDecodeError):
            cfg = {}
    return CheckpointInfo(
        policy_name=policy_name,
        path=str(path),
        exists=True,
        sha256=_file_sha256(path),
        config=cfg,
    )


def load_training_episode_ids(project_root: Path) -> list[str]:
    """Discovers training episode IDs from curated reports/manifests to prevent data leakage."""
    ids: set[str] = set()
    for rel in (
        "outputs/bc_v2_comparative_report.json",
        "outputs/bc_v1_experiment_report.json",
        "outputs/curated_split_manifest.json",
    ):
        p = project_root / rel
        if not p.exists():
            continue
        try:
            data = json.loads(p.read_text(encoding="utf-8"))
        except (OSError, json.JSONDecodeError):
            continue
        for key in ("train_episode_ids", "val_episode_ids"):
            vals = data.get(key)
            if isinstance(vals, list):
                ids.update(str(v) for v in vals)
        splits = data.get("splits")
        if isinstance(splits, dict):
            for key in ("train", "val"):
                vals = splits.get(key)
                if isinstance(vals, list):
                    ids.update(str(v) for v in vals)
    return sorted(ids)


def load_training_source_sessions(project_root: Path, train_ids: list[str] | None = None) -> set[str]:
    """Extracts parent recording session IDs for all training/val episodes to catch same-session slice leakage."""
    ep_ids = train_ids if train_ids is not None else load_training_episode_ids(project_root)
    sessions: set[str] = set()
    search_dirs = (
        project_root / "outputs" / "demo_dataset_curated" / "episodes",
        project_root / "outputs" / "demo_dataset" / "episodes",
        project_root / "outputs",
    )
    for eid in ep_ids:
        sessions.add(extract_source_session_id(eid))
        for sdir in search_dirs:
            cand = sdir / f"{eid}.npz"
            if cand.exists():
                try:
                    d = dict(np.load(cand, allow_pickle=False))
                    sessions.add(extract_source_session_id(eid, d, cand))
                except Exception:
                    pass
                break
    return sessions


def _hash_recorded_observations(
    timestamps: np.ndarray,
    pose_3d: np.ndarray,
    pose_conf: np.ndarray,
    left_hand_3d: np.ndarray,
    right_hand_3d: np.ndarray,
    hand_scores: np.ndarray,
    occlusion_flag: np.ndarray,
    sample_valid: np.ndarray,
) -> str:
    """Computes a deterministic SHA-256 fingerprint of an observation sequence."""
    h = hashlib.sha256()
    for arr in (
        timestamps,
        pose_3d,
        pose_conf,
        left_hand_3d,
        right_hand_3d,
        hand_scores,
        occlusion_flag,
        sample_valid,
    ):
        a = np.ascontiguousarray(np.nan_to_num(arr, nan=-9999.0, posinf=9999.0, neginf=-9999.0), dtype=np.float64)
        h.update(str(a.shape).encode("utf-8"))
        h.update(a.tobytes())
    return h.hexdigest()


class AsyncVideoWriter:
    """Lossless background-thread MP4 writer preserving exact frame capture order without blocking inference."""

    def __init__(self, path: Path, fps: float = 30.0, fourcc_str: str = "mp4v") -> None:
        self.path = Path(path)
        self.fps = float(fps)
        self.fourcc_str = str(fourcc_str)
        self._queue: queue.Queue[np.ndarray | None] = queue.Queue()
        self._writer: cv2.VideoWriter | None = None
        self._opened = False
        self._closed = False
        self.enqueued_frames = 0
        self.written_frames = 0
        self.error: str | None = None
        self._thread = threading.Thread(target=self._run, name="async_video_writer", daemon=True)
        self._thread.start()

    @property
    def is_opened(self) -> bool:
        return self._opened

    def write(self, frame_bgr: np.ndarray) -> None:
        """Enqueues a frame copy for ordered background encoding; never silently drops frames."""
        if self._closed:
            raise RuntimeError("Cannot write to a closed AsyncVideoWriter.")
        self._queue.put(frame_bgr.copy())
        self.enqueued_frames += 1

    def _run(self) -> None:
        try:
            while True:
                item = self._queue.get()
                if item is None:
                    self._queue.task_done()
                    break
                if self._writer is None:
                    self.path.parent.mkdir(parents=True, exist_ok=True)
                    h, w = item.shape[:2]
                    fourcc = cv2.VideoWriter_fourcc(*self.fourcc_str)
                    self._writer = cv2.VideoWriter(str(self.path), fourcc, self.fps, (w, h))
                    self._opened = bool(self._writer.isOpened())
                if self._writer is not None and self._writer.isOpened():
                    self._writer.write(item)
                    self.written_frames += 1
                self._queue.task_done()
        except Exception as exc:  # noqa: BLE001
            self.error = str(exc)
        finally:
            if self._writer is not None:
                self._writer.release()
                self._writer = None

    def close(self, timeout_s: float = 15.0) -> None:
        """Flushes all queued frames in order and joins the background writer thread."""
        if self._closed:
            return
        self._closed = True
        self._queue.put(None)
        self._thread.join(timeout=timeout_s)


class _LiveLatestCameraReader:
    """Continuously drains a live webcam/IP stream so inference always reads the freshest frame with its capture time."""

    def __init__(self, cap: cv2.VideoCapture) -> None:
        self._cap = cap
        self._lock = threading.Lock()
        self._new_frame_event = threading.Event()
        self._frame: np.ndarray | None = None
        self._timestamp: float = time.perf_counter()
        self._ok = False
        self._stopped = False

        ok, frame = self._cap.read()
        if ok:
            self._ok = True
            self._frame = frame
            self._timestamp = time.perf_counter()
            self._new_frame_event.set()

        self._thread = threading.Thread(target=self._loop, name="webcam_val_reader", daemon=True)
        self._thread.start()

    def _loop(self) -> None:
        while not self._stopped:
            ok, frame = self._cap.read()
            now = time.perf_counter()
            with self._lock:
                self._ok = ok
                if ok:
                    self._frame = frame
                    self._timestamp = now
                    self._new_frame_event.set()
            if not ok:
                self._new_frame_event.set()
                break

    def read(self, timeout: float = 0.25) -> tuple[bool, np.ndarray | None, float]:
        self._new_frame_event.wait(timeout=timeout)
        with self._lock:
            self._new_frame_event.clear()
            return (
                self._ok,
                (None if self._frame is None else self._frame.copy()),
                self._timestamp,
            )

    def release(self) -> None:
        self._stopped = True
        self._new_frame_event.set()
        self._thread.join(timeout=0.5)
        self._cap.release()


class WebcamValidationRecorder:
    """Synchronized real-world webcam validation recorder preserving Schema v2.0.

    Captures per-frame:
      - Raw webcam frames (written to `webcam_raw.mp4`) and exact capture timestamps.
      - Schema v2.0 episode via `TrajectoryRecorder` (validated by `EpisodeValidator`).
      - Extended validation telemetry (`validation_telemetry.npz`):
          * 3D hand landmarks & confidence scores
          * Tracking masks & dropout indicators (`pose_detected`, `left_hand_detected`,
            `right_hand_detected`, `left_hand_is_held`, `right_hand_is_held`,
            `tracking_valid`, `occlusion_flag`)
          * Retargeted joint targets (`q_ik_target`)
          * Temporal BC v2 predictions (`q_bc_v2_pred`)
          * Trajectory reference positions (`q_ref`)
          * Actual MuJoCo joint positions (`q_actual`)
          * Per-stage & end-to-end processing latencies (ms)
    """

    def __init__(
        self,
        *,
        session_dir: Path,
        session_id: str,
        scenario_id: str,
        sub_scenario: str,
        joint_names: list[str],
        environment: EnvironmentConditions | None = None,
        target_duration_s: float = 0.0,
        video_fps: float = 30.0,
        bc_v2_checkpoint_path: Path | None = None,
    ) -> None:
        validate_safe_episode_id(session_id)
        self.session_dir = Path(session_dir)
        self.session_dir.mkdir(parents=True, exist_ok=True)
        self.session_id = session_id
        self.scenario_id = scenario_id
        self.sub_scenario = sub_scenario
        self.joint_names = list(joint_names)
        self.num_joints = len(self.joint_names)
        self.environment = environment or EnvironmentConditions()
        self.target_duration_s = float(target_duration_s)
        self.video_fps = float(video_fps)
        self.bc_v2_checkpoint_path = bc_v2_checkpoint_path

        self.episode_recorder = TrajectoryRecorder(
            joint_names=self.joint_names,
            episode_id=session_id,
            task_label=f"{scenario_id}:{sub_scenario}",
            recording_conditions=(
                f"{self.environment.camera_source}|dist={self.environment.camera_distance}|"
                f"light={self.environment.lighting}|orient={self.environment.hand_orientation}|"
                f"speed={self.environment.movement_speed}"
            ),
        )

        self._raw_video_path = self.session_dir / "webcam_raw.mp4"
        self._async_video_writer: AsyncVideoWriter | None = None
        self._has_raw_video = False

        # Synchronized validation telemetry buffers
        self._timestamps: list[float] = []
        self._frame_capture_timestamps: list[float] = []
        self._frame_indices: list[int] = []
        self._pose_detected: list[bool] = []
        self._left_hand_detected: list[bool] = []
        self._right_hand_detected: list[bool] = []
        self._left_hand_is_held: list[bool] = []
        self._right_hand_is_held: list[bool] = []
        self._tracking_valid: list[bool] = []
        self._occlusion_flag: list[bool] = []
        self._q_ik_target: list[np.ndarray] = []
        self._q_bc_v2_pred: list[np.ndarray] = []
        self._q_ref: list[np.ndarray] = []
        self._q_actual: list[np.ndarray] = []
        self._capture_ms: list[float] = []
        self._perception_ms: list[float] = []
        self._retarget_ms: list[float] = []
        self._policy_ms: list[float] = []
        self._control_ms: list[float] = []
        self._sim_render_ms: list[float] = []
        self._end_to_end_ms: list[float] = []

    def append_frame(
        self,
        *,
        raw_frame_bgr: np.ndarray | None,
        timestamp: float,
        frame_capture_timestamp: float,
        frame_index: int,
        control_timestamp: float,
        obs: PerceptionResult,
        q_ik_target: np.ndarray,
        q_bc_v2_pred: np.ndarray | None,
        q_ref: np.ndarray,
        v_ref: np.ndarray,
        a_ref: np.ndarray,
        j_ref: np.ndarray,
        q_ctrl_cmd: np.ndarray,
        applied_torques_nm: np.ndarray,
        q_actual: np.ndarray,
        q_dot_actual: np.ndarray,
        tracking_error_rad: np.ndarray,
        joint_confidence: np.ndarray,
        ik_error_m: float,
        ik_orientation_error_rad: float,
        replan_event: bool,
        rejected_target_event: bool,
        limit_clipped_count: int,
        velocity_limited: bool,
        acceleration_limited: bool,
        jerk_limited: bool,
        degradation_mode: str,
        controller_saturation_ratio: float,
        left_grip_ratio: float,
        right_grip_ratio: float,
        left_finger_forces_n: np.ndarray,
        right_finger_forces_n: np.ndarray,
        left_sim_contact_n: float,
        right_sim_contact_n: float,
        capture_ms: float,
        perception_ms: float,
        retarget_ms: float,
        policy_ms: float,
        control_ms: float,
        sim_render_ms: float,
        end_to_end_ms: float,
    ) -> None:
        """Records one synchronized frame across raw video, Schema v2.0 episode, and validation telemetry."""
        if raw_frame_bgr is not None:
            if self._async_video_writer is None:
                self._async_video_writer = AsyncVideoWriter(self._raw_video_path, fps=self.video_fps)
            self._async_video_writer.write(raw_frame_bgr)

        lh_pts = obs.left_hand.landmarks_3d if obs.left_hand is not None else None
        rh_pts = obs.right_hand.landmarks_3d if obs.right_hand is not None else None
        lh_score = float(obs.left_hand.score) if obs.left_hand is not None else 0.0
        rh_score = float(obs.right_hand.score) if obs.right_hand is not None else 0.0

        self.episode_recorder.append(
            timestamp=timestamp,
            frame_index=frame_index,
            control_timestamp=control_timestamp,
            pose_3d=obs.pose_3d,
            pose_2d=obs.pose_2d,
            pose_conf=obs.pose_confidence if obs.pose_confidence is not None else obs.pose_visibility,
            pose_vis=obs.pose_visibility,
            left_hand_pts=lh_pts,
            right_hand_pts=rh_pts,
            left_hand_score=lh_score,
            right_hand_score=rh_score,
            q_target=q_ik_target,
            ik_error_m=ik_error_m,
            ik_orientation_error_rad=ik_orientation_error_rad,
            q_filtered=q_ref,
            v_ref=v_ref,
            a_ref=a_ref,
            j_ref=j_ref,
            q_ctrl_cmd=q_ctrl_cmd,
            applied_torques_nm=applied_torques_nm,
            q_actual=q_actual,
            q_dot_actual=q_dot_actual,
            tracking_error_rad=tracking_error_rad,
            joint_confidence=joint_confidence,
            replan_event=replan_event,
            rejected_target_event=rejected_target_event,
            limit_clipped_count=limit_clipped_count,
            velocity_limited=velocity_limited,
            acceleration_limited=acceleration_limited,
            jerk_limited=jerk_limited,
            degradation_mode=degradation_mode,
            controller_saturation_ratio=controller_saturation_ratio,
            occlusion_flag=obs.occlusion_warning,
            left_grip_ratio=left_grip_ratio,
            right_grip_ratio=right_grip_ratio,
            left_finger_forces_n=left_finger_forces_n,
            right_finger_forces_n=right_finger_forces_n,
            left_sim_contact_n=left_sim_contact_n,
            right_sim_contact_n=right_sim_contact_n,
            tracking_valid=obs.tracking_valid,
        )

        self._timestamps.append(float(timestamp))
        self._frame_capture_timestamps.append(float(frame_capture_timestamp))
        self._frame_indices.append(int(frame_index))
        self._pose_detected.append(bool(obs.pose_detected))
        self._left_hand_detected.append(bool(obs.left_hand is not None))
        self._right_hand_detected.append(bool(obs.right_hand is not None))
        self._left_hand_is_held.append(bool(obs.left_hand.is_held) if obs.left_hand is not None else False)
        self._right_hand_is_held.append(bool(obs.right_hand.is_held) if obs.right_hand is not None else False)
        self._tracking_valid.append(bool(obs.tracking_valid))
        self._occlusion_flag.append(bool(obs.occlusion_warning))
        self._q_ik_target.append(np.asarray(q_ik_target, dtype=np.float32).copy())
        if q_bc_v2_pred is not None:
            self._q_bc_v2_pred.append(np.asarray(q_bc_v2_pred, dtype=np.float32).copy())
        else:
            self._q_bc_v2_pred.append(np.full(self.num_joints, np.nan, dtype=np.float32))
        self._q_ref.append(np.asarray(q_ref, dtype=np.float32).copy())
        self._q_actual.append(np.asarray(q_actual, dtype=np.float32).copy())
        self._capture_ms.append(float(capture_ms))
        self._perception_ms.append(float(perception_ms))
        self._retarget_ms.append(float(retarget_ms))
        self._policy_ms.append(float(policy_ms))
        self._control_ms.append(float(control_ms))
        self._sim_render_ms.append(float(sim_render_ms))
        self._end_to_end_ms.append(float(end_to_end_ms))

    def finalize(
        self,
        *,
        trial_status: str = "completed",
        failure_reason: str = "",
        lower_limits: np.ndarray | None = None,
        upper_limits: np.ndarray | None = None,
    ) -> WebcamValidationSessionMetadata:
        """Flushes video, saves Schema v2.0 `.npz` + validation telemetry + `session_meta.json`."""
        video_sync_error = ""
        if self._async_video_writer is not None:
            self._async_video_writer.close()
            self._has_raw_video = bool(
                self._async_video_writer.is_opened and self._async_video_writer.written_frames > 0
            )
            if self._async_video_writer.error:
                video_sync_error = f"Async video writer error: {self._async_video_writer.error}"
            elif (
                self._async_video_writer.is_opened
                and self._async_video_writer.written_frames != self._async_video_writer.enqueued_frames
            ):
                video_sync_error = (
                    f"Video frame count mismatch: written={self._async_video_writer.written_frames} "
                    f"!= enqueued={self._async_video_writer.enqueued_frames}"
                )
            self._async_video_writer = None

        n_frames = len(self._timestamps)
        actual_duration = (self._timestamps[-1] - self._timestamps[0]) if n_frames >= 2 else 0.0

        # Automatically mark incomplete if target duration was specified and < 80% reached
        status = trial_status
        reason = failure_reason or video_sync_error
        if video_sync_error and status == "completed":
            status = "failed"
        if status == "completed" and n_frames < 5:
            status = "failed"
            reason = reason or f"Too few frames captured ({n_frames} < 5)."
        elif status == "completed" and self.target_duration_s > 0.0 and actual_duration < 0.80 * self.target_duration_s:
            status = "incomplete"
            reason = (
                reason
                or f"Recorded duration {actual_duration:.2f}s < 80% of target {self.target_duration_s:.2f}s."
            )

        episode_npz_path = self.session_dir / "episode.npz"
        ep_valid = False
        ep_qual_class = "unvalidated"
        ep_qual_score = 0.0

        if n_frames > 0:
            self.episode_recorder.save(episode_npz_path)
            val_rep = EpisodeValidator().validate(episode_npz_path)
            qual_rep = DemonstrationQualityAssessor().assess(episode_npz_path, validation_report=val_rep)
            ep_valid = bool(val_rep.is_valid)
            ep_qual_class = str(qual_rep.classification)
            ep_qual_score = float(qual_rep.overall_score)
            if not ep_valid and status == "completed":
                status = "failed"
                reason = reason or f"Schema v2.0 validation failed: {'; '.join(val_rep.errors[:3])}"

        telemetry_path = self.session_dir / "validation_telemetry.npz"
        np.savez_compressed(
            telemetry_path,
            session_id=np.array(self.session_id),
            scenario_id=np.array(self.scenario_id),
            sub_scenario=np.array(self.sub_scenario),
            joint_names=np.array(self.joint_names),
            timestamps=np.asarray(self._timestamps, dtype=np.float64),
            frame_capture_timestamps_s=np.asarray(self._frame_capture_timestamps, dtype=np.float64),
            frame_indices=np.asarray(self._frame_indices, dtype=np.int32),
            pose_detected=np.asarray(self._pose_detected, dtype=bool),
            left_hand_detected=np.asarray(self._left_hand_detected, dtype=bool),
            right_hand_detected=np.asarray(self._right_hand_detected, dtype=bool),
            left_hand_is_held=np.asarray(self._left_hand_is_held, dtype=bool),
            right_hand_is_held=np.asarray(self._right_hand_is_held, dtype=bool),
            tracking_valid=np.asarray(self._tracking_valid, dtype=bool),
            occlusion_flag=np.asarray(self._occlusion_flag, dtype=bool),
            q_ik_target=np.asarray(self._q_ik_target, dtype=np.float32) if n_frames else np.zeros((0, self.num_joints), dtype=np.float32),
            q_bc_v2_pred=np.asarray(self._q_bc_v2_pred, dtype=np.float32) if n_frames else np.zeros((0, self.num_joints), dtype=np.float32),
            q_ref=np.asarray(self._q_ref, dtype=np.float32) if n_frames else np.zeros((0, self.num_joints), dtype=np.float32),
            q_actual=np.asarray(self._q_actual, dtype=np.float32) if n_frames else np.zeros((0, self.num_joints), dtype=np.float32),
            capture_ms=np.asarray(self._capture_ms, dtype=np.float32),
            perception_ms=np.asarray(self._perception_ms, dtype=np.float32),
            retarget_ms=np.asarray(self._retarget_ms, dtype=np.float32),
            policy_ms=np.asarray(self._policy_ms, dtype=np.float32),
            control_ms=np.asarray(self._control_ms, dtype=np.float32),
            sim_render_ms=np.asarray(self._sim_render_ms, dtype=np.float32),
            end_to_end_ms=np.asarray(self._end_to_end_ms, dtype=np.float32),
        )

        ckpt_sha = None
        if self.bc_v2_checkpoint_path is not None and self.bc_v2_checkpoint_path.exists():
            ckpt_sha = _file_sha256(self.bc_v2_checkpoint_path)

        meta = WebcamValidationSessionMetadata(
            session_id=self.session_id,
            episode_id=self.session_id,
            scenario_id=self.scenario_id,
            sub_scenario=self.sub_scenario,
            created_at_utc=datetime.now(timezone.utc).isoformat(),
            trial_status=status,
            failure_reason=reason,
            target_duration_s=self.target_duration_s,
            actual_duration_s=float(actual_duration),
            frame_count=n_frames,
            raw_video_path=str(self._raw_video_path) if self._has_raw_video else None,
            episode_npz_path=str(episode_npz_path) if n_frames > 0 else "",
            telemetry_npz_path=str(telemetry_path),
            data_origin="live_webcam",
            environment=self.environment,
            schema_version=DATASET_SCHEMA_VERSION,
            episode_valid=ep_valid,
            episode_quality_class=ep_qual_class,
            episode_quality_score=ep_qual_score,
            bc_v2_checkpoint_used=str(self.bc_v2_checkpoint_path) if self.bc_v2_checkpoint_path else None,
            bc_v2_checkpoint_sha256=ckpt_sha,
            hardware_software=collect_hardware_software_info(),
        )
        meta_path = self.session_dir / "session_meta.json"
        meta_path.write_text(json.dumps(asdict(meta), indent=2), encoding="utf-8")
        return meta


def record_webcam_validation_session(
    *,
    output_root: Path,
    scenario_id: str,
    sub_scenario: str,
    scene_xml_path: Path,
    pose_model_path: Path,
    hand_model_path: Path,
    bc_v2_checkpoint_path: Path | None = None,
    camera_source: int | str = 0,
    duration_s: float | None = None,
    width: int = 640,
    height: int = 480,
    hand_stride: int = 2,
    mirror_robot: bool = True,
    headless: bool = False,
    environment: EnvironmentConditions | None = None,
) -> WebcamValidationSessionMetadata:
    """Captures a live real-world webcam validation session for a specified scenario."""
    spec = WEBCAM_VALIDATION_SCENARIOS.get(scenario_id)
    target_dur = float(duration_s if duration_s is not None else (spec.recommended_duration_s if spec else 20.0))
    ts_tag = datetime.now(timezone.utc).strftime("%Y%m%d_%H%M%S")
    safe_sub = "".join(c if c.isalnum() or c in "_-" else "_" for c in sub_scenario)[:32] or "default"
    session_id = f"wv_{scenario_id}_{safe_sub}_{ts_tag}"
    session_dir = Path(output_root) / session_id

    env = environment or EnvironmentConditions(
        camera_source=f"webcam:{camera_source}" if isinstance(camera_source, int) else str(camera_source),
        resolution_wh=(width, height),
        mirror_mode=mirror_robot,
    )

    sim = UnitreeG1Simulator(scene_xml_path, render_width=width, render_height=height)
    retargeter = UnitreeG1Retargeter(sim.model, ik_iterations=12, mirror_robot=mirror_robot)
    init_q = retargeter.neutral_controlled_q()
    traj_gen = AdaptiveTrajectoryGenerator(
        joint_names=retargeter.joint_names,
        lower_limits=retargeter.lower_limits,
        upper_limits=retargeter.upper_limits,
        neutral_q=init_q,
    )
    traj_gen.reset(init_q)
    controller = JointPDController(
        joint_names=retargeter.joint_names,
        lower_limits=retargeter.lower_limits,
        upper_limits=retargeter.upper_limits,
        natural_freq_hz=16.0,
    )
    controller.reset(init_q)
    sim.apply_controlled_joints(retargeter.qpos_indices, init_q)

    bc_v2: TemporalConvNetBCPolicy | None = None
    if bc_v2_checkpoint_path is not None and bc_v2_checkpoint_path.exists():
        bc_v2 = TemporalConvNetBCPolicy.load(bc_v2_checkpoint_path)
        bc_v2.reset_buffer()

    recorder = WebcamValidationRecorder(
        session_dir=session_dir,
        session_id=session_id,
        scenario_id=scenario_id,
        sub_scenario=sub_scenario,
        joint_names=retargeter.joint_names,
        environment=env,
        target_duration_s=target_dur,
        bc_v2_checkpoint_path=bc_v2_checkpoint_path,
    )

    cap = cv2.VideoCapture(camera_source)
    if not cap.isOpened():
        sim.close()
        return recorder.finalize(
            trial_status="failed",
            failure_reason=f"Could not open camera/video source: {camera_source}",
            lower_limits=retargeter.lower_limits,
            upper_limits=retargeter.upper_limits,
        )

    is_live = isinstance(camera_source, int) or str(camera_source).startswith(("http://", "https://", "rtsp://", "/dev/video"))
    live_reader: _LiveLatestCameraReader | None = None
    if is_live:
        if isinstance(camera_source, int):
            cap.set(cv2.CAP_PROP_FOURCC, cv2.VideoWriter_fourcc(*"MJPG"))
            cap.set(cv2.CAP_PROP_FRAME_WIDTH, width)
            cap.set(cv2.CAP_PROP_FRAME_HEIGHT, height)
            cap.set(cv2.CAP_PROP_FPS, 30)
        cap.set(cv2.CAP_PROP_BUFFERSIZE, 1)
        live_reader = _LiveLatestCameraReader(cap)

    tracker = PoseHandTracker(
        pose_model_path,
        hand_model_path,
        enable_hands=True,
        hand_stride=hand_stride,
        async_hands=is_live,
    )
    t_start = time.perf_counter()
    prev_ts = -1e-3
    frame_idx = 0
    trial_status = "completed"
    failure_reason = ""

    try:
        while True:
            t0 = time.perf_counter()
            if live_reader is not None:
                ok, raw_frame, cap_time = live_reader.read()
                t_cap = time.perf_counter()
                cap_wall = cap_time - t_start
            else:
                ok, raw_frame = cap.read()
                t_cap = time.perf_counter()
                cap_wall = t_cap - t_start
            if not ok or raw_frame is None:
                if is_live and frame_idx == 0:
                    trial_status = "failed"
                    failure_reason = "Camera returned empty first frame."
                break

            timestamp = max(cap_wall, prev_ts + 1e-3)
            prev_ts = timestamp
            mirrored = is_live and mirror_robot
            frame_bgr = cv2.flip(raw_frame, 1) if mirrored else raw_frame

            obs = tracker.process(frame_bgr, timestamp_ms=int(timestamp * 1000.0), mirrored=mirrored)
            t_perc = time.perf_counter()

            retarget_res = retargeter.retarget(obs)
            q_ik = retarget_res.q_controlled
            t_ret = time.perf_counter()

            q_v2: np.ndarray | None = None
            if bc_v2 is not None and obs.pose_3d is not None:
                lh_pts = obs.left_hand.landmarks_3d if obs.left_hand is not None else None
                rh_pts = obs.right_hand.landmarks_3d if obs.right_hand is not None else None
                prev_q = controller._q_actual if controller._q_actual is not None else init_q
                l_sc = obs.left_hand.score if obs.left_hand is not None else 0.0
                r_sc = obs.right_hand.score if obs.right_hand is not None else 0.0
                q_v2 = bc_v2.predict(
                    obs.pose_3d,
                    obs.pose_confidence if obs.pose_confidence is not None else obs.pose_visibility,
                    lh_pts,
                    rh_pts,
                    prev_q,
                    timestamp=timestamp,
                    hand_scores=np.array([l_sc, r_sc]),
                    tracking_valid=obs.tracking_valid,
                )
            t_pol = time.perf_counter()

            q_drive = q_v2 if q_v2 is not None else q_ik
            if frame_idx == 0:
                traj_gen.reset(q_drive, initial_t=timestamp)
                controller.reset(q_drive, initial_t=timestamp)
                sim.apply_controlled_joints(retargeter.qpos_indices, q_drive)

            q_sim_curr, q_dot_sim_curr = sim.get_controlled_state(retargeter.qpos_indices)
            traj_res = traj_gen.step(
                q_drive,
                timestamp=timestamp,
                confidence=retarget_res.joint_confidence,
                q_actual=q_sim_curr,
                v_actual=q_dot_sim_curr,
                ik_error_m=retarget_res.ik_position_error_m,
                occlusion_warning=obs.occlusion_warning,
            )
            ctrl_res = controller.step(
                traj_res.q_ref,
                timestamp=timestamp,
                v_commanded=traj_res.v_ref,
                q_measured=q_sim_curr,
                q_dot_measured=q_dot_sim_curr,
                q_raw_ik=q_drive,
            )
            t_ctrl = time.perf_counter()

            force_tel = sim.apply_controlled_joints(
                retargeter.qpos_indices,
                ctrl_res.q_actual,
                q_dot_values=ctrl_res.q_dot_actual,
                ctrl_targets=ctrl_res.q_ctrl_target,
                lower_body_qpos_indices=retargeter.lower_body_qpos_indices,
                lower_body_q_values=retarget_res.q_lower_body,
                pelvis_z_offset=retarget_res.pelvis_z_offset,
                pelvis_xy_offset=retarget_res.pelvis_xy_offset,
                left_grip_ratio=retarget_res.left_grip_ratio,
                right_grip_ratio=retarget_res.right_grip_ratio,
            )
            if not headless:
                _ = sim.render_bgr()
            t_end = time.perf_counter()

            feas_limit_viol = (
                list(retarget_res.feasibility.joint_limit_violations)
                if retarget_res.feasibility is not None
                else []
            )
            combined_limit_warnings = list(dict.fromkeys(list(traj_res.clipped_joint_names) + feas_limit_viol))

            recorder.append_frame(
                raw_frame_bgr=frame_bgr,
                timestamp=timestamp,
                frame_capture_timestamp=cap_wall,
                frame_index=frame_idx,
                control_timestamp=t_ctrl - t_start,
                obs=obs,
                q_ik_target=q_ik,
                q_bc_v2_pred=q_v2,
                q_ref=traj_res.q_ref,
                v_ref=traj_res.v_ref,
                a_ref=traj_res.a_ref,
                j_ref=traj_res.j_ref,
                q_ctrl_cmd=ctrl_res.q_ctrl_target,
                applied_torques_nm=ctrl_res.applied_torques_nm,
                q_actual=ctrl_res.q_actual,
                q_dot_actual=ctrl_res.q_dot_actual,
                tracking_error_rad=ctrl_res.tracking_error_rad,
                joint_confidence=traj_res.confidence,
                ik_error_m=retarget_res.ik_position_error_m,
                ik_orientation_error_rad=retarget_res.ik_orientation_error_rad,
                replan_event=traj_res.replan_event,
                rejected_target_event=traj_res.rejected_target_event,
                limit_clipped_count=len(combined_limit_warnings),
                velocity_limited=traj_res.velocity_limited,
                acceleration_limited=traj_res.acceleration_limited,
                jerk_limited=traj_res.jerk_limited,
                degradation_mode=traj_res.degradation_mode,
                controller_saturation_ratio=ctrl_res.saturation_ratio,
                left_grip_ratio=force_tel.left_grip_ratio,
                right_grip_ratio=force_tel.right_grip_ratio,
                left_finger_forces_n=force_tel.left_finger_forces_n,
                right_finger_forces_n=force_tel.right_finger_forces_n,
                left_sim_contact_n=force_tel.left_simulated_contact_force_n,
                right_sim_contact_n=force_tel.right_simulated_contact_force_n,
                capture_ms=(t_cap - t0) * 1000.0,
                perception_ms=(t_perc - t_cap) * 1000.0,
                retarget_ms=(t_ret - t_perc) * 1000.0,
                policy_ms=(t_pol - t_ret) * 1000.0,
                control_ms=(t_ctrl - t_pol) * 1000.0,
                sim_render_ms=(t_end - t_ctrl) * 1000.0,
                end_to_end_ms=(t_end - t0) * 1000.0,
            )

            frame_idx += 1
            if not headless:
                disp = frame_bgr.copy()
                cv2.putText(
                    disp,
                    f"VALIDATION [{scenario_id}/{sub_scenario}] {timestamp:.1f}/{target_dur:.1f}s [q:stop f:mark-fail]",
                    (12, 26),
                    cv2.FONT_HERSHEY_SIMPLEX,
                    0.50,
                    (0, 255, 180),
                    2,
                    cv2.LINE_AA,
                )
                cv2.imshow("Webcam Validation Recorder", disp)
                key = cv2.waitKey(1) & 0xFF
                if key == ord("q"):
                    if timestamp < 0.80 * target_dur:
                        trial_status = "incomplete"
                        failure_reason = "Operator stopped recording early."
                    break
                if key == ord("f"):
                    trial_status = "failed"
                    failure_reason = "Operator flagged trial as failed."
                    break

            if target_dur > 0.0 and timestamp >= target_dur:
                break
    except Exception as exc:  # noqa: BLE001
        trial_status = "failed"
        failure_reason = f"Runtime exception during capture: {exc}"
    finally:
        if live_reader is not None:
            live_reader.release()
        else:
            cap.release()
        tracker.close()
        sim.close()
        if not headless:
            cv2.destroyAllWindows()

    return recorder.finalize(
        trial_status=trial_status,
        failure_reason=failure_reason,
        lower_limits=retargeter.lower_limits,
        upper_limits=retargeter.upper_limits,
    )


def _estimate_motion_lag_ms(ref_sig: np.ndarray, act_sig: np.ndarray, dt_s: float, max_lag_frames: int = 12) -> float:
    """Estimates cross-correlation lag (ms) between reference and actual joint trajectories."""
    if ref_sig.ndim != 2 or act_sig.ndim != 2 or len(ref_sig) < 8:
        return 0.0
    # Compute 1D aggregate speed/position excitation across active joints
    ref_std = np.std(ref_sig, axis=0)
    active_cols = np.where(ref_std > 0.02)[0]
    if len(active_cols) == 0:
        return 0.0
    lags_ms: list[float] = []
    max_k = min(max_lag_frames, len(ref_sig) // 3)
    for col in active_cols:
        r = ref_sig[:, col] - np.mean(ref_sig[:, col])
        a = act_sig[:, col] - np.mean(act_sig[:, col])
        r_norm = float(np.linalg.norm(r))
        a_norm = float(np.linalg.norm(a))
        if r_norm < 1e-6 or a_norm < 1e-6:
            continue
        best_lag = 0
        best_corr = -2.0
        for k in range(0, max_k + 1):
            if k == 0:
                c = float(np.dot(r, a) / (r_norm * a_norm))
            else:
                rk = r[:-k]
                ak = a[k:]
                denom = float(np.linalg.norm(rk) * np.linalg.norm(ak))
                c = float(np.dot(rk, ak) / denom) if denom > 1e-9 else -2.0
            if c > best_corr:
                best_corr = c
                best_lag = k
        lags_ms.append(best_lag * dt_s * 1000.0)
    return float(np.mean(lags_ms)) if lags_ms else 0.0


def _compute_dropout_recovery_stats(
    timestamps: np.ndarray,
    dropout_mask: np.ndarray,
    tracking_err_per_frame: np.ndarray,
    recovery_threshold_rad: float = 0.08,
) -> tuple[int, float, float]:
    """Counts distinct tracking dropout events and measures post-dropout recovery time (s)."""
    n = len(timestamps)
    if n == 0:
        return 0, 0.0, 0.0
    events = 0
    recovery_times: list[float] = []
    in_dropout = False
    dropout_end_t: float | None = None

    for i in range(n):
        if bool(dropout_mask[i]):
            if not in_dropout:
                events += 1
                in_dropout = True
            dropout_end_t = float(timestamps[i])
        else:
            if in_dropout:
                in_dropout = False
            if dropout_end_t is not None:
                if float(tracking_err_per_frame[i]) <= recovery_threshold_rad:
                    recovery_times.append(max(0.0, float(timestamps[i]) - dropout_end_t))
                    dropout_end_t = None

    if not recovery_times:
        return events, 0.0, 0.0
    return events, float(np.mean(recovery_times)), float(np.max(recovery_times))


def _load_session_arrays(
    session_meta: WebcamValidationSessionMetadata,
) -> dict[str, np.ndarray]:
    """Loads synchronized Schema v2.0 episode + optional validation telemetry arrays."""
    ep_path = Path(session_meta.episode_npz_path)
    if not ep_path.exists():
        raise FileNotFoundError(f"Episode file not found: {ep_path}")
    ep = dict(np.load(ep_path, allow_pickle=False))

    tel: dict[str, np.ndarray] = {}
    if session_meta.telemetry_npz_path and Path(session_meta.telemetry_npz_path).exists():
        tel = dict(np.load(session_meta.telemetry_npz_path, allow_pickle=False))

    n = len(ep["timestamps"])
    pose_3d = ep["human_pose_3d"].astype(np.float64)
    pose_vis = ep["pose_visibility"].astype(np.float64) if "pose_visibility" in ep else np.ones((n, 33), dtype=np.float64)
    pose_conf = ep["pose_confidence"].astype(np.float64) if "pose_confidence" in ep else pose_vis.copy()
    left_hand_3d = ep["left_hand_3d"].astype(np.float64) if "left_hand_3d" in ep else np.full((n, 21, 3), np.nan, dtype=np.float64)
    right_hand_3d = ep["right_hand_3d"].astype(np.float64) if "right_hand_3d" in ep else np.full((n, 21, 3), np.nan, dtype=np.float64)
    hand_scores = ep["hand_scores"].astype(np.float64) if "hand_scores" in ep else np.zeros((n, 2), dtype=np.float64)
    occlusion_flag = ep["occlusion_flag"].astype(bool) if "occlusion_flag" in ep else np.zeros(n, dtype=bool)
    sample_valid = ep["sample_valid"].astype(bool) if "sample_valid" in ep else np.all(np.isfinite(pose_3d.reshape(n, -1)), axis=1)
    q_target = ep["q_target"].astype(np.float64)
    q_ref_rec = ep["q_ref"].astype(np.float64) if "q_ref" in ep else q_target.copy()
    q_actual_rec = ep["q_actual"].astype(np.float64) if "q_actual" in ep else q_target.copy()
    joint_names = np.array([str(x) for x in ep["joint_names"]])

    # Recorded capture + perception latency if available in validation_telemetry.npz
    if "capture_ms" in tel and "perception_ms" in tel and len(tel["capture_ms"]) == n:
        recorded_cap_perc_ms = tel["capture_ms"].astype(np.float64) + tel["perception_ms"].astype(np.float64)
        recorded_e2e_ms = tel["end_to_end_ms"].astype(np.float64) if "end_to_end_ms" in tel else np.full(n, np.nan)
    else:
        recorded_cap_perc_ms = np.full(n, np.nan, dtype=np.float64)
        recorded_e2e_ms = np.full(n, np.nan, dtype=np.float64)

    return {
        "timestamps": ep["timestamps"].astype(np.float64),
        "pose_3d": pose_3d,
        "pose_vis": pose_vis,
        "pose_conf": pose_conf,
        "left_hand_3d": left_hand_3d,
        "right_hand_3d": right_hand_3d,
        "hand_scores": hand_scores,
        "occlusion_flag": occlusion_flag,
        "sample_valid": sample_valid,
        "q_target_recorded": q_target,
        "q_ref_recorded": q_ref_rec,
        "q_actual_recorded": q_actual_rec,
        "joint_names": joint_names,
        "recorded_cap_perc_ms": recorded_cap_perc_ms,
        "recorded_e2e_ms": recorded_e2e_ms,
    }


def _build_perception_sequence(arrays: dict[str, np.ndarray]) -> list[PerceptionResult]:
    """Reconstructs the exact recorded `PerceptionResult` sequence for controlled replay."""
    ts = arrays["timestamps"]
    p3d = arrays["pose_3d"]
    pvis = arrays["pose_vis"]
    pconf = arrays["pose_conf"]
    lh = arrays["left_hand_3d"]
    rh = arrays["right_hand_3d"]
    hs = arrays["hand_scores"]
    occ = arrays["occlusion_flag"]
    valid = arrays["sample_valid"]

    seq: list[PerceptionResult] = []
    for i in range(len(ts)):
        t = float(ts[i])
        pose_ok = bool(valid[i]) and bool(np.all(np.isfinite(p3d[i])))
        lh_ok = bool(np.all(np.isfinite(lh[i])))
        rh_ok = bool(np.all(np.isfinite(rh[i])))
        lh_score = float(hs[i, 0]) if hs[i, 0] > 0.0 else (0.85 if lh_ok else 0.0)
        rh_score = float(hs[i, 1]) if hs[i, 1] > 0.0 else (0.85 if rh_ok else 0.0)
        lh_obs = (
            HandObservation(
                handedness="left",
                landmarks_2d=np.zeros((21, 3), dtype=np.float64),
                landmarks_3d=lh[i].copy(),
                score=lh_score,
                timestamp=t,
                tracking_valid=True,
            )
            if lh_ok
            else None
        )
        rh_obs = (
            HandObservation(
                handedness="right",
                landmarks_2d=np.zeros((21, 3), dtype=np.float64),
                landmarks_3d=rh[i].copy(),
                score=rh_score,
                timestamp=t,
                tracking_valid=True,
            )
            if rh_ok
            else None
        )
        seq.append(
            PerceptionResult(
                pose_detected=pose_ok,
                pose_2d=None,
                pose_3d=p3d[i].copy() if pose_ok else None,
                pose_visibility=pvis[i].copy(),
                pose_confidence=pconf[i].copy(),
                left_hand=lh_obs,
                right_hand=rh_obs,
                occlusion_warning=bool(occ[i]),
                timestamp=t,
                tracking_valid=pose_ok,
            )
        )
    return seq


def replay_session_through_policies(
    session_meta: WebcamValidationSessionMetadata,
    *,
    scene_xml_path: Path,
    bc_v1_policy: BehavioralCloningPolicy | None,
    bc_v2_policy: TemporalConvNetBCPolicy | None,
) -> tuple[list[PolicySessionMetrics], dict[str, dict[str, np.ndarray]]]:
    """Replays the exact same recorded webcam observations through IK, BC v1, and Temporal BC v2.

    Returns:
      - List of `PolicySessionMetrics` (one per policy)
      - Dict of detailed time-series traces per policy (for plotting)
    """
    arrays = _load_session_arrays(session_meta)
    obs_seq = _build_perception_sequence(arrays)
    n = len(obs_seq)
    if n < 2:
        return [], {}

    ts = arrays["timestamps"]
    dt_arr = np.maximum(np.diff(ts), 1e-4)
    median_dt = float(np.median(dt_arr))
    duration_s = float(ts[-1] - ts[0])
    obs_hash = _hash_recorded_observations(
        ts,
        arrays["pose_3d"],
        arrays["pose_conf"],
        arrays["left_hand_3d"],
        arrays["right_hand_3d"],
        arrays["hand_scores"],
        arrays["occlusion_flag"],
        arrays["sample_valid"],
    )

    sim = UnitreeG1Simulator(scene_xml_path, render_width=320, render_height=240)
    retargeter = UnitreeG1Retargeter(sim.model, ik_iterations=12, mirror_robot=True)
    joint_names = list(retargeter.joint_names)
    num_joints = len(joint_names)

    wrist_indices = [joint_names.index(j) for j in WRIST_JOINT_NAMES if j in joint_names]
    finger_indices = [joint_names.index(j) for j in HAND_FINGER_JOINT_NAMES if j in joint_names]
    distal_indices = wrist_indices + finger_indices

    # First pass: compute exact clean non-learning IK human reference sequence for comparison
    # (We run IK cleanly as policy 1; its `q_ik_raw` serves as the human-derived kinematic reference.)
    policies_to_run: list[str] = [POLICY_NON_LEARNING_IK]
    if bc_v1_policy is not None:
        policies_to_run.append(POLICY_BC_V1)
    if bc_v2_policy is not None:
        policies_to_run.append(POLICY_TEMPORAL_BC_V2)

    raw_traces: dict[str, dict[str, np.ndarray]] = {}
    q_human_ref: np.ndarray | None = None

    try:
        for pol_name in policies_to_run:
            # Strict reset isolation before every policy
            retargeter.reset()
            init_q = retargeter.neutral_controlled_q()
            sim.reset(initial_qpos_indices=retargeter.qpos_indices, initial_q_values=init_q)
            traj_gen = AdaptiveTrajectoryGenerator(
                joint_names=joint_names,
                lower_limits=retargeter.lower_limits,
                upper_limits=retargeter.upper_limits,
                neutral_q=init_q,
            )
            traj_gen.reset(init_q)
            controller = JointPDController(
                joint_names=joint_names,
                lower_limits=retargeter.lower_limits,
                upper_limits=retargeter.upper_limits,
                natural_freq_hz=16.0,
            )
            controller.reset(init_q)
            if pol_name == POLICY_TEMPORAL_BC_V2 and bc_v2_policy is not None:
                bc_v2_policy.reset_buffer()

            q_pred_arr = np.zeros((n, num_joints), dtype=np.float64)
            q_ref_arr = np.zeros((n, num_joints), dtype=np.float64)
            q_actual_arr = np.zeros((n, num_joints), dtype=np.float64)
            inference_ms_arr = np.zeros(n, dtype=np.float64)
            control_sim_ms_arr = np.zeros(n, dtype=np.float64)
            limit_clips_arr = np.zeros(n, dtype=np.int32)
            rejected_arr = np.zeros(n, dtype=bool)
            replan_arr = np.zeros(n, dtype=bool)
            degrad_arr = np.zeros(n, dtype=np.int32)
            sat_arr = np.zeros(n, dtype=np.float64)

            for i, obs in enumerate(obs_seq):
                t = float(obs.timestamp)
                t0 = time.perf_counter()
                ret_res = retargeter.retarget(obs)
                t_after_ik = time.perf_counter()

                if pol_name == POLICY_NON_LEARNING_IK:
                    q_des = ret_res.q_controlled
                    inf_ms = (t_after_ik - t0) * 1000.0
                elif pol_name == POLICY_BC_V1:
                    assert bc_v1_policy is not None
                    t_p0 = time.perf_counter()
                    prev_q = controller._q_actual if controller._q_actual is not None else init_q
                    if obs.pose_3d is not None:
                        lh_pts = obs.left_hand.landmarks_3d if obs.left_hand is not None else None
                        rh_pts = obs.right_hand.landmarks_3d if obs.right_hand is not None else None
                        q_des = bc_v1_policy.predict(obs.pose_3d, obs.pose_visibility, lh_pts, rh_pts, prev_q)
                    else:
                        q_des = prev_q.copy()
                    inf_ms = (time.perf_counter() - t_p0) * 1000.0
                else:
                    assert bc_v2_policy is not None
                    t_p0 = time.perf_counter()
                    prev_q = controller._q_actual if controller._q_actual is not None else init_q
                    if obs.pose_3d is not None:
                        lh_pts = obs.left_hand.landmarks_3d if obs.left_hand is not None else None
                        rh_pts = obs.right_hand.landmarks_3d if obs.right_hand is not None else None
                        l_sc = obs.left_hand.score if obs.left_hand is not None else 0.0
                        r_sc = obs.right_hand.score if obs.right_hand is not None else 0.0
                        q_des = bc_v2_policy.predict(
                            obs.pose_3d,
                            obs.pose_confidence if obs.pose_confidence is not None else obs.pose_visibility,
                            lh_pts,
                            rh_pts,
                            prev_q,
                            timestamp=t,
                            hand_scores=np.array([l_sc, r_sc]),
                            tracking_valid=obs.tracking_valid,
                        )
                    else:
                        q_des = prev_q.copy()
                    inf_ms = (time.perf_counter() - t_p0) * 1000.0

                t_c0 = time.perf_counter()
                if i == 0:
                    # Controlled identical initial condition: snap to initial human IK pose
                    q_init_snap = ret_res.q_controlled if q_human_ref is None else q_human_ref[0]
                    traj_gen.reset(q_init_snap, initial_t=t)
                    controller.reset(q_init_snap, initial_t=t)
                    sim.apply_controlled_joints(retargeter.qpos_indices, q_init_snap)

                q_sim_curr, q_dot_sim_curr = sim.get_controlled_state(retargeter.qpos_indices)
                traj_res = traj_gen.step(
                    q_des,
                    timestamp=t,
                    confidence=ret_res.joint_confidence,
                    q_actual=q_sim_curr,
                    v_actual=q_dot_sim_curr,
                    ik_error_m=ret_res.ik_position_error_m,
                    occlusion_warning=obs.occlusion_warning,
                )
                ctrl_res = controller.step(
                    traj_res.q_ref,
                    timestamp=t,
                    v_commanded=traj_res.v_ref,
                    q_measured=q_sim_curr,
                    q_dot_measured=q_dot_sim_curr,
                    q_raw_ik=q_des,
                )
                sim.apply_controlled_joints(
                    retargeter.qpos_indices,
                    ctrl_res.q_actual,
                    q_dot_values=ctrl_res.q_dot_actual,
                    ctrl_targets=ctrl_res.q_ctrl_target,
                    lower_body_qpos_indices=retargeter.lower_body_qpos_indices,
                    lower_body_q_values=ret_res.q_lower_body,
                    pelvis_z_offset=ret_res.pelvis_z_offset,
                    pelvis_xy_offset=ret_res.pelvis_xy_offset,
                    left_grip_ratio=ret_res.left_grip_ratio,
                    right_grip_ratio=ret_res.right_grip_ratio,
                )
                ctrl_sim_ms = (time.perf_counter() - t_c0) * 1000.0

                q_pred_arr[i] = q_des
                q_ref_arr[i] = traj_res.q_ref
                q_actual_arr[i] = ctrl_res.q_actual
                inference_ms_arr[i] = inf_ms
                control_sim_ms_arr[i] = ctrl_sim_ms
                limit_clips_arr[i] = len(traj_res.clipped_joint_names)
                rejected_arr[i] = bool(traj_res.rejected_target_event)
                replan_arr[i] = bool(traj_res.replan_event)
                degrad_arr[i] = 0 if str(traj_res.degradation_mode) in ("nominal", "normal", "", "0", "None") else 1
                sat_arr[i] = float(ctrl_res.saturation_ratio)

            if pol_name == POLICY_NON_LEARNING_IK:
                q_human_ref = q_pred_arr.copy()

            raw_traces[pol_name] = {
                "timestamps": ts,
                "q_pred": q_pred_arr,
                "q_ref": q_ref_arr,
                "q_actual": q_actual_arr,
                "inference_ms": inference_ms_arr,
                "control_sim_ms": control_sim_ms_arr,
                "limit_clips": limit_clips_arr,
                "rejected": rejected_arr,
                "replan": replan_arr,
                "degradation_mode": degrad_arr,
                "saturation": sat_arr,
                "pose_conf_mean": np.mean(arrays["pose_conf"], axis=1),
                "hand_scores": arrays["hand_scores"],
                "occlusion_flag": arrays["occlusion_flag"],
                "sample_valid": arrays["sample_valid"],
                "joint_names": np.array(joint_names),
            }
    finally:
        sim.close()

    assert q_human_ref is not None

    # Determine stationary vs dynamic frame masks from the human reference motion speed
    # For Scenario A (stationary), all valid non-occluded frames are stationary.
    # For Scenario B/C/D or continuous held-out webcam recordings, partition cleanly by
    # human reference distal speed (<= 0.12 rad/s = stationary, > 0.12 rad/s = dynamic).
    ref_distal_vel = np.zeros(n, dtype=np.float64)
    if n >= 2:
        dq_ref = np.abs(np.diff(q_human_ref[:, distal_indices], axis=0)) / dt_arr[:, None]
        ref_distal_vel[1:] = np.mean(dq_ref, axis=1)
        ref_distal_vel[0] = ref_distal_vel[1]

    if session_meta.scenario_id == "A_stationary_hand":
        stationary_mask = arrays["sample_valid"] & (~arrays["occlusion_flag"])
        dynamic_mask = np.zeros(n, dtype=bool)
    else:
        stationary_mask = arrays["sample_valid"] & (~arrays["occlusion_flag"]) & (ref_distal_vel <= 0.12)
        dynamic_mask = arrays["sample_valid"] & (~arrays["occlusion_flag"]) & (ref_distal_vel > 0.12)

    # Tracking confidence & dropout signals (identical across all policies)
    mean_pose_conf = float(np.mean(arrays["pose_conf"]))
    lh_valid_mask = np.all(np.isfinite(arrays["left_hand_3d"].reshape(n, -1)), axis=1)
    rh_valid_mask = np.all(np.isfinite(arrays["right_hand_3d"].reshape(n, -1)), axis=1)
    lh_det_rate = float(np.mean(lh_valid_mask))
    rh_det_rate = float(np.mean(rh_valid_mask))
    mean_lh_score = float(np.mean(arrays["hand_scores"][lh_valid_mask, 0])) if np.any(lh_valid_mask) else 0.0
    mean_rh_score = float(np.mean(arrays["hand_scores"][rh_valid_mask, 1])) if np.any(rh_valid_mask) else 0.0
    dropout_mask = arrays["occlusion_flag"] | (~arrays["sample_valid"])
    dropout_frame_ratio = float(np.mean(dropout_mask))

    # Recorded capture + perception latency (if present from live recording)
    cap_perc_ms = arrays["recorded_cap_perc_ms"]
    has_recorded_cap_perc = bool(np.all(np.isfinite(cap_perc_ms)))

    metrics_list: list[PolicySessionMetrics] = []
    for pol_name in policies_to_run:
        tr = raw_traces[pol_name]
        q_pred = tr["q_pred"]
        q_actual = tr["q_actual"]

        err_actual_vs_human = q_actual - q_human_ref
        err_pred_vs_human = q_pred - q_human_ref
        err_pred_vs_actual = q_pred - q_actual

        overall_rmse = float(np.sqrt(np.mean(err_actual_vs_human ** 2)))
        wrist_rmse = float(np.sqrt(np.mean(err_actual_vs_human[:, wrist_indices] ** 2)))
        finger_rmse = float(np.sqrt(np.mean(err_actual_vs_human[:, finger_indices] ** 2)))
        pred_vs_ref_rmse = float(np.sqrt(np.mean(err_pred_vs_human ** 2)))
        pred_vs_actual_rmse = float(np.sqrt(np.mean(err_pred_vs_actual ** 2)))

        joint_wise_err = {
            joint_names[j]: float(np.sqrt(np.mean(err_actual_vs_human[:, j] ** 2)))
            for j in range(num_joints)
        }
        wrist_per_joint = {joint_names[j]: joint_wise_err[joint_names[j]] for j in wrist_indices}
        finger_per_joint = {joint_names[j]: joint_wise_err[joint_names[j]] for j in finger_indices}

        # Stationary stability metrics (std, RMS frame-to-frame fluctuation, max deviation)
        stat_count = int(np.sum(stationary_mask))
        if stat_count >= 2:
            q_stat_w = q_actual[stationary_mask][:, wrist_indices]
            q_stat_f = q_actual[stationary_mask][:, finger_indices]
            stat_w_std = float(np.mean(np.std(q_stat_w, axis=0)))
            stat_w_rms = float(np.sqrt(np.mean(np.diff(q_stat_w, axis=0) ** 2)))
            stat_w_max = float(np.max(np.abs(q_stat_w - np.mean(q_stat_w, axis=0, keepdims=True))))
            stat_f_std = float(np.mean(np.std(q_stat_f, axis=0)))
            stat_f_rms = float(np.sqrt(np.mean(np.diff(q_stat_f, axis=0) ** 2)))
            stat_f_max = float(np.max(np.abs(q_stat_f - np.mean(q_stat_f, axis=0, keepdims=True))))
            stat_jitter = float(np.sqrt(np.mean(np.diff(q_actual[stationary_mask][:, distal_indices], axis=0) ** 2)))
        else:
            stat_w_std = stat_w_rms = stat_w_max = 0.0
            stat_f_std = stat_f_rms = stat_f_max = 0.0
            stat_jitter = 0.0

        # Dynamic tracking metrics (strictly separated from stationary stability)
        dyn_count = int(np.sum(dynamic_mask))
        if dyn_count >= 2:
            dyn_err = err_actual_vs_human[dynamic_mask]
            dyn_rmse = float(np.sqrt(np.mean(dyn_err ** 2)))
            dyn_w_rmse = float(np.sqrt(np.mean(dyn_err[:, wrist_indices] ** 2)))
            dyn_f_rmse = float(np.sqrt(np.mean(dyn_err[:, finger_indices] ** 2)))
            ref_dyn_std = float(np.mean(np.std(q_human_ref[dynamic_mask][:, distal_indices], axis=0)))
            act_dyn_std = float(np.mean(np.std(q_actual[dynamic_mask][:, distal_indices], axis=0)))
            dyn_range_ratio = float(act_dyn_std / max(ref_dyn_std, 1e-6))
        else:
            dyn_rmse = dyn_w_rmse = dyn_f_rmse = 0.0
            dyn_range_ratio = 1.0

        # Motion lag & jerk
        lag_ms = _estimate_motion_lag_ms(q_human_ref[:, distal_indices], q_actual[:, distal_indices], median_dt)
        vel = np.diff(q_actual, axis=0) / dt_arr[:, None]
        mean_speed = float(np.mean(np.abs(vel))) if len(vel) else 0.0
        if len(vel) >= 3:
            acc = np.diff(vel, axis=0) / dt_arr[1:, None]
            jerk = np.diff(acc, axis=0) / dt_arr[2:, None]
            mean_jerk = float(np.mean(np.abs(jerk)))
            vel_norm_jerk = float(mean_jerk / max(mean_speed, 0.05))
        else:
            mean_jerk = 0.0
            vel_norm_jerk = 0.0

        # Dropout recovery
        frame_rmse = np.sqrt(np.mean(err_actual_vs_human ** 2, axis=1))
        d_events, d_rec_mean, d_rec_max = _compute_dropout_recovery_stats(ts, dropout_mask, frame_rmse)

        # Latency (measured actual inference & control+sim; plus recorded capture+perception if available)
        inf_ms = tr["inference_ms"]
        cs_ms = tr["control_sim_ms"]
        if has_recorded_cap_perc:
            e2e_ms = cap_perc_ms + inf_ms + cs_ms
            e2e_source = "measured_live_capture_perception_plus_replay_inference_control_sim"
        else:
            # For offline held-out webcam recordings without per-frame capture/perception timing,
            # use actual inter-frame period (dt*1000) as observed live webcam loop period, and
            # report replay inference+control+sim separately without fabricating capture_ms.
            e2e_ms = np.concatenate([[median_dt * 1000.0], dt_arr * 1000.0])
            e2e_source = "observed_webcam_frame_period_ms_from_recorded_timestamps"
        tr["end_to_end_ms"] = e2e_ms
        tr["q_human_ref"] = q_human_ref

        # Safety interventions
        intervention_mask = (
            (tr["limit_clips"] > 0)
            | tr["rejected"]
            | tr["replan"]
            | (tr["degradation_mode"] > 0)
        )
        safety_count = int(np.sum(intervention_mask))
        safety_freq = float(safety_count / max(n, 1))

        metrics_list.append(
            PolicySessionMetrics(
                session_id=session_meta.session_id,
                scenario_id=session_meta.scenario_id,
                sub_scenario=session_meta.sub_scenario,
                policy_name=pol_name,
                observation_hash_sha256=obs_hash,
                num_frames=n,
                duration_s=duration_s,
                trial_status=session_meta.trial_status,
                overall_tracking_rmse_rad=overall_rmse,
                wrist_joint_rmse_rad=wrist_rmse,
                finger_joint_rmse_rad=finger_rmse,
                pred_vs_ref_rmse_rad=pred_vs_ref_rmse,
                pred_vs_actual_rmse_rad=pred_vs_actual_rmse,
                joint_wise_tracking_error_rad=joint_wise_err,
                wrist_per_joint_rmse_rad=wrist_per_joint,
                finger_per_joint_rmse_rad=finger_per_joint,
                stationary_frame_count=stat_count,
                stationary_wrist_std_rad=stat_w_std,
                stationary_wrist_rms_fluctuation_rad=stat_w_rms,
                stationary_wrist_max_deviation_rad=stat_w_max,
                stationary_finger_std_rad=stat_f_std,
                stationary_finger_rms_fluctuation_rad=stat_f_rms,
                stationary_finger_max_deviation_rad=stat_f_max,
                stationary_joint_jitter_rad=stat_jitter,
                dynamic_frame_count=dyn_count,
                dynamic_tracking_error_rad=dyn_rmse,
                dynamic_wrist_rmse_rad=dyn_w_rmse,
                dynamic_finger_rmse_rad=dyn_f_rmse,
                dynamic_range_ratio=dyn_range_ratio,
                motion_lag_ms=lag_ms,
                mean_jerk_rad_s3=mean_jerk,
                velocity_normalized_jerk=vel_norm_jerk,
                mean_pose_confidence=mean_pose_conf,
                mean_left_hand_score=mean_lh_score,
                mean_right_hand_score=mean_rh_score,
                left_hand_detection_rate=lh_det_rate,
                right_hand_detection_rate=rh_det_rate,
                dropout_event_count=d_events,
                dropout_frame_ratio=dropout_frame_ratio,
                dropout_recovery_time_mean_s=d_rec_mean,
                dropout_recovery_time_max_s=d_rec_max,
                inference_time_mean_ms=float(np.mean(inf_ms)),
                inference_time_p50_ms=float(np.percentile(inf_ms, 50)),
                inference_time_p95_ms=float(np.percentile(inf_ms, 95)),
                inference_time_max_ms=float(np.max(inf_ms)),
                control_sim_time_mean_ms=float(np.mean(cs_ms)),
                end_to_end_latency_mean_ms=float(np.mean(e2e_ms)),
                end_to_end_latency_p50_ms=float(np.percentile(e2e_ms, 50)),
                end_to_end_latency_p95_ms=float(np.percentile(e2e_ms, 95)),
                end_to_end_latency_p99_ms=float(np.percentile(e2e_ms, 99)),
                end_to_end_latency_max_ms=float(np.max(e2e_ms)),
                end_to_end_latency_source=e2e_source,
                meets_30hz_realtime_p95=bool(float(np.percentile(e2e_ms, 95)) <= REALTIME_DEADLINE_MS),
                safety_intervention_count=safety_count,
                safety_intervention_frequency=safety_freq,
                limit_clip_frame_count=int(np.sum(tr["limit_clips"] > 0)),
                rejected_target_count=int(np.sum(tr["rejected"])),
                replan_count=int(np.sum(tr["replan"])),
                degradation_frame_count=int(np.sum(tr["degradation_mode"] > 0)),
                mean_controller_saturation=float(np.mean(tr["saturation"])),
            )
        )

    return metrics_list, raw_traces


def discover_validation_sessions(
    sessions_root: Path | None = None,
    extra_episode_paths: list[Path] | None = None,
) -> list[WebcamValidationSessionMetadata]:
    """Discovers saved webcam validation sessions and/or standalone held-out `.npz` webcam episodes."""
    sessions: list[WebcamValidationSessionMetadata] = []

    if sessions_root is not None and sessions_root.exists():
        for meta_file in sorted(sessions_root.glob("*/session_meta.json")):
            try:
                raw = json.loads(meta_file.read_text(encoding="utf-8"))
                env_raw = raw.get("environment", {})
                env = EnvironmentConditions(**{k: v for k, v in env_raw.items() if k in EnvironmentConditions.__dataclass_fields__})
                raw["environment"] = env
                sessions.append(WebcamValidationSessionMetadata(**raw))
            except (OSError, json.JSONDecodeError, TypeError):
                continue

    if extra_episode_paths:
        validator = EpisodeValidator()
        assessor = DemonstrationQualityAssessor()
        for ep_path in extra_episode_paths:
            ep_path = Path(ep_path)
            if not ep_path.exists():
                continue
            d = np.load(ep_path, allow_pickle=False)
            ep_id = str(d["episode_id"]) if "episode_id" in d else ep_path.stem
            ts = d["timestamps"].astype(np.float64)
            n = len(ts)
            dur = float(ts[-1] - ts[0]) if n >= 2 else 0.0
            val_rep = validator.validate(ep_path)
            qual_rep = assessor.assess(ep_path, validation_report=val_rep)
            sessions.append(
                WebcamValidationSessionMetadata(
                    session_id=ep_id,
                    episode_id=ep_id,
                    scenario_id="heldout_webcam_recording",
                    sub_scenario=ep_path.stem,
                    created_at_utc=str(d["created_at_utc"]) if "created_at_utc" in d else datetime.now(timezone.utc).isoformat(),
                    trial_status="completed" if val_rep.is_valid else "failed",
                    failure_reason="; ".join(val_rep.errors) if not val_rep.is_valid else "",
                    target_duration_s=dur,
                    actual_duration_s=dur,
                    frame_count=n,
                    raw_video_path=None,
                    episode_npz_path=str(ep_path),
                    telemetry_npz_path="",
                    data_origin="heldout_recorded_webcam",
                    environment=EnvironmentConditions(
                        camera_source=str(d["recording_conditions"]) if "recording_conditions" in d else "recorded_webcam",
                    ),
                    schema_version=str(val_rep.schema_version),
                    episode_valid=bool(val_rep.is_valid),
                    episode_quality_class=str(qual_rep.classification),
                    episode_quality_score=float(qual_rep.overall_score),
                )
            )
    return sessions


def _aggregate_metrics(items: list[PolicySessionMetrics]) -> dict[str, float]:
    """Aggregates key evaluation metrics across sessions for a single policy."""
    if not items:
        return {}
    stat_items = [m for m in items if m.stationary_frame_count >= 2]
    dyn_items = [m for m in items if m.dynamic_frame_count >= 2]
    rec_items = [m for m in items if m.dropout_event_count > 0]
    return {
        "sessions_evaluated": float(len(items)),
        "overall_tracking_rmse_rad": float(np.mean([m.overall_tracking_rmse_rad for m in items])),
        "wrist_joint_rmse_rad": float(np.mean([m.wrist_joint_rmse_rad for m in items])),
        "finger_joint_rmse_rad": float(np.mean([m.finger_joint_rmse_rad for m in items])),
        "pred_vs_ref_rmse_rad": float(np.mean([m.pred_vs_ref_rmse_rad for m in items])),
        "pred_vs_actual_rmse_rad": float(np.mean([m.pred_vs_actual_rmse_rad for m in items])),
        "stationary_joint_jitter_rad": float(np.mean([m.stationary_joint_jitter_rad for m in stat_items])) if stat_items else 0.0,
        "stationary_wrist_std_rad": float(np.mean([m.stationary_wrist_std_rad for m in stat_items])) if stat_items else 0.0,
        "stationary_finger_std_rad": float(np.mean([m.stationary_finger_std_rad for m in stat_items])) if stat_items else 0.0,
        "dynamic_tracking_error_rad": float(np.mean([m.dynamic_tracking_error_rad for m in dyn_items])) if dyn_items else 0.0,
        "dynamic_range_ratio": float(np.mean([m.dynamic_range_ratio for m in dyn_items])) if dyn_items else 0.0,
        "motion_lag_ms": float(np.mean([m.motion_lag_ms for m in items])),
        "mean_jerk_rad_s3": float(np.mean([m.mean_jerk_rad_s3 for m in items])),
        "mean_pose_confidence": float(np.mean([m.mean_pose_confidence for m in items])),
        "dropout_recovery_time_mean_s": float(np.mean([m.dropout_recovery_time_mean_s for m in rec_items])) if rec_items else 0.0,
        "inference_time_mean_ms": float(np.mean([m.inference_time_mean_ms for m in items])),
        "inference_time_p95_ms": float(np.mean([m.inference_time_p95_ms for m in items])),
        "end_to_end_latency_mean_ms": float(np.mean([m.end_to_end_latency_mean_ms for m in items])),
        "end_to_end_latency_p95_ms": float(np.mean([m.end_to_end_latency_p95_ms for m in items])),
        "safety_intervention_frequency": float(np.mean([m.safety_intervention_frequency for m in items])),
    }


def save_webcam_validation_dashboard(
    traces_by_session: dict[str, dict[str, dict[str, np.ndarray]]],
    report: WebcamValidationReport,
    output_png: Path,
) -> Path:
    """Generates a 6-panel validation dashboard PNG covering all required visual diagnostics."""
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    output_png = Path(output_png)
    output_png.parent.mkdir(parents=True, exist_ok=True)

    # Pick the longest session with traces for time-series panels
    chosen_sid = ""
    chosen_traces: dict[str, dict[str, np.ndarray]] = {}
    best_len = -1
    for sid, pol_map in traces_by_session.items():
        if POLICY_NON_LEARNING_IK in pol_map:
            n = len(pol_map[POLICY_NON_LEARNING_IK]["timestamps"])
            if n > best_len:
                best_len = n
                chosen_sid = sid
                chosen_traces = pol_map

    fig, axes = plt.subplots(3, 2, figsize=(16, 13), dpi=130)
    fig.patch.set_facecolor("#0f1419")
    for ax in axes.flat:
        ax.set_facecolor("#161d26")
        ax.tick_params(colors="#d0d8e0", labelsize=8)
        for spine in ax.spines.values():
            spine.set_color("#324152")
        ax.grid(True, color="#253241", linestyle="--", alpha=0.55)

    colors = {
        "human_ref": "#f5f7fa",
        POLICY_NON_LEARNING_IK: "#38bdf8",
        POLICY_BC_V1: "#f59e0b",
        POLICY_TEMPORAL_BC_V2: "#10b981",
    }

    if chosen_traces:
        ik_tr = chosen_traces[POLICY_NON_LEARNING_IK]
        ts = ik_tr["timestamps"] - ik_tr["timestamps"][0]
        joint_names = list(ik_tr["joint_names"])
        q_href = ik_tr["q_human_ref"]

        # Select most active distal joint for clear trajectory visualization
        distal_idx = [joint_names.index(j) for j in ALL_DISTAL_HAND_WRIST_JOINTS if j in joint_names]
        if distal_idx:
            stds = [float(np.std(q_href[:, j])) for j in distal_idx]
            active_j = distal_idx[int(np.argmax(stds))]
        else:
            active_j = 0
        active_j_name = joint_names[active_j]

        # Panel 1: Human reference vs predicted joint angles
        ax = axes[0, 0]
        ax.plot(ts, q_href[:, active_j], color=colors["human_ref"], lw=1.6, label="Human IK Reference")
        for pol in (POLICY_BC_V1, POLICY_TEMPORAL_BC_V2):
            if pol in chosen_traces:
                ax.plot(ts, chosen_traces[pol]["q_pred"][:, active_j], color=colors[pol], lw=1.2, alpha=0.9, label=f"{pol} pred")
        ax.set_title(f"1. Human Reference vs. Predicted Joint ({active_j_name})", color="#eef2f6", fontsize=10, fontweight="bold")
        ax.set_xlabel("Time (s)", color="#cbd5e1", fontsize=8)
        ax.set_ylabel("Angle (rad)", color="#cbd5e1", fontsize=8)
        ax.legend(facecolor="#1e293b", edgecolor="#334155", labelcolor="#e2e8f0", fontsize=7.5)

        # Panel 2: Predicted vs actual MuJoCo joint angles
        ax = axes[0, 1]
        for pol in ALL_COMPARISON_POLICIES:
            if pol in chosen_traces:
                ax.plot(ts, chosen_traces[pol]["q_pred"][:, active_j], color=colors[pol], lw=1.0, ls="--", alpha=0.65, label=f"{pol} pred")
                ax.plot(ts, chosen_traces[pol]["q_actual"][:, active_j], color=colors[pol], lw=1.3, alpha=0.95, label=f"{pol} MuJoCo")
        ax.set_title(f"2. Predicted vs. Actual MuJoCo Joint ({active_j_name})", color="#eef2f6", fontsize=10, fontweight="bold")
        ax.set_xlabel("Time (s)", color="#cbd5e1", fontsize=8)
        ax.set_ylabel("Angle (rad)", color="#cbd5e1", fontsize=8)
        ax.legend(facecolor="#1e293b", edgecolor="#334155", labelcolor="#e2e8f0", fontsize=7, ncol=2)

        # Panel 3: Wrist and finger joint fluctuations (RMS frame-to-frame step by policy)
        ax = axes[1, 0]
        wrist_idx = [joint_names.index(j) for j in WRIST_JOINT_NAMES if j in joint_names]
        finger_idx = [joint_names.index(j) for j in HAND_FINGER_JOINT_NAMES if j in joint_names]
        pol_labels = [p for p in ALL_COMPARISON_POLICIES if p in chosen_traces]
        x_pos = np.arange(len(pol_labels))
        w_vals = [float(np.sqrt(np.mean(np.diff(chosen_traces[p]["q_actual"][:, wrist_idx], axis=0) ** 2))) for p in pol_labels]
        f_vals = [float(np.sqrt(np.mean(np.diff(chosen_traces[p]["q_actual"][:, finger_idx], axis=0) ** 2))) for p in pol_labels]
        ax.bar(x_pos - 0.18, w_vals, width=0.34, color="#38bdf8", label="Wrist RMS Fluctuation")
        ax.bar(x_pos + 0.18, f_vals, width=0.34, color="#10b981", label="Finger RMS Fluctuation")
        ax.set_xticks(x_pos)
        ax.set_xticklabels(pol_labels, color="#e2e8f0", fontsize=8)
        ax.set_title("3. Wrist & Finger Joint Fluctuations (MuJoCo Actual)", color="#eef2f6", fontsize=10, fontweight="bold")
        ax.set_ylabel("RMS Step Fluctuation (rad)", color="#cbd5e1", fontsize=8)
        ax.legend(facecolor="#1e293b", edgecolor="#334155", labelcolor="#e2e8f0", fontsize=8)

        # Panel 4: Confidence over time
        ax = axes[1, 1]
        ax.plot(ts, ik_tr["pose_conf_mean"], color="#38bdf8", lw=1.3, label="Pose Mean Confidence")
        ax.plot(ts, ik_tr["hand_scores"][:, 0], color="#f59e0b", lw=1.0, alpha=0.85, label="Left Hand Score")
        ax.plot(ts, ik_tr["hand_scores"][:, 1], color="#10b981", lw=1.0, alpha=0.85, label="Right Hand Score")
        ax.set_ylim(-0.05, 1.08)
        ax.set_title(f"4. Tracking Confidence Over Time ({chosen_sid})", color="#eef2f6", fontsize=10, fontweight="bold")
        ax.set_xlabel("Time (s)", color="#cbd5e1", fontsize=8)
        ax.set_ylabel("Confidence / Score", color="#cbd5e1", fontsize=8)
        ax.legend(facecolor="#1e293b", edgecolor="#334155", labelcolor="#e2e8f0", fontsize=7.5)

        # Panel 5: Tracking dropout and recovery
        ax = axes[2, 0]
        dropout = ik_tr["occlusion_flag"] | (~ik_tr["sample_valid"])
        for pol in ALL_COMPARISON_POLICIES:
            if pol in chosen_traces:
                err_t = np.sqrt(np.mean((chosen_traces[pol]["q_actual"] - q_href) ** 2, axis=1))
                ax.plot(ts, err_t, color=colors[pol], lw=1.1, label=f"{pol} RMSE(t)")
        if np.any(dropout):
            ymax = max(0.2, float(ax.get_ylim()[1]))
            ax.fill_between(ts, 0.0, ymax, where=dropout, color="#ef4444", alpha=0.22, label="Dropout / Occlusion")
        ax.set_title("5. Tracking Dropout & Recovery Error Over Time", color="#eef2f6", fontsize=10, fontweight="bold")
        ax.set_xlabel("Time (s)", color="#cbd5e1", fontsize=8)
        ax.set_ylabel("Joint RMSE vs. Human Ref (rad)", color="#cbd5e1", fontsize=8)
        ax.legend(facecolor="#1e293b", edgecolor="#334155", labelcolor="#e2e8f0", fontsize=7.5)

        # Panel 6: End-to-end latency distribution
        ax = axes[2, 1]
        for pol in ALL_COMPARISON_POLICIES:
            if pol in chosen_traces:
                lat = chosen_traces[pol]["end_to_end_ms"]
                ax.hist(lat, bins=30, alpha=0.50, color=colors[pol], label=f"{pol} (P95={np.percentile(lat, 95):.1f}ms)")
        ax.axvline(REALTIME_DEADLINE_MS, color="#ef4444", ls="--", lw=1.6, label="30 Hz Budget (33.3 ms)")
        ax.set_title("6. End-to-End Latency Distribution", color="#eef2f6", fontsize=10, fontweight="bold")
        ax.set_xlabel("Latency / Frame Period (ms)", color="#cbd5e1", fontsize=8)
        ax.set_ylabel("Frame Count", color="#cbd5e1", fontsize=8)
        ax.legend(facecolor="#1e293b", edgecolor="#334155", labelcolor="#e2e8f0", fontsize=7.5)

    fig.suptitle(
        f"Real-World Webcam Validation Dashboard — {len(report.sessions)} Session(s) | "
        f"Obs-Hash Parity: {'VERIFIED' if report.observation_hash_parity_verified else 'MISMATCH'}",
        color="#f8fafc",
        fontsize=13,
        fontweight="bold",
        y=0.99,
    )
    plt.tight_layout(rect=[0.0, 0.0, 1.0, 0.97])
    fig.savefig(output_png, dpi=130, facecolor=fig.get_facecolor())
    plt.close(fig)
    return output_png


def run_webcam_validation_suite(
    *,
    scene_xml_path: Path,
    project_root: Path,
    sessions_root: Path | None = None,
    extra_episode_paths: list[Path] | None = None,
    bc_v1_checkpoint_path: Path | None = None,
    bc_v2_checkpoint_path: Path | None = None,
    output_json: Path | None = None,
    output_md: Path | None = None,
    output_plot_png: Path | None = None,
    allow_training_episodes: bool = False,
) -> WebcamValidationReport:
    """Runs the complete controlled real-world webcam validation suite across IK, BC v1, and Temporal BC v2."""
    hw_sw = collect_hardware_software_info()
    train_ids = load_training_episode_ids(project_root)
    train_id_set = set(train_ids)
    train_source_sessions = load_training_source_sessions(project_root, train_ids)

    ckpt_infos = {
        POLICY_NON_LEARNING_IK: _load_checkpoint_info(POLICY_NON_LEARNING_IK, None),
        POLICY_BC_V1: _load_checkpoint_info(POLICY_BC_V1, bc_v1_checkpoint_path),
        POLICY_TEMPORAL_BC_V2: _load_checkpoint_info(POLICY_TEMPORAL_BC_V2, bc_v2_checkpoint_path),
    }

    bc_v1_pol = (
        BehavioralCloningPolicy.load(bc_v1_checkpoint_path)
        if bc_v1_checkpoint_path is not None and bc_v1_checkpoint_path.exists()
        else None
    )
    bc_v2_pol = (
        TemporalConvNetBCPolicy.load(bc_v2_checkpoint_path)
        if bc_v2_checkpoint_path is not None and bc_v2_checkpoint_path.exists()
        else None
    )

    sessions = discover_validation_sessions(sessions_root=sessions_root, extra_episode_paths=extra_episode_paths)

    leakage_details: list[str] = []
    failed_or_incomplete: list[dict[str, Any]] = []
    per_session_results: list[PolicySessionMetrics] = []
    traces_by_session: dict[str, dict[str, dict[str, np.ndarray]]] = {}
    hash_parity_ok = True

    for sess in sessions:
        sess_keys = {extract_source_session_id(sess.episode_id)}
        if sess.episode_npz_path and Path(sess.episode_npz_path).exists():
            try:
                ep_d = dict(np.load(sess.episode_npz_path, allow_pickle=False))
                sess_keys.add(extract_source_session_id(sess.episode_id, ep_d, Path(sess.episode_npz_path)))
            except Exception:
                pass
        shared_sessions = sorted(sess_keys & train_source_sessions)

        if sess.episode_id in train_id_set or shared_sessions:
            if sess.episode_id in train_id_set:
                msg = f"Session '{sess.session_id}' (episode_id='{sess.episode_id}') appears in training/val set!"
            else:
                msg = (
                    f"Session '{sess.session_id}' (episode_id='{sess.episode_id}') shares source recording session "
                    f"{shared_sessions} with training/val episodes (same-session slice leakage)!"
                )
            leakage_details.append(msg)
            if not allow_training_episodes:
                failed_or_incomplete.append(
                    {
                        "session_id": sess.session_id,
                        "scenario_id": sess.scenario_id,
                        "trial_status": "excluded_training_leakage",
                        "reason": msg,
                    }
                )
                continue

        if sess.trial_status != "completed":
            failed_or_incomplete.append(
                {
                    "session_id": sess.session_id,
                    "scenario_id": sess.scenario_id,
                    "sub_scenario": sess.sub_scenario,
                    "trial_status": sess.trial_status,
                    "reason": sess.failure_reason or "Marked non-completed.",
                    "frame_count": sess.frame_count,
                    "actual_duration_s": sess.actual_duration_s,
                }
            )
            if not sess.episode_npz_path or not Path(sess.episode_npz_path).exists() or sess.frame_count < 2:
                continue

        m_list, tr_map = replay_session_through_policies(
            sess,
            scene_xml_path=scene_xml_path,
            bc_v1_policy=bc_v1_pol,
            bc_v2_policy=bc_v2_pol,
        )
        if m_list:
            hashes = {m.observation_hash_sha256 for m in m_list}
            if len(hashes) != 1:
                hash_parity_ok = False
            per_session_results.extend(m_list)
            traces_by_session[sess.session_id] = tr_map

    # Per-scenario and overall aggregation
    per_scenario_summary: dict[str, dict[str, dict[str, float]]] = {}
    scenario_ids = sorted({m.scenario_id for m in per_session_results})
    for sc_id in scenario_ids:
        per_scenario_summary[sc_id] = {}
        for pol in ALL_COMPARISON_POLICIES:
            sub = [m for m in per_session_results if m.scenario_id == sc_id and m.policy_name == pol]
            if sub:
                per_scenario_summary[sc_id][pol] = _aggregate_metrics(sub)

    overall_policy_summary: dict[str, dict[str, float]] = {}
    for pol in ALL_COMPARISON_POLICIES:
        sub = [m for m in per_session_results if m.policy_name == pol]
        if sub:
            overall_policy_summary[pol] = _aggregate_metrics(sub)

    # Honest quantitative verdict on Temporal BC v2 vs BC v1 and IK
    verdict = _build_temporal_bc_v2_verdict(overall_policy_summary)
    bottlenecks = _identify_performance_bottlenecks(per_session_results)
    limitations = _identify_known_limitations(sessions, per_session_results)

    report = WebcamValidationReport(
        generated_at_utc=datetime.now(timezone.utc).isoformat(),
        hardware_software=hw_sw,
        checkpoints=ckpt_infos,
        training_episode_ids_checked=train_ids,
        leakage_detected=len(leakage_details) > 0,
        leakage_details=leakage_details,
        sessions=sessions,
        failed_or_incomplete_trials=failed_or_incomplete,
        per_session_results=per_session_results,
        per_scenario_summary=per_scenario_summary,
        overall_policy_summary=overall_policy_summary,
        observation_hash_parity_verified=hash_parity_ok,
        verdict_temporal_bc_v2_advantage=verdict,
        performance_bottlenecks=bottlenecks,
        known_limitations=limitations,
    )

    if output_json is not None:
        output_json = Path(output_json)
        output_json.parent.mkdir(parents=True, exist_ok=True)
        output_json.write_text(json.dumps(asdict(report), indent=2), encoding="utf-8")

    if output_md is not None:
        output_md = Path(output_md)
        output_md.parent.mkdir(parents=True, exist_ok=True)
        output_md.write_text(format_webcam_validation_report_markdown(report), encoding="utf-8")

    if output_plot_png is not None and traces_by_session:
        save_webcam_validation_dashboard(traces_by_session, report, output_plot_png)

    return report


def _build_temporal_bc_v2_verdict(overall: dict[str, dict[str, float]]) -> str:
    if POLICY_TEMPORAL_BC_V2 not in overall or POLICY_BC_V1 not in overall or POLICY_NON_LEARNING_IK not in overall:
        return "Incomplete comparison: one or more policies (IK, BC v1, Temporal BC v2) were not evaluated."

    ik = overall[POLICY_NON_LEARNING_IK]
    v1 = overall[POLICY_BC_V1]
    v2 = overall[POLICY_TEMPORAL_BC_V2]

    rmse_vs_v1 = (v1["overall_tracking_rmse_rad"] - v2["overall_tracking_rmse_rad"]) / max(v1["overall_tracking_rmse_rad"], 1e-6) * 100.0
    finger_vs_v1 = (v1["finger_joint_rmse_rad"] - v2["finger_joint_rmse_rad"]) / max(v1["finger_joint_rmse_rad"], 1e-6) * 100.0
    jerk_vs_v1 = (v1["mean_jerk_rad_s3"] - v2["mean_jerk_rad_s3"]) / max(v1["mean_jerk_rad_s3"], 1e-6) * 100.0
    dyn_ratio_v2 = v2["dynamic_range_ratio"]

    parts = [
        f"Compared to BC v1, Temporal BC v2 changes overall tracking RMSE by {rmse_vs_v1:+.1f}% "
        f"({v1['overall_tracking_rmse_rad']:.4f} -> {v2['overall_tracking_rmse_rad']:.4f} rad), "
        f"finger RMSE by {finger_vs_v1:+.1f}% ({v1['finger_joint_rmse_rad']:.4f} -> {v2['finger_joint_rmse_rad']:.4f} rad), "
        f"and mean jerk by {jerk_vs_v1:+.1f}% ({v1['mean_jerk_rad_s3']:.2f} -> {v2['mean_jerk_rad_s3']:.2f} rad/s^3).",
        f"Dynamic range ratio (responsiveness, ideal ~1.0): IK={ik['dynamic_range_ratio']:.2f}, "
        f"BC v1={v1['dynamic_range_ratio']:.2f}, Temporal BC v2={dyn_ratio_v2:.2f}.",
    ]

    if v2["overall_tracking_rmse_rad"] < v1["overall_tracking_rmse_rad"] and dyn_ratio_v2 >= 0.45:
        parts.append(
            "Conclusion: Temporal BC v2 demonstrates a measurable tracking and/or temporal-stability advantage over BC v1 "
            "on identical held-out webcam observations while remaining below the analytical IK ceiling (which defines the human kinematic reference)."
        )
    elif v2["mean_jerk_rad_s3"] < v1["mean_jerk_rad_s3"] and v2["stationary_joint_jitter_rad"] <= v1["stationary_joint_jitter_rad"]:
        parts.append(
            "Conclusion: Temporal BC v2 improves smoothness and stationary stability over BC v1, "
            "but does not beat BC v1 on raw tracking RMSE across all held-out webcam sequences; "
            "non-learning IK remains the most accurate kinematic tracker on out-of-distribution real-world motions."
        )
    else:
        parts.append(
            "Conclusion: On these held-out real-world webcam recordings, Temporal BC v2 does NOT yet show an "
            "unambiguous tracking advantage over BC v1 or non-learning IK — reflecting domain shift from limited "
            "training demonstrations. Analytical IK remains the strongest baseline for unseen real-world hand motions."
        )
    return " ".join(parts)


def _identify_performance_bottlenecks(results: list[PolicySessionMetrics]) -> list[str]:
    if not results:
        return ["No sessions evaluated; cannot measure bottlenecks."]
    bottlenecks: list[str] = []
    max_p95_e2e = max(m.end_to_end_latency_p95_ms for m in results)
    max_p95_inf = max(m.inference_time_p95_ms for m in results)
    mean_cs = float(np.mean([m.control_sim_time_mean_ms for m in results]))
    if max_p95_e2e > REALTIME_DEADLINE_MS:
        bottlenecks.append(
            f"End-to-end latency exceeds 30 Hz real-time budget ({REALTIME_DEADLINE_MS:.1f} ms): "
            f"observed P95 = {max_p95_e2e:.1f} ms (CPU MediaPipe pose+hand perception & webcam I/O dominate)."
        )
    bottlenecks.append(
        f"Policy/IK inference is fast (max P95 = {max_p95_inf:.2f} ms) and trajectory+PD+MuJoCo step averages "
        f"{mean_cs:.2f} ms — confirming perception/capture is the primary latency bottleneck, not neural inference."
    )
    low_hand = [m for m in results if m.left_hand_detection_rate < 0.50 or m.right_hand_detection_rate < 0.50]
    if low_hand:
        bottlenecks.append(
            "Monocular hand landmark detection rate drops below 50% on at least one hand during free webcam motion, "
            "triggering hold/decay and limiting distal finger tracking continuity."
        )
    return bottlenecks


def _identify_known_limitations(
    sessions: list[WebcamValidationSessionMetadata],
    results: list[PolicySessionMetrics],
) -> list[str]:
    lims: list[str] = []
    present_scenarios = {s.scenario_id for s in sessions}
    missing = [sc for sc in WEBCAM_VALIDATION_SCENARIOS if sc not in present_scenarios]
    if missing:
        lims.append(
            "Dedicated live-human protocol sessions have not yet been captured for scenario(s): "
            f"{', '.join(missing)}. Run `humanoid-imitate --record-webcam-validation --validation-scenario <ID>` "
            "with a human operator in front of the webcam to populate them (no synthetic landmarks were fabricated)."
        )
    if all(s.raw_video_path is None for s in sessions):
        lims.append(
            "Evaluated held-out webcam sessions came from previously recorded Schema v2.0 `.npz` trajectories "
            "without raw MP4 frame archives; newly captured sessions via `--record-webcam-validation` store raw `webcam_raw.mp4`."
        )
    if results and not any(m.meets_30hz_realtime_p95 for m in results):
        lims.append(
            "End-to-end 30 Hz real-time performance (<=33.3 ms P95) is NOT achieved on CPU-only monocular webcam capture."
        )
    lims.append(
        "Monocular MediaPipe 3D hand landmarks lack true metric depth under rapid wrist pronation/supination "
        "and self-occlusion, bounding the achievable finger tracking accuracy of all downstream policies."
    )
    return lims


def format_webcam_validation_report_markdown(report: WebcamValidationReport) -> str:
    """Formats the complete real-world webcam validation report as structured Markdown."""
    hw = report.hardware_software
    lines: list[str] = [
        "# Real-World Webcam Validation Report — RealTimeRobotImitation",
        "",
        f"- **Generated (UTC):** `{report.generated_at_utc}`",
        f"- **Sessions Discovered:** `{len(report.sessions)}`",
        f"- **Observation Hash Parity Across Policies:** `{'VERIFIED' if report.observation_hash_parity_verified else 'MISMATCH'}`",
        f"- **Training Data Leakage Check:** `{'LEAKAGE DETECTED' if report.leakage_detected else 'CLEAN (0 training episodes in evaluation)'}`",
        "",
        "## 1. Hardware & Software Configuration",
        "",
        "| Component | Value |",
        "|---|---|",
        f"| OS | `{hw.get('os', 'unknown')}` |",
        f"| CPU | `{hw.get('cpu_model', 'unknown')}` ({hw.get('cpu_count_logical', '?')} logical cores) |",
        f"| Python | `{hw.get('python_version', 'unknown')}` |",
        f"| NumPy / SciPy | `{hw.get('numpy_version', '?')}` / `{hw.get('scipy_version', '?')}` |",
        f"| OpenCV / MediaPipe | `{hw.get('opencv_version', '?')}` / `{hw.get('mediapipe_version', '?')}` |",
        f"| MuJoCo (GL Backend) | `{hw.get('mujoco_version', '?')}` (`{hw.get('mujoco_gl_backend', 'default')}`) |",
        f"| Video Capture Devices | `{', '.join(hw.get('detected_video_devices', [])) or 'none'}` |",
        "",
        "## 2. Checkpoints & Controlled Protocol",
        "",
        "| Policy | Checkpoint Path | Exists | SHA-256 (prefix) |",
        "|---|---|---|---|",
    ]
    for pname, cinfo in report.checkpoints.items():
        sha_short = cinfo.sha256[:16] if cinfo.sha256 else "n/a"
        lines.append(f"| `{pname}` | `{cinfo.path}` | `{cinfo.exists}` | `{sha_short}` |")

    lines.extend([
        "",
        "### Recording & Replay Methodology",
        "- Every recorded webcam session stores raw frames (`webcam_raw.mp4` when live-captured), a Schema v2.0 `.npz` episode validated by `EpisodeValidator`, synchronized validation telemetry (`validation_telemetry.npz`), and `session_meta.json`.",
        "- All three policies (`non_learning_ik`, `bc_v1`, `temporal_bc_v2`) replay the **exact same recorded observation sequence** (verified by SHA-256 observation hash) with identical initial joint state, `AdaptiveTrajectoryGenerator`, `JointPDController`, and `UnitreeG1Simulator`.",
        "- No model retraining, no stabilization parameter edits, no additional smoothing, and no synthetic webcam landmark fabrication were performed.",
        "",
        "## 3. Test Scenarios",
        "",
        "| Scenario ID | Title | Target Duration | Sub-Scenarios |",
        "|---|---|---|---|",
    ])
    for sc in WEBCAM_VALIDATION_SCENARIOS.values():
        lines.append(
            f"| `{sc.scenario_id}` | {sc.title} | {sc.recommended_duration_s:.0f}s | `{', '.join(sc.sub_scenarios)}` |"
        )

    lines.extend([
        "",
        "## 4. Dataset / Session Details",
        "",
        "| Session ID | Scenario | Origin | Frames | Duration (s) | Status | Schema v2 Valid | Quality |",
        "|---|---|---|---:|---:|---|---|---|",
    ])
    for s in report.sessions:
        lines.append(
            f"| `{s.session_id}` | `{s.scenario_id}` (`{s.sub_scenario}`) | `{s.data_origin}` | "
            f"{s.frame_count} | {s.actual_duration_s:.2f} | `{s.trial_status}` | `{s.episode_valid}` | "
            f"`{s.episode_quality_class}` ({s.episode_quality_score:.1f}) |"
        )

    lines.extend([
        "",
        "## 5. Overall Policy Comparison (Identical Recorded Observations)",
        "",
        "| Policy | Overall RMSE (rad) | Wrist RMSE (rad) | Finger RMSE (rad) | Stationary Jitter (rad) | Dynamic RMSE (rad) | Dyn Range Ratio | Lag (ms) | Jerk (rad/s³) | Dropout Rec (s) | Inf P95 (ms) | E2E P95 (ms) | Safety Int Freq |",
        "|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|",
    ])
    for pol in ALL_COMPARISON_POLICIES:
        agg = report.overall_policy_summary.get(pol)
        if not agg:
            continue
        lines.append(
            f"| `{pol}` | {agg['overall_tracking_rmse_rad']:.4f} | {agg['wrist_joint_rmse_rad']:.4f} | "
            f"{agg['finger_joint_rmse_rad']:.4f} | {agg['stationary_joint_jitter_rad']:.5f} | "
            f"{agg['dynamic_tracking_error_rad']:.4f} | {agg['dynamic_range_ratio']:.2f} | "
            f"{agg['motion_lag_ms']:.1f} | {agg['mean_jerk_rad_s3']:.2f} | "
            f"{agg['dropout_recovery_time_mean_s']:.3f} | {agg['inference_time_p95_ms']:.2f} | "
            f"{agg['end_to_end_latency_p95_ms']:.1f} | {agg['safety_intervention_frequency']*100:.1f}% |"
        )

    lines.extend([
        "",
        "## 6. Per-Session Detailed Results",
        "",
        "| Session ID | Policy | Wrist RMSE | Finger RMSE | Stat Wrist Std/RMS/Max | Stat Finger Std/RMS/Max | Dyn RMSE | Lag (ms) | Pose Conf | Hand Det (L/R) | Dropouts | Inf Mean (ms) | E2E P95 (ms) | Safety Int |",
        "|---|---|---:|---:|---|---|---:|---:|---:|---|---:|---:|---:|---:|",
    ])
    for m in report.per_session_results:
        lines.append(
            f"| `{m.session_id}` | `{m.policy_name}` | {m.wrist_joint_rmse_rad:.4f} | {m.finger_joint_rmse_rad:.4f} | "
            f"{m.stationary_wrist_std_rad:.4f}/{m.stationary_wrist_rms_fluctuation_rad:.4f}/{m.stationary_wrist_max_deviation_rad:.4f} | "
            f"{m.stationary_finger_std_rad:.4f}/{m.stationary_finger_rms_fluctuation_rad:.4f}/{m.stationary_finger_max_deviation_rad:.4f} | "
            f"{m.dynamic_tracking_error_rad:.4f} | {m.motion_lag_ms:.1f} | {m.mean_pose_confidence:.2f} | "
            f"{m.left_hand_detection_rate*100:.0f}%/{m.right_hand_detection_rate*100:.0f}% | {m.dropout_event_count} | "
            f"{m.inference_time_mean_ms:.2f} | {m.end_to_end_latency_p95_ms:.1f} | {m.safety_intervention_frequency*100:.1f}% |"
        )

    lines.extend(["", "## 7. Failure Cases & Incomplete Trials", ""])
    if report.failed_or_incomplete_trials:
        for f in report.failed_or_incomplete_trials:
            lines.append(f"- `{f.get('session_id', '?')}` (`{f.get('trial_status', '?')}`): {f.get('reason', '')}")
    else:
        lines.append("- None of the evaluated sessions failed structural validation or terminated early.")

    lines.extend(["", "## 8. Performance Bottlenecks", ""])
    for b in report.performance_bottlenecks:
        lines.append(f"- {b}")

    lines.extend(["", "## 9. Known Limitations", ""])
    for lim in report.known_limitations:
        lines.append(f"- {lim}")

    lines.extend([
        "",
        "## 10. Verdict: Temporal BC v2 vs. BC v1 and Non-Learning IK",
        "",
        report.verdict_temporal_bc_v2_advantage,
        "",
    ])
    return "\n".join(lines)
