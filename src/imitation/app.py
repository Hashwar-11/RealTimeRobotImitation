"""Real-Time Human-to-Humanoid Synchronous Imitation Pipeline.

Clean modular pipeline:
  Human Perception -> State & Uncertainty Estimation -> Task-Space Retargeting ->
  Soft-Deadband Trajectory Generation -> Closed-Loop PD Control -> MuJoCo Execution & Episode Recording.
"""

from __future__ import annotations

import argparse
from datetime import datetime
import os
from pathlib import Path
import queue
import threading
import time
import cv2
import numpy as np

from imitation.analytics import analyze_dataset_readiness, format_readiness_report_markdown
from imitation.benchmark import format_benchmark_report_text, run_motion_reliability_benchmark
from imitation.controller import JointPDController
from imitation.dataset import (
    DemonstrationDatasetManager,
    DemonstrationQualityAssessor,
    EpisodeValidator,
    compute_episode_motion_characteristics,
    evaluate_collection_checklist,
    replay_and_curate_recorded_sessions_to_v2,
)
from imitation.robust_diagnostics import HandTrackingDiagnostics, RobotFeasibilityDiagnostics
from imitation.hand_diagnostics import (
    format_hand_jitter_report_markdown,
    run_hand_jitter_diagnostic_and_stabilization_benchmark,
)
from imitation.imitation_learning import (
    BCTrainingConfig,
    BehavioralCloningPolicy,
    format_bc_experiment_report_markdown,
    run_bc_v1_experiment,
    train_and_evaluate_bc_from_episodes,
)
from imitation.metrics import MetricsTracker, TrajectoryRecorder, save_trajectory_comparison_plot
from imitation.perception import HandObservation, PerceptionResult, PoseHandTracker
from imitation.policy_benchmark import (
    PolicyEvalBenchmarkConfig,
    format_policy_benchmark_report_markdown,
    run_policy_comparative_benchmark,
)
from imitation.retargeting import UnitreeG1Retargeter
from imitation.sim import CAMERA_PRESETS, UnitreeG1Simulator
from imitation.temporal_bc import (
    BCv2TrainingConfig,
    TemporalConvNetBCPolicy,
    format_temporal_bc_v2_report_markdown,
    run_temporal_bc_v2_experiment,
)
from imitation.trajectory import AdaptiveTrajectoryGenerator
from imitation.visualization import compose_side_by_side, draw_skeleton_overlay
from imitation.webcam_validation import (
    WEBCAM_VALIDATION_SCENARIOS,
    EnvironmentConditions,
    format_webcam_validation_report_markdown,
    record_webcam_validation_session,
    run_webcam_validation_suite,
)


PROJECT_ROOT = Path(__file__).resolve().parents[2]
DEFAULT_SCENE_XML = PROJECT_ROOT / "assets" / "unitree_g1" / "scene_with_revo_hands.xml"
DEFAULT_POSE_MODEL_LITE = PROJECT_ROOT / "assets" / "models" / "pose_landmarker_lite.task"
DEFAULT_POSE_MODEL_FULL = PROJECT_ROOT / "assets" / "models" / "pose_landmarker_full.task"
DEFAULT_POSE_MODEL = DEFAULT_POSE_MODEL_LITE if DEFAULT_POSE_MODEL_LITE.exists() else DEFAULT_POSE_MODEL_FULL
DEFAULT_HAND_MODEL = PROJECT_ROOT / "assets" / "models" / "hand_landmarker.task"


def should_render_visuals(headless: bool, output_video: Path | None) -> bool:
    """Returns True only when a live display window or video export actually requires rendered frames."""
    return (not bool(headless)) or (output_video is not None)


class _AsyncVideoWriter:
    """Non-blocking background MP4 writer so disk encoding does not stall real-time control loops."""

    def __init__(self, path: Path, fps: float, frame_size: tuple[int, int]) -> None:
        path.parent.mkdir(parents=True, exist_ok=True)
        fourcc = cv2.VideoWriter_fourcc(*"mp4v")
        self._writer = cv2.VideoWriter(str(path), fourcc, float(fps), frame_size)
        self._queue: queue.Queue[np.ndarray | None] = queue.Queue(maxsize=4)
        self._stopped = False
        self.dropped_writes = 0
        self._thread = threading.Thread(target=self._loop, name="async_mp4_writer", daemon=True)
        self._thread.start()

    def write(self, frame: np.ndarray) -> None:
        if self._stopped:
            return
        try:
            self._queue.put_nowait(frame.copy())
        except queue.Full:
            self.dropped_writes += 1

    def _loop(self) -> None:
        while True:
            item = self._queue.get()
            if item is None:
                break
            self._writer.write(item)

    def release(self) -> None:
        if self._stopped:
            return
        self._stopped = True
        try:
            self._queue.put(None, timeout=0.5)
        except queue.Full:
            try:
                _ = self._queue.get_nowait()
                self._queue.put_nowait(None)
            except Exception:  # noqa: BLE001
                pass
        self._thread.join(timeout=2.0)
        self._writer.release()


class _LatestCameraReader:
    """Continuously drains a live webcam or IP stream using a new-frame Event to prevent duplicate-frame spin-waiting."""

    def __init__(self, cap: cv2.VideoCapture) -> None:
        self._cap = cap
        self._lock = threading.Lock()
        self._new_frame_event = threading.Event()
        self._frame: np.ndarray | None = None
        self._timestamp: float = time.perf_counter()
        self._frame_seq: int = 0
        self._last_read_seq: int = 0
        self._dropped_frames: int = 0
        self._ok = False
        self._stopped = False

        ok, frame = self._cap.read()
        if ok:
            self._ok = True
            self._frame = frame
            self._timestamp = time.perf_counter()
            self._frame_seq = 1
            self._new_frame_event.set()

        self._thread = threading.Thread(target=self._loop, daemon=True)
        self._thread.start()

    @property
    def captured_frames(self) -> int:
        with self._lock:
            return int(self._frame_seq)

    @property
    def dropped_frames(self) -> int:
        with self._lock:
            return int(self._dropped_frames)

    def _loop(self) -> None:
        while not self._stopped:
            ok, frame = self._cap.read()
            now = time.perf_counter()
            with self._lock:
                self._ok = ok
                if ok:
                    self._frame = frame
                    self._timestamp = now
                    self._frame_seq += 1
                    self._new_frame_event.set()
            if not ok:
                self._new_frame_event.set()
                break

    def read(self, timeout: float = 0.25) -> tuple[bool, np.ndarray | None, float]:
        """Waits for the next distinct camera frame (up to `timeout` seconds) and returns (ok, frame, capture_time)."""
        self._new_frame_event.wait(timeout=timeout)
        with self._lock:
            self._new_frame_event.clear()
            if self._frame_seq > self._last_read_seq + 1:
                self._dropped_frames += self._frame_seq - self._last_read_seq - 1
            if self._frame_seq > 0:
                self._last_read_seq = self._frame_seq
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


def build_arg_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(
        description="Real-Time Human-to-Humanoid Synchronous Imitation Pipeline (Revo 5-Finger)."
    )
    source = parser.add_mutually_exclusive_group()
    source.add_argument(
        "--camera",
        type=int,
        default=0,
        help="Live webcam device index (default: 0, e.g. laptop or USB phone webcam).",
    )
    source.add_argument(
        "--video",
        type=str,
        default=None,
        help="Path to an input video file or phone IP camera stream URL (e.g. http://192.168.1.5:8080/video).",
    )
    source.add_argument(
        "--replay-episode",
        type=Path,
        default=None,
        help="Offline replay of a recorded `.npz` episode file through retargeter, controller, and MuJoCo.",
    )
    parser.add_argument(
        "--scene-xml",
        type=Path,
        default=DEFAULT_SCENE_XML,
        help="Path to Revo 5-finger humanoid MuJoCo scene XML.",
    )
    parser.add_argument("--pose-model", type=Path, default=DEFAULT_POSE_MODEL)
    parser.add_argument("--hand-model", type=Path, default=DEFAULT_HAND_MODEL)
    parser.add_argument("--no-hands", action="store_true", help="Disable hand tracking.")
    parser.add_argument(
        "--hand-stride",
        type=int,
        default=2,
        help="Run hand landmark detection every Nth frame (default: 2).",
    )
    parser.add_argument(
        "--no-async-hands",
        action="store_true",
        help="Disable asynchronous HandLandmarker worker on live camera streams.",
    )
    parser.add_argument(
        "--render-stride",
        type=int,
        default=0,
        help="Refresh MuJoCo offscreen render every N frames (0 = auto: 2 for live streams, 1 for offline).",
    )
    parser.add_argument(
        "--no-mirror-robot",
        action="store_true",
        help="Use anatomical left=left mapping instead of mirror mode.",
    )
    parser.add_argument(
        "--torso-head-assist",
        action="store_true",
        help="Optional bounded waist_yaw assist when human head turns (G1 has no actuated neck joints).",
    )
    parser.add_argument(
        "--camera-preset",
        choices=list(CAMERA_PRESETS.keys()),
        default="front_34",
        help="Initial MuJoCo camera preset.",
    )
    parser.add_argument("--width", type=int, default=640, help="Panel width per view.")
    parser.add_argument("--height", type=int, default=480, help="Panel height.")
    parser.add_argument("--headless", action="store_true", help="Disable OpenCV live display window.")
    parser.add_argument(
        "--voice",
        action="store_true",
        help="Enable live background voice command listener during webcam imitation (wave, raise hand, greet, stop, cancel).",
    )
    parser.add_argument(
        "--voice-config",
        type=Path,
        default=Path("config/voice.yaml"),
        help="Path to voice YAML config when `--voice` is enabled.",
    )
    parser.add_argument(
        "--voice-device",
        type=str,
        default=None,
        help="Microphone device index or name substring when `--voice` is enabled.",
    )
    parser.add_argument(
        "--max-frames",
        type=int,
        default=0,
        help="Stop after N frames (0 = run until quit or video ends).",
    )
    parser.add_argument(
        "--output-video",
        type=Path,
        default=None,
        help="Optional path to save side-by-side output MP4.",
    )
    parser.add_argument(
        "--save-trajectory",
        type=Path,
        default=None,
        help="Optional path to save synchronized `.npz` episode dataset.",
    )
    parser.add_argument(
        "--plot-trajectory",
        type=Path,
        default=None,
        help="Optional path to save a 4-panel PNG plot comparing Desired vs. Filtered vs. Actual joint trajectories.",
    )
    parser.add_argument(
        "--train-bc",
        type=Path,
        nargs="+",
        default=None,
        help="Train and evaluate a Behavior Cloning v1 policy from dataset directory(s) or `.npz` episode file(s).",
    )
    parser.add_argument(
        "--bc-policy",
        type=Path,
        default=None,
        help="Path to save/load a BehavioralCloningPolicy `.npz` checkpoint.",
    )
    parser.add_argument(
        "--bc-report-json",
        type=Path,
        default=None,
        help="Optional path to export Behavior Cloning v1 experiment report as JSON.",
    )
    parser.add_argument(
        "--bc-report-md",
        type=Path,
        default=None,
        help="Optional path to export Behavior Cloning v1 experiment report as Markdown.",
    )
    parser.add_argument(
        "--bc-plot",
        type=Path,
        default=None,
        help="Optional path to save the 4-panel Behavior Cloning v1 evaluation PNG dashboard.",
    )
    parser.add_argument(
        "--bc-hidden-dims",
        type=int,
        nargs="+",
        default=[128, 64],
        help="Hidden layer sizes for Behavior Cloning v1 MLP (default: 128 64).",
    )
    parser.add_argument(
        "--bc-epochs",
        type=int,
        default=120,
        help="Maximum training epochs for Behavior Cloning v1 (default: 120).",
    )
    parser.add_argument(
        "--train-bc-v2",
        type=Path,
        nargs="+",
        default=None,
        help="Train and evaluate Temporal Behavior Cloning v2 (Causal TCN) vs BC v1 on multi-episode dataset(s).",
    )
    parser.add_argument(
        "--bc-v2-policy",
        type=Path,
        default=None,
        help="Path to save/load TemporalConvNetBCPolicy `.npz` checkpoint.",
    )
    parser.add_argument(
        "--bc-v2-window",
        type=int,
        default=4,
        help="Causal temporal window size K for Temporal BC v2 (default: 4).",
    )
    parser.add_argument(
        "--bc-v2-noise-std",
        type=float,
        default=0.015,
        help="3D landmark Gaussian noise augmentation std in meters for Temporal BC v2 (default: 0.015).",
    )
    parser.add_argument(
        "--bc-v2-report-json",
        type=Path,
        default=None,
        help="Optional path to export Temporal BC v2 comparative report as JSON.",
    )
    parser.add_argument(
        "--bc-v2-report-md",
        type=Path,
        default=None,
        help="Optional path to export Temporal BC v2 comparative report as Markdown.",
    )
    parser.add_argument(
        "--bc-v2-plot",
        type=Path,
        default=None,
        help="Optional path to save the 6-panel Temporal BC v2 vs BC v1 evaluation PNG dashboard.",
    )
    parser.add_argument(
        "--run-benchmark",
        action="store_true",
        help="Run the 15-scenario automated motion reliability benchmark suite (no webcam required).",
    )
    parser.add_argument(
        "--benchmark-json",
        type=Path,
        default=None,
        help="Optional path to export benchmark results as JSON.",
    )
    parser.add_argument(
        "--benchmark-csv",
        type=Path,
        default=None,
        help="Optional path to export benchmark results as CSV.",
    )
    parser.add_argument(
        "--benchmark-report",
        type=Path,
        default=None,
        help="Optional path to export readable Markdown benchmark report.",
    )
    parser.add_argument(
        "--dataset-dir",
        type=Path,
        default=None,
        help="Optional root directory for multi-episode DemonstrationDatasetManager storage & manifest.",
    )
    parser.add_argument(
        "--task-label",
        type=str,
        default="free_imitation",
        help="Task or movement label stored in recorded demonstration episode metadata.",
    )
    parser.add_argument(
        "--validate-episode",
        type=Path,
        default=None,
        help="Validate and quality-score an existing `.npz` episode file and exit.",
    )
    parser.add_argument(
        "--export-dataset",
        type=Path,
        default=None,
        help="Export accepted episodes from `--dataset-dir` into a curated export directory.",
    )
    parser.add_argument(
        "--overwrite-export",
        action="store_true",
        help="Explicitly authorize replacing an existing `--export-dataset` directory.",
    )
    parser.add_argument(
        "--curate-sessions",
        type=Path,
        nargs="+",
        default=None,
        help="Segment and replay recorded human demonstration `.npz` session(s) into a validated Schema v2.0 multi-episode dataset.",
    )
    parser.add_argument(
        "--analyze-dataset",
        type=Path,
        default=None,
        help="Run Dataset Readiness Audit & Demonstration Analytics on a dataset directory or episode `.npz`.",
    )
    parser.add_argument(
        "--readiness-json",
        type=Path,
        default=None,
        help="Optional path to export Dataset Readiness Audit report as JSON.",
    )
    parser.add_argument(
        "--readiness-report",
        type=Path,
        default=None,
        help="Optional path to export Dataset Readiness Audit report as Markdown.",
    )
    parser.add_argument(
        "--split-manifest",
        type=Path,
        default=None,
        help="Optional path to export leakage-free train/val/test episode split manifest as JSON.",
    )
    parser.add_argument(
        "--readiness-plot",
        type=Path,
        default=None,
        help="Optional path to save the 6-panel Dataset Readiness & Demonstration Analytics PNG dashboard.",
    )
    parser.add_argument(
        "--evaluate-policy",
        type=Path,
        default=None,
        help="Run the 3-system Policy Evaluation, Robustness Testing & Comparative Benchmark on a pre-trained BC policy `.npz` checkpoint.",
    )
    parser.add_argument(
        "--eval-dataset",
        type=Path,
        default=None,
        help="Dataset directory or `.npz` episode(s) to evaluate `--evaluate-policy` on (default: outputs/demo_dataset_curated).",
    )
    parser.add_argument(
        "--eval-report-json",
        type=Path,
        default=None,
        help="Optional path to export Policy Comparative Benchmark report as JSON.",
    )
    parser.add_argument(
        "--eval-report-md",
        type=Path,
        default=None,
        help="Optional path to export Policy Comparative Benchmark report as Markdown.",
    )
    parser.add_argument(
        "--eval-plot",
        type=Path,
        default=None,
        help="Optional path to save the 6-panel Policy Comparative Benchmark PNG dashboard.",
    )
    parser.add_argument(
        "--diagnose-hand-jitter",
        action="store_true",
        help="Run the Hand & Finger Jitter Diagnosis, Per-Joint Instrumentation, and Before-vs-After Stabilization Benchmark.",
    )
    parser.add_argument(
        "--hand-jitter-json",
        type=Path,
        default=None,
        help="Optional path to export Hand Jitter Diagnosis & Stabilization report as JSON.",
    )
    parser.add_argument(
        "--hand-jitter-md",
        type=Path,
        default=None,
        help="Optional path to export Hand Jitter Diagnosis & Stabilization report as Markdown.",
    )
    parser.add_argument(
        "--hand-jitter-plot",
        type=Path,
        default=None,
        help="Optional path to save the Hand Jitter Stabilization PNG dashboard.",
    )
    parser.add_argument(
        "--hand-jitter-seeds",
        type=str,
        default=None,
        help="Optional comma-separated deterministic random seeds for the hand jitter benchmark (default: 42,101,202,303,404).",
    )
    parser.add_argument(
        "--record-webcam-validation",
        action="store_true",
        help="Record a synchronized real-world webcam validation session (raw video + Schema v2.0 episode + telemetry).",
    )
    parser.add_argument(
        "--run-webcam-validation",
        action="store_true",
        help="Evaluate recorded real-world webcam validation sessions across Non-learning IK, BC v1, and Temporal BC v2.",
    )
    parser.add_argument(
        "--validation-dir",
        type=Path,
        default=None,
        help="Root directory for recorded webcam validation sessions (default: outputs/webcam_validation/sessions).",
    )
    parser.add_argument(
        "--validation-episodes",
        type=Path,
        nargs="+",
        default=None,
        help="Optional held-out real webcam `.npz` episode file(s) to include in `--run-webcam-validation`.",
    )
    parser.add_argument(
        "--validation-scenario",
        choices=list(WEBCAM_VALIDATION_SCENARIOS.keys()),
        default="A_stationary_hand",
        help="Scenario ID for `--record-webcam-validation` (A_stationary_hand, B_dynamic_movement, C_tracking_loss, D_environmental_robustness).",
    )
    parser.add_argument(
        "--validation-subscenario",
        type=str,
        default="default",
        help="Sub-scenario label for `--record-webcam-validation` (e.g., finger_open_close, wrist_rotation, low_lighting).",
    )
    parser.add_argument(
        "--validation-duration",
        type=float,
        default=None,
        help="Target recording duration in seconds for `--record-webcam-validation` (defaults to scenario recommendation).",
    )
    parser.add_argument("--env-distance", type=str, default="nominal_0.6m", help="Camera distance metadata label.")
    parser.add_argument("--env-lighting", type=str, default="indoor_standard", help="Lighting condition metadata label.")
    parser.add_argument("--env-orientation", type=str, default="palm_facing_camera", help="Hand orientation metadata label.")
    parser.add_argument("--env-speed", type=str, default="nominal", help="Movement speed metadata label.")
    parser.add_argument("--validation-report-json", type=Path, default=None, help="Output JSON path for webcam validation report.")
    parser.add_argument("--validation-report-md", type=Path, default=None, help="Output Markdown path for webcam validation report.")
    parser.add_argument("--validation-plot", type=Path, default=None, help="Output 6-panel PNG dashboard for webcam validation.")
    parser.add_argument(
        "--ego-pip",
        action="store_true",
        help="Show the binocular egocentric head-camera Picture-in-Picture overlay (or press 'e' live).",
    )
    parser.add_argument(
        "--gl",
        choices=["auto", "egl", "glfw", "osmesa"],
        default="auto",
        help="MuJoCo OpenGL backend (default: auto).",
    )
    return parser


def main(argv: list[str] | None = None) -> int:
    args = build_arg_parser().parse_args(argv)
    show_ego_pip = bool(args.ego_pip)

    if args.gl != "auto":
        os.environ["MUJOCO_GL"] = args.gl
    elif "MUJOCO_GL" not in os.environ:
        os.environ["MUJOCO_GL"] = "egl"

    if args.record_webcam_validation:
        val_root = args.validation_dir or (PROJECT_ROOT / "outputs" / "webcam_validation" / "sessions")
        bcv2_ckpt = args.bc_v2_policy or (PROJECT_ROOT / "outputs" / "bc_v2_temporal_policy.npz")
        cam_src: int | str = args.video if args.video is not None else args.camera
        env_cond = EnvironmentConditions(
            camera_source=f"webcam:{cam_src}" if isinstance(cam_src, int) else str(cam_src),
            camera_distance=args.env_distance,
            lighting=args.env_lighting,
            hand_orientation=args.env_orientation,
            movement_speed=args.env_speed,
            resolution_wh=(args.width, args.height),
            mirror_mode=not args.no_mirror_robot,
        )
        sess_meta = record_webcam_validation_session(
            output_root=val_root,
            scenario_id=args.validation_scenario,
            sub_scenario=args.validation_subscenario,
            scene_xml_path=args.scene_xml,
            pose_model_path=args.pose_model,
            hand_model_path=args.hand_model,
            bc_v2_checkpoint_path=bcv2_ckpt if bcv2_ckpt.exists() else None,
            camera_source=cam_src,
            duration_s=args.validation_duration,
            width=args.width,
            height=args.height,
            hand_stride=args.hand_stride,
            mirror_robot=not args.no_mirror_robot,
            headless=args.headless,
            environment=env_cond,
        )
        print(
            f"[Webcam Validation Recording] session={sess_meta.session_id} | "
            f"scenario={sess_meta.scenario_id}/{sess_meta.sub_scenario} | "
            f"status={sess_meta.trial_status} | frames={sess_meta.frame_count} | "
            f"duration={sess_meta.actual_duration_s:.2f}s | valid={sess_meta.episode_valid}"
        )
        if sess_meta.failure_reason:
            print(f"  Note/Failure: {sess_meta.failure_reason}")
        return 0 if sess_meta.trial_status == "completed" else 1

    if args.run_webcam_validation:
        val_root = args.validation_dir or (PROJECT_ROOT / "outputs" / "webcam_validation" / "sessions")
        out_wv_json = args.validation_report_json or (PROJECT_ROOT / "outputs" / "webcam_validation_report.json")
        out_wv_md = args.validation_report_md or (PROJECT_ROOT / "outputs" / "webcam_validation_report.md")
        out_wv_plot = args.validation_plot or (PROJECT_ROOT / "outputs" / "webcam_validation_dashboard.png")
        bcv1_ckpt = args.bc_policy or (PROJECT_ROOT / "outputs" / "bc_v1_multiep_policy.npz")
        bcv2_ckpt = args.bc_v2_policy or (PROJECT_ROOT / "outputs" / "bc_v2_temporal_policy.npz")
        wv_rep = run_webcam_validation_suite(
            scene_xml_path=args.scene_xml,
            project_root=PROJECT_ROOT,
            sessions_root=val_root if val_root.exists() else None,
            extra_episode_paths=args.validation_episodes,
            bc_v1_checkpoint_path=bcv1_ckpt if bcv1_ckpt.exists() else None,
            bc_v2_checkpoint_path=bcv2_ckpt if bcv2_ckpt.exists() else None,
            output_json=out_wv_json,
            output_md=out_wv_md,
            output_plot_png=out_wv_plot,
        )
        print(format_webcam_validation_report_markdown(wv_rep))
        print(f"[Saved Webcam Validation JSON]     {out_wv_json}")
        print(f"[Saved Webcam Validation Markdown] {out_wv_md}")
        print(f"[Saved Webcam Validation Plot PNG] {out_wv_plot}")
        return 0

    if args.run_benchmark:
        out_json = args.benchmark_json or (PROJECT_ROOT / "outputs" / "motion_reliability_benchmark.json")
        out_csv = args.benchmark_csv or (PROJECT_ROOT / "outputs" / "motion_reliability_benchmark.csv")
        out_md = args.benchmark_report or (PROJECT_ROOT / "outputs" / "motion_reliability_benchmark.md")
        rep = run_motion_reliability_benchmark(
            args.scene_xml,
            seed=42,
            output_json=out_json,
            output_csv=out_csv,
            output_md=out_md,
        )
        print(format_benchmark_report_text(rep))
        print(f"[Saved Benchmark JSON]     {out_json}")
        print(f"[Saved Benchmark CSV]      {out_csv}")
        print(f"[Saved Benchmark Markdown] {out_md}")
        return 0

    if args.validate_episode is not None:
        val_rep = EpisodeValidator().validate(args.validate_episode)
        qual_rep = DemonstrationQualityAssessor().assess(args.validate_episode, validation_report=val_rep)
        print(
            f"[Episode Validation] {args.validate_episode} | schema=v{val_rep.schema_version} | "
            f"valid={val_rep.is_valid} | frames={val_rep.num_frames} | duration={val_rep.duration_s:.2f}s | "
            f"quality={qual_rep.classification.upper()} ({qual_rep.overall_score:.1f}/100)"
        )
        if val_rep.errors:
            print(f"  Errors   : {val_rep.errors}")
        if val_rep.warnings:
            print(f"  Warnings : {val_rep.warnings}")
        if qual_rep.critical_failures:
            print(f"  Failures : {qual_rep.critical_failures}")
        if qual_rep.review_reasons:
            print(f"  Review   : {qual_rep.review_reasons}")
        return 0 if val_rep.is_valid else 1

    if args.curate_sessions is not None:
        ds_root = args.dataset_dir or (PROJECT_ROOT / "outputs" / "demo_dataset")
        exp_root = args.export_dataset or (PROJECT_ROOT / "outputs" / "demo_dataset_curated")
        res = replay_and_curate_recorded_sessions_to_v2(
            args.curate_sessions,
            dataset_dir=ds_root,
            export_dir=exp_root,
            scene_xml_path=args.scene_xml,
        )
        print(
            f"[Curated Multi-Episode Dataset] registered={res['registered_count']} | "
            f"dataset_dir={ds_root} | export_dir={exp_root}"
        )
        if args.analyze_dataset is None:
            return 0

    if args.export_dataset is not None and args.video is None and args.replay_episode is None and args.curate_sessions is None:
        ds_root = args.dataset_dir or (PROJECT_ROOT / "outputs" / "dataset")
        mgr = DemonstrationDatasetManager(ds_root)
        exp_manifest = mgr.export_accepted_dataset(
            args.export_dataset,
            allow_overwrite=bool(args.overwrite_export),
        )
        print(
            f"[Exported Curated Dataset] {args.export_dataset} | "
            f"accepted_episodes={exp_manifest['exported_episodes_count']} | "
            f"frames={exp_manifest['exported_frames_count']}"
        )
        return 0

    sim = UnitreeG1Simulator(
        args.scene_xml,
        render_width=args.width,
        render_height=args.height,
        camera_preset=args.camera_preset,
    )
    retargeter = UnitreeG1Retargeter(
        sim.model,
        ik_iterations=12,
        mirror_robot=not args.no_mirror_robot,
        enable_torso_head_assist=bool(args.torso_head_assist),
    )

    if args.analyze_dataset is not None:
        out_r_json = args.readiness_json or (PROJECT_ROOT / "outputs" / "dataset_readiness_report.json")
        out_r_md = args.readiness_report or (PROJECT_ROOT / "outputs" / "dataset_readiness_report.md")
        out_split = args.split_manifest or (PROJECT_ROOT / "outputs" / "dataset_split_manifest.json")
        out_plot = args.readiness_plot or (PROJECT_ROOT / "outputs" / "dataset_readiness_dashboard.png")
        audit_rep = analyze_dataset_readiness(
            args.analyze_dataset,
            joint_names=retargeter.joint_names,
            lower_limits=retargeter.lower_limits,
            upper_limits=retargeter.upper_limits,
            seed=42,
            output_json=out_r_json,
            output_md=out_r_md,
            output_split_json=out_split,
            output_plot_png=out_plot,
        )
        print(format_readiness_report_markdown(audit_rep))
        print(f"[Saved Readiness JSON]      {out_r_json}")
        print(f"[Saved Readiness Markdown]  {out_r_md}")
        print(f"[Saved Split Manifest JSON] {out_split}")
        print(f"[Saved Readiness Dashboard] {out_plot}")
        sim.close()
        return 0

    if args.train_bc:
        out_bc = args.bc_policy or (PROJECT_ROOT / "outputs" / "bc_v1_policy.npz")
        out_bc_json = args.bc_report_json or (PROJECT_ROOT / "outputs" / "bc_v1_experiment_report.json")
        out_bc_md = args.bc_report_md or (PROJECT_ROOT / "outputs" / "bc_v1_experiment_report.md")
        out_bc_plot = args.bc_plot or (PROJECT_ROOT / "outputs" / "bc_v1_evaluation_dashboard.png")
        bc_cfg = BCTrainingConfig(
            hidden_dims=tuple(int(h) for h in args.bc_hidden_dims),
            max_epochs=int(args.bc_epochs),
            seed=42,
        )
        bc_pol, bc_exp = run_bc_v1_experiment(
            args.train_bc,
            scene_xml_path=args.scene_xml,
            config=bc_cfg,
            policy_out_path=out_bc,
            report_json_path=out_bc_json,
            report_md_path=out_bc_md,
            plot_png_path=out_bc_plot,
        )
        print(format_bc_experiment_report_markdown(bc_exp))
        print(f"[Saved BC v1 Checkpoint]    {out_bc}")
        print(f"[Saved BC v1 Config JSON]   {out_bc.with_suffix('.config.json')}")
        print(f"[Saved BC v1 History JSON]  {out_bc.with_suffix('.history.json')}")
        print(f"[Saved BC v1 Report JSON]   {out_bc_json}")
        print(f"[Saved BC v1 Report MD]     {out_bc_md}")
        print(f"[Saved BC v1 Eval Plot PNG] {out_bc_plot}")
        if args.video is None and args.replay_episode is None:
            sim.close()
            return 0

    if args.train_bc_v2:
        out_v1_multi = PROJECT_ROOT / "outputs" / "bc_v1_multiep_policy.npz"
        out_v2 = args.bc_v2_policy or (PROJECT_ROOT / "outputs" / "bc_v2_temporal_policy.npz")
        out_v2_json = args.bc_v2_report_json or (PROJECT_ROOT / "outputs" / "bc_v2_comparative_report.json")
        out_v2_md = args.bc_v2_report_md or (PROJECT_ROOT / "outputs" / "bc_v2_comparative_report.md")
        out_v2_plot = args.bc_v2_plot or (PROJECT_ROOT / "outputs" / "bc_v2_evaluation_dashboard.png")
        v1_cfg = BCTrainingConfig(
            hidden_dims=tuple(int(h) for h in args.bc_hidden_dims),
            max_epochs=int(args.bc_epochs),
            seed=42,
        )
        v2_cfg = BCv2TrainingConfig(
            window_size=int(args.bc_v2_window),
            landmark_noise_std_m=float(args.bc_v2_noise_std),
            max_epochs=int(args.bc_epochs),
            seed=42,
        )
        _, _, v2_rep = run_temporal_bc_v2_experiment(
            args.train_bc_v2,
            scene_xml_path=args.scene_xml,
            v1_config=v1_cfg,
            v2_config=v2_cfg,
            v1_policy_out_path=out_v1_multi,
            v2_policy_out_path=out_v2,
            report_json_path=out_v2_json,
            report_md_path=out_v2_md,
            plot_png_path=out_v2_plot,
        )
        print(format_temporal_bc_v2_report_markdown(v2_rep))
        print(f"[Saved Multi-Ep BC v1 Checkpoint] {out_v1_multi}")
        print(f"[Saved Temporal BC v2 Checkpoint] {out_v2}")
        print(f"[Saved Temporal BC v2 Config]     {out_v2.with_suffix('.config.json')}")
        print(f"[Saved Temporal BC v2 History]    {out_v2.with_suffix('.history.json')}")
        print(f"[Saved Temporal BC v2 JSON]       {out_v2_json}")
        print(f"[Saved Temporal BC v2 Markdown]   {out_v2_md}")
        print(f"[Saved Temporal BC v2 Plot PNG]   {out_v2_plot}")
        if args.video is None and args.replay_episode is None:
            sim.close()
            return 0

    if args.evaluate_policy is not None:
        eval_ds = args.eval_dataset or (PROJECT_ROOT / "outputs" / "demo_dataset_curated")
        out_eval_json = args.eval_report_json or (PROJECT_ROOT / "outputs" / "policy_comparative_benchmark.json")
        out_eval_md = args.eval_report_md or (PROJECT_ROOT / "outputs" / "policy_comparative_benchmark.md")
        out_eval_plot = args.eval_plot or (PROJECT_ROOT / "outputs" / "policy_comparative_dashboard.png")
        eval_cfg = PolicyEvalBenchmarkConfig(seed=42)
        eval_rep = run_policy_comparative_benchmark(
            eval_ds,
            bc_checkpoint_path=args.evaluate_policy,
            scene_xml_path=args.scene_xml,
            config=eval_cfg,
            output_json=out_eval_json,
            output_md=out_eval_md,
            output_plot_png=out_eval_plot,
        )
        print(format_policy_benchmark_report_markdown(eval_rep))
        print(f"[Saved Policy Benchmark JSON]     {out_eval_json}")
        print(f"[Saved Policy Benchmark Markdown] {out_eval_md}")
        print(f"[Saved Policy Benchmark Plot PNG] {out_eval_plot}")
        sim.close()
        return 0

    if args.diagnose_hand_jitter:
        out_hj_json = args.hand_jitter_json or (PROJECT_ROOT / "outputs" / "hand_jitter_diagnosis_report.json")
        out_hj_md = args.hand_jitter_md or (PROJECT_ROOT / "outputs" / "hand_jitter_diagnosis_report.md")
        out_hj_plot = args.hand_jitter_plot or (PROJECT_ROOT / "outputs" / "hand_jitter_diagnosis_dashboard.png")
        bcv2_ckpt = args.bc_v2_policy or (PROJECT_ROOT / "outputs" / "bc_v2_temporal_policy.npz")
        hj_seeds = (
            [int(tok.strip()) for tok in args.hand_jitter_seeds.split(",") if tok.strip()]
            if args.hand_jitter_seeds
            else None
        )
        hj_rep = run_hand_jitter_diagnostic_and_stabilization_benchmark(
            args.scene_xml,
            bc_v2_checkpoint_path=bcv2_ckpt if bcv2_ckpt.exists() else None,
            seeds=hj_seeds,
            output_json=out_hj_json,
            output_md=out_hj_md,
            output_plot_png=out_hj_plot,
        )
        print(format_hand_jitter_report_markdown(hj_rep))
        print(f"[Saved Hand Jitter JSON]     {out_hj_json}")
        print(f"[Saved Hand Jitter Markdown] {out_hj_md}")
        print(f"[Saved Hand Jitter Plot PNG] {out_hj_plot}")
        sim.close()
        return 0

    active_bc: BehavioralCloningPolicy | TemporalConvNetBCPolicy | None = None
    ckpt_to_load = args.bc_v2_policy if (args.bc_v2_policy is not None and args.bc_v2_policy.exists()) else args.bc_policy
    if ckpt_to_load is not None and ckpt_to_load.exists():
        d_ck = np.load(ckpt_to_load, allow_pickle=False)
        if "policy_version" in d_ck and str(d_ck["policy_version"]) == "bc_v2_tcn":
            active_bc = TemporalConvNetBCPolicy.load(ckpt_to_load)
        else:
            active_bc = BehavioralCloningPolicy.load(ckpt_to_load)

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
    metrics_tracker = MetricsTracker(window_size=60)
    hand_diag = HandTrackingDiagnostics()
    feas_diag = RobotFeasibilityDiagnostics()

    voice_override = None
    voice_listener = None
    if args.voice:
        from imitation.voice_bridge import BackgroundVoiceListener, VoiceCommandOverrideController
        from voice import VoiceConfig

        vcfg_path = args.voice_config if args.voice_config.is_absolute() else (PROJECT_ROOT / args.voice_config)
        vcfg = VoiceConfig.from_file(vcfg_path) if vcfg_path.exists() else VoiceConfig()
        raw_vdev = args.voice_device.strip() if args.voice_device is not None else None
        vdev_sel: int | str | None = int(raw_vdev) if (raw_vdev and raw_vdev.isdigit()) else raw_vdev
        voice_override = VoiceCommandOverrideController(
            joint_names=retargeter.joint_names,
            neutral_q=init_q,
            lower_limits=retargeter.lower_limits,
            upper_limits=retargeter.upper_limits,
            min_transcription_confidence=vcfg.min_transcription_confidence,
            min_parse_confidence=vcfg.min_parse_confidence,
        )
        voice_listener = BackgroundVoiceListener(voice_override, vcfg, device=vdev_sel)
        voice_listener.start()

    cap: cv2.VideoCapture | None = None
    live_reader: _LatestCameraReader | None = None
    tracker: PoseHandTracker | None = None
    video_fps: float = 30.0
    is_live_stream = False
    replay_data: dict[str, np.ndarray] | None = None

    if args.replay_episode is not None:
        if not args.replay_episode.exists():
            sim.close()
            raise FileNotFoundError(f"Replay episode file not found: {args.replay_episode}")
        replay_data = dict(np.load(args.replay_episode, allow_pickle=False))
    else:
        src = args.video if args.video is not None else args.camera
        is_live_stream = args.video is None or str(args.video).startswith(
            ("http://", "https://", "rtsp://")
        ) or (isinstance(src, str) and src.startswith("/dev/video"))
        cap = cv2.VideoCapture(src)
        if not cap.isOpened():
            sim.close()
            raise RuntimeError(f"Could not open webcam or video source: {src}")

        if is_live_stream:
            cv2.setNumThreads(1)
            if args.video is None:
                cap.set(cv2.CAP_PROP_FOURCC, cv2.VideoWriter_fourcc(*"MJPG"))
                cap.set(cv2.CAP_PROP_FRAME_WIDTH, args.width)
                cap.set(cv2.CAP_PROP_FRAME_HEIGHT, args.height)
            cap.set(cv2.CAP_PROP_BUFFERSIZE, 1)
            live_reader = _LatestCameraReader(cap)
        else:
            fps_prop = float(cap.get(cv2.CAP_PROP_FPS))
            video_fps = fps_prop if 5.0 <= fps_prop <= 240.0 else 30.0

        tracker = PoseHandTracker(
            args.pose_model,
            args.hand_model,
            enable_hands=not args.no_hands,
            hand_stride=args.hand_stride,
            async_hands=(is_live_stream and not args.no_async_hands),
        )

    needs_render = should_render_visuals(args.headless, args.output_video)
    render_stride = int(args.render_stride) if int(args.render_stride) > 0 else (2 if is_live_stream else 1)
    if needs_render:
        sim.warmup_renderer()

    recorder: TrajectoryRecorder | None = (
        TrajectoryRecorder(
            joint_names=retargeter.joint_names,
            task_label=args.task_label,
        )
        if (args.save_trajectory is not None or args.plot_trajectory is not None or args.dataset_dir is not None)
        else None
    )
    is_recording = recorder is not None
    video_writer: _AsyncVideoWriter | None = None
    cached_robot_bgr: np.ndarray | None = None

    window_name = "Real-Time Synchronous Humanoid Mimicking (Revo 5-Finger)"
    frame_idx = 0
    t_start = time.perf_counter()
    prev_timestamp = -1e-3
    cached_stereo_ego: tuple[np.ndarray, np.ndarray] | None = None
    recording_feedback_banner: str | None = None

    try:
        while True:
            if args.max_frames > 0 and frame_idx >= args.max_frames:
                break

            t0 = time.perf_counter()
            if replay_data is not None:
                n_rep = len(replay_data["timestamps"])
                if frame_idx >= n_rep:
                    break
                timestamp = float(replay_data["timestamps"][frame_idx])
                p3d = replay_data["human_pose_3d"][frame_idx].astype(np.float64)
                pvis = (
                    replay_data["pose_visibility"][frame_idx].astype(np.float64)
                    if "pose_visibility" in replay_data
                    else np.ones(33, dtype=np.float64)
                )
                lh_obs = None
                if "left_hand_3d" in replay_data and np.all(np.isfinite(replay_data["left_hand_3d"][frame_idx])):
                    lh_obs = HandObservation(
                        handedness="left",
                        landmarks_2d=np.zeros((21, 3)),
                        landmarks_3d=replay_data["left_hand_3d"][frame_idx].astype(np.float64),
                        score=0.95,
                        timestamp=timestamp,
                    )
                rh_obs = None
                if "right_hand_3d" in replay_data and np.all(np.isfinite(replay_data["right_hand_3d"][frame_idx])):
                    rh_obs = HandObservation(
                        handedness="right",
                        landmarks_2d=np.zeros((21, 3)),
                        landmarks_3d=replay_data["right_hand_3d"][frame_idx].astype(np.float64),
                        score=0.95,
                        timestamp=timestamp,
                    )
                pose_ok = bool(np.all(np.isfinite(p3d)))
                pconf = (
                    replay_data["pose_confidence"][frame_idx].astype(np.float64)
                    if "pose_confidence" in replay_data
                    else pvis.copy()
                )
                obs = PerceptionResult(
                    pose_detected=pose_ok,
                    pose_2d=(
                        replay_data["human_pose_2d"][frame_idx].astype(np.float64)
                        if "human_pose_2d" in replay_data and np.all(np.isfinite(replay_data["human_pose_2d"][frame_idx]))
                        else None
                    ),
                    pose_3d=p3d if pose_ok else None,
                    pose_visibility=pvis,
                    pose_confidence=pconf,
                    left_hand=lh_obs,
                    right_hand=rh_obs,
                    occlusion_warning=bool(replay_data["occlusion_flag"][frame_idx]),
                    timestamp=timestamp,
                    tracking_valid=pose_ok,
                )
                replay_ep_id = str(replay_data["episode_id"]) if "episode_id" in replay_data else args.replay_episode.stem
                replay_schema = str(replay_data["schema_version"]) if "schema_version" in replay_data else "1.0"
                frame_bgr = np.full((args.height, args.width, 3), (28, 32, 40), dtype=np.uint8)
                cv2.putText(
                    frame_bgr,
                    f"OFFLINE EPISODE REPLAY ({replay_ep_id} | v{replay_schema} | Frame {frame_idx + 1}/{n_rep})",
                    (18, args.height // 2),
                    cv2.FONT_HERSHEY_SIMPLEX,
                    0.52,
                    (120, 225, 180),
                    2,
                    cv2.LINE_AA,
                )
                t_cap = time.perf_counter()
                t_perc = t_cap
            else:
                assert cap is not None and tracker is not None
                if live_reader is not None:
                    ok, raw_frame, cap_time = live_reader.read()
                    timestamp = max(cap_time - t_start, prev_timestamp + 1e-3)
                else:
                    ok, raw_frame = cap.read()
                    # Use true video frame timestamp (frame_idx / video_fps) instead of CPU processing wall-clock!
                    pos_msec = float(cap.get(cv2.CAP_PROP_POS_MSEC))
                    if pos_msec > 0.0 and (pos_msec / 1000.0) > prev_timestamp:
                        timestamp = pos_msec / 1000.0
                    else:
                        timestamp = frame_idx / video_fps
                if not ok or raw_frame is None:
                    break
                prev_timestamp = timestamp
                mirrored = is_live_stream and args.video is None
                frame_bgr = cv2.flip(raw_frame, 1) if mirrored else raw_frame
                t_cap = time.perf_counter()

                obs = tracker.process(frame_bgr, timestamp_ms=int(timestamp * 1000.0), mirrored=mirrored)
                t_perc = time.perf_counter()

            # Stage 1: Task-Space Retargeting (or Exact Recorded Trajectory Reference during Offline Replay)
            retarget_res = retargeter.retarget(obs)
            if replay_data is not None and "q_target" in replay_data:
                q_desired = replay_data["q_target"][frame_idx].astype(np.float64)
            elif active_bc is not None and obs.pose_3d is not None:
                lh_pts = obs.left_hand.landmarks_3d if obs.left_hand is not None else None
                rh_pts = obs.right_hand.landmarks_3d if obs.right_hand is not None else None
                prev_q = controller._q_actual if controller._q_actual is not None else init_q
                if isinstance(active_bc, TemporalConvNetBCPolicy):
                    l_sc = obs.left_hand.score if obs.left_hand is not None else 0.0
                    r_sc = obs.right_hand.score if obs.right_hand is not None else 0.0
                    q_desired = active_bc.predict(
                        obs.pose_3d,
                        obs.pose_confidence if obs.pose_confidence is not None else obs.pose_visibility,
                        lh_pts,
                        rh_pts,
                        prev_q,
                        timestamp=timestamp,
                        hand_scores=np.array([l_sc, r_sc]),
                        tracking_valid=obs.tracking_valid,
                    )
                else:
                    q_desired = active_bc.predict(obs.pose_3d, obs.pose_visibility, lh_pts, rh_pts, prev_q)
            else:
                q_desired = retarget_res.q_controlled
            t_ret = time.perf_counter()

            # On frame 0, snap trajectory generator, controller, and MuJoCo state to the initial human pose
            # so demonstrations do not start with an artificial neutral-to-human startup jump
            if frame_idx == 0:
                traj_gen.reset(q_desired, initial_t=timestamp)
                controller.reset(q_desired, initial_t=timestamp)
                sim.apply_controlled_joints(retargeter.qpos_indices, q_desired)

            # Stage 2: Feedback-Aware Adaptive Trajectory Generator & Safety Supervisor
            q_sim_curr, q_dot_sim_curr = sim.get_controlled_state(retargeter.qpos_indices)
            eff_joint_conf = retarget_res.joint_confidence
            eff_l_grip = retarget_res.left_grip_ratio
            eff_r_grip = retarget_res.right_grip_ratio
            eff_occlusion = obs.occlusion_warning
            if voice_override is not None:
                q_desired, voice_active, l_ov, r_ov = voice_override.apply_override(q_desired, q_sim_curr)
                if voice_active:
                    eff_joint_conf = np.ones_like(q_desired)
                    eff_occlusion = False
                    if l_ov is not None:
                        eff_l_grip = l_ov
                    if r_ov is not None:
                        eff_r_grip = r_ov

            traj_res = traj_gen.step(
                q_desired,
                timestamp=timestamp,
                confidence=eff_joint_conf,
                q_actual=q_sim_curr,
                v_actual=q_dot_sim_curr,
                ik_error_m=retarget_res.ik_position_error_m,
                occlusion_warning=eff_occlusion,
            )

            # Stage 3: Feedback-Aware Closed-Loop PD + Velocity Feedforward Controller
            ctrl_res = controller.step(
                traj_res.q_ref,
                timestamp=timestamp,
                v_commanded=traj_res.v_ref,
                q_measured=q_sim_curr,
                q_dot_measured=q_dot_sim_curr,
                q_raw_ik=q_desired,
            )
            t_ctrl = time.perf_counter()

            # Stage 4: MuJoCo Execution, Collision Check, and Optional Render
            force_tel = sim.apply_controlled_joints(
                retargeter.qpos_indices,
                ctrl_res.q_actual,
                q_dot_values=ctrl_res.q_dot_actual,
                ctrl_targets=ctrl_res.q_ctrl_target,
                lower_body_qpos_indices=retargeter.lower_body_qpos_indices,
                lower_body_q_values=retarget_res.q_lower_body,
                pelvis_z_offset=retarget_res.pelvis_z_offset,
                pelvis_xy_offset=retarget_res.pelvis_xy_offset,
                left_grip_ratio=eff_l_grip,
                right_grip_ratio=eff_r_grip,
                enforce_collision_guard=True,
            )
            robot_bgr: np.ndarray | None = None
            if needs_render:
                if (frame_idx % render_stride == 0) or (cached_robot_bgr is None):
                    cached_robot_bgr = sim.render_bgr()
                robot_bgr = cached_robot_bgr
                if show_ego_pip and (frame_idx % 3 == 0 or cached_stereo_ego is None):
                    cached_stereo_ego = sim.render_binocular_ego_bgr()
            t_sim = time.perf_counter()

            mean_conf = (
                float(np.mean(obs.pose_visibility))
                if obs.pose_visibility is not None
                else 0.0
            )
            hand_diag.update(obs)
            feas_diag.update(retarget_res)
            feas_limit_viol = (
                list(retarget_res.feasibility.joint_limit_violations)
                if retarget_res.feasibility is not None
                else []
            )
            combined_limit_warnings = list(dict.fromkeys(list(traj_res.clipped_joint_names) + feas_limit_viol))
            frame_metrics = metrics_tracker.update(
                timestamp=timestamp,
                q_actual=ctrl_res.q_actual,
                q_desired=q_desired,
                q_filtered=traj_res.q_ref,
                capture_ms=(t_cap - t0) * 1000.0,
                perception_ms=(t_perc - t_cap) * 1000.0,
                retarget_ms=(t_ret - t_perc) * 1000.0,
                control_ms=(t_ctrl - t_ret) * 1000.0,
                sim_render_ms=(t_sim - t_ctrl) * 1000.0,
                ik_position_error_m=retarget_res.ik_position_error_m,
                ik_orientation_error_rad=retarget_res.ik_orientation_error_rad,
                joint_limit_warnings=combined_limit_warnings,
                controller_saturation_ratio=ctrl_res.saturation_ratio,
                pose_detected=obs.pose_detected,
                left_hand_detected=obs.left_hand is not None,
                right_hand_detected=obs.right_hand is not None,
                mean_landmark_confidence=mean_conf,
                occlusion_warning=obs.occlusion_warning,
                collision_count=force_tel.self_collision_count,
                replan_event=traj_res.replan_event,
                rejected_target_event=traj_res.rejected_target_event,
                degradation_mode=traj_res.degradation_mode,
                max_velocity_limit=traj_gen.max_velocity,
                max_acceleration_limit=traj_gen.max_acceleration,
                left_grip_ratio=force_tel.left_grip_ratio,
                right_grip_ratio=force_tel.right_grip_ratio,
                left_force_n=force_tel.left_total_force_n,
                right_force_n=force_tel.right_total_force_n,
                left_sim_contact_n=force_tel.left_simulated_contact_force_n,
                right_sim_contact_n=force_tel.right_simulated_contact_force_n,
            )

            if is_recording and recorder is not None:
                recorder.append(
                    timestamp=timestamp,
                    frame_index=frame_idx,
                    control_timestamp=(
                        timestamp + (t_ctrl - t_ret)
                        if replay_data is not None
                        else t_ctrl - t_start
                    ),
                    pose_3d=obs.pose_3d,
                    pose_2d=obs.pose_2d,
                    pose_conf=obs.pose_confidence if obs.pose_confidence is not None else obs.pose_visibility,
                    pose_vis=obs.pose_visibility,
                    left_hand_pts=obs.left_hand.landmarks_3d if obs.left_hand is not None else None,
                    right_hand_pts=obs.right_hand.landmarks_3d if obs.right_hand is not None else None,
                    left_hand_score=obs.left_hand.score if obs.left_hand is not None else 0.0,
                    right_hand_score=obs.right_hand.score if obs.right_hand is not None else 0.0,
                    q_target=q_desired,
                    ik_error_m=retarget_res.ik_position_error_m,
                    ik_orientation_error_rad=retarget_res.ik_orientation_error_rad,
                    q_filtered=traj_res.q_ref,
                    v_ref=traj_res.v_ref,
                    a_ref=traj_res.a_ref,
                    j_ref=traj_res.j_ref,
                    q_ctrl_cmd=ctrl_res.q_ctrl_target,
                    applied_torques_nm=ctrl_res.applied_torques_nm,
                    q_actual=ctrl_res.q_actual,
                    q_dot_actual=ctrl_res.q_dot_actual,
                    tracking_error_rad=ctrl_res.tracking_error_rad,
                    joint_confidence=traj_res.confidence,
                    replan_event=traj_res.replan_event,
                    rejected_target_event=traj_res.rejected_target_event,
                    limit_clipped_count=len(combined_limit_warnings),
                    velocity_limited=traj_res.velocity_limited,
                    acceleration_limited=traj_res.acceleration_limited,
                    jerk_limited=traj_res.jerk_limited,
                    degradation_mode=traj_res.degradation_mode,
                    controller_saturation_ratio=ctrl_res.saturation_ratio,
                    occlusion_flag=obs.occlusion_warning,
                    left_grip_ratio=force_tel.left_grip_ratio,
                    right_grip_ratio=force_tel.right_grip_ratio,
                    left_finger_forces_n=force_tel.left_finger_forces_n,
                    right_finger_forces_n=force_tel.right_finger_forces_n,
                    left_sim_contact_n=force_tel.left_simulated_contact_force_n,
                    right_sim_contact_n=force_tel.right_simulated_contact_force_n,
                    tracking_valid=obs.tracking_valid,
                )

            if is_recording and recorder is not None:
                n_rec = len(recorder.timestamps)
                dur_rec = (recorder.timestamps[-1] - recorder.timestamps[0]) if n_rec >= 2 else 0.0
                recording_feedback_banner = (
                    f"[REC: {recorder.status.upper()}] Frames:{n_rec} ({dur_rec:.1f}s) | "
                    f"PoseConf:{mean_conf * 100.0:.0f}% | "
                    f"Hands: L={'OK' if obs.left_hand is not None else 'MISS'} R={'OK' if obs.right_hand is not None else 'MISS'} | "
                    f"TS:MONOTONIC | [r]Stop&Validate [p]Pause [x]Reject&Retry"
                )

            if needs_render and robot_bgr is not None:
                human_vis = draw_skeleton_overlay(frame_bgr, obs)
                display_banner = recording_feedback_banner
                if voice_listener is not None:
                    v_banner = voice_listener.hud_banner()
                    display_banner = f"{display_banner} | {v_banner}" if display_banner else v_banner
                composed = compose_side_by_side(
                    human_vis,
                    robot_bgr,
                    frame_metrics,
                    camera_preset=sim.camera_preset_name,
                    mirror_robot=retargeter.mirror_robot,
                    recording=is_recording,
                    stereo_ego_bgr=cached_stereo_ego if show_ego_pip else None,
                    recording_feedback_banner=display_banner,
                )

                if args.output_video is not None:
                    if video_writer is None:
                        h_out, w_out = composed.shape[:2]
                        video_writer = _AsyncVideoWriter(args.output_video, 30.0, (w_out, h_out))
                    video_writer.write(composed)

                if not args.headless:
                    cv2.imshow(window_name, composed)
                    key = cv2.waitKey(1) & 0xFF
                    if key in (ord("q"), 27):
                        break
                    elif key == ord("c"):
                        sim.cycle_camera()
                    elif key == ord("m"):
                        retargeter.mirror_robot = not retargeter.mirror_robot
                    elif key == ord("e"):
                        show_ego_pip = not show_ego_pip
                    elif key == ord("r"):
                        if not is_recording:
                            recorder = TrajectoryRecorder(
                                joint_names=retargeter.joint_names,
                                task_label=args.task_label,
                            )
                            recorder.start(task_label=args.task_label)
                            is_recording = True
                            recording_feedback_banner = f"[REC STARTED] Task={args.task_label} | Press [r] to stop & validate or [x] to discard."
                        else:
                            is_recording = False
                            if recorder is not None and len(recorder.timestamps) > 0:
                                recorder.stop()
                                stamp = datetime.now().strftime("%Y%m%d_%H%M%S")
                                out_path = args.save_trajectory or (PROJECT_ROOT / "outputs" / f"trajectory_{stamp}.npz")
                                saved = recorder.save(out_path, allow_overwrite=True)
                                v_rep = EpisodeValidator(expected_joint_names=retargeter.joint_names).validate(saved)
                                q_rep = DemonstrationQualityAssessor().assess(saved, validation_report=v_rep)
                                d_saved = dict(np.load(saved, allow_pickle=False))
                                m_chars = compute_episode_motion_characteristics(d_saved)
                                c_list = evaluate_collection_checklist(d_saved, v_rep, q_rep, motion_chars=m_chars)
                                recording_feedback_banner = (
                                    f"[EPISODE PREVIEW: {q_rep.classification.upper()} ({q_rep.overall_score:.1f}/100)] "
                                    f"{v_rep.num_frames}f ({v_rep.duration_s:.1f}s) | Spd:{m_chars.measured_speed_tier} | "
                                    f"Cats:{len(c_list.verified_categories)} | Rec:{c_list.operator_recommendation.upper()}"
                                )
                                print(f"[Saved trajectory] {saved} ({len(recorder.timestamps)} frames) | {recording_feedback_banner}")
                                if args.dataset_dir is not None:
                                    ds_mgr = DemonstrationDatasetManager(args.dataset_dir, expected_joint_names=retargeter.joint_names)
                                    ep_m = ds_mgr.register_episode(saved, allow_overwrite=True)
                                    print(f"[Registered in Dataset] {ep_m.episode_id} -> {args.dataset_dir}")
                    elif key == ord("p") and recorder is not None:
                        if recorder.status == "recording":
                            recorder.pause()
                            recording_feedback_banner = "[RECORDING PAUSED] Press [p] to resume or [x] to discard."
                            print("[Recording Paused]")
                        elif recorder.status == "paused":
                            recorder.resume()
                            print("[Recording Resumed]")
                    elif key == ord("x") and recorder is not None:
                        recorder.discard()
                        is_recording = False
                        recording_feedback_banner = "[RECORDING DISCARDED - RETRY] Press [r] to start a new demonstration."
                        print("[Recording Discarded]")
                    elif key == ord("v") and voice_listener is not None:
                        muted_now = voice_listener.toggle_mute()
                        print(f"[VOICE] {'Muted' if muted_now else 'Unmuted'}")
                    elif key == ord("u") and voice_override is not None:
                        voice_override.unlock_estop(operator_confirmed=True)
                        print("[VOICE] E-STOP unlocked by operator")

            frame_idx += 1
    finally:
        if voice_listener is not None:
            voice_listener.stop()
        if video_writer is not None:
            video_writer.release()
        if live_reader is not None:
            live_reader.release()
        elif cap is not None:
            cap.release()
        if tracker is not None:
            tracker.close()
        sim.close()
        if not args.headless:
            cv2.destroyAllWindows()

    saved_npz_path: Path | None = None
    if recorder is not None and recorder.status != "discarded" and len(recorder.timestamps) > 0:
        recorder.stop()
        out_npz = args.save_trajectory or (PROJECT_ROOT / "outputs" / "latest_episode.npz")
        saved_npz_path = recorder.save(out_npz)
        if args.save_trajectory is not None:
            print(f"[Saved trajectory] {saved_npz_path} ({len(recorder.timestamps)} frames)")
        if args.dataset_dir is not None:
            ds_mgr = DemonstrationDatasetManager(
                args.dataset_dir,
                expected_joint_names=retargeter.joint_names,
            )
            ep_meta = ds_mgr.register_episode(saved_npz_path, allow_overwrite=True)
            print(
                f"[Registered Dataset Episode] {ep_meta.episode_id} -> {args.dataset_dir} | "
                f"valid={ep_meta.validation['is_valid']} | "
                f"quality={ep_meta.quality['classification'].upper()} ({ep_meta.quality['overall_score']:.1f}/100)"
            )
            if args.export_dataset is not None:
                exp_man = ds_mgr.export_accepted_dataset(
                    args.export_dataset,
                    allow_overwrite=bool(args.overwrite_export),
                )
                print(
                    f"[Exported Curated Dataset] {args.export_dataset} | "
                    f"accepted_episodes={exp_man['exported_episodes_count']} | "
                    f"frames={exp_man['exported_frames_count']}"
                )
        if args.plot_trajectory is not None:
            plot_p = save_trajectory_comparison_plot(saved_npz_path, args.plot_trajectory)
            print(f"[Saved trajectory comparison plot] {plot_p}")

    summary = metrics_tracker.summary()
    print("\n=== Session Evaluation Summary ===")
    print(f"Frames processed    : {int(summary['total_frames'])}")
    print(f"Avg latency         : {summary['avg_latency_ms']:.2f} ms")
    print(f"Avg IK pos error    : {summary['avg_ik_error_cm']:.2f} cm")
    print(f"Avg tracking RMSE   : {summary['avg_tracking_rmse_rad']:.4f} rad")
    print(f"Avg RawIK->Act RMSE : {summary['avg_raw_ik_rmse_rad']:.4f} rad")
    print(f"Peak joint error    : {summary['peak_joint_error_rad']:.4f} rad")
    print(f"Stationary jitter   : {summary['stationary_jitter_rad']:.5f} rad")
    print(f"Avg joint jerk      : {summary['avg_jerk']:.2f} rad/s^3")
    print(f"Trajectory replans  : {int(summary['total_replans'])}")
    print(f"Rejected jumps      : {int(summary['total_rejected_targets'])}")
    print(f"Actuator saturation : {summary['avg_saturation_pct']:.2f} %")
    print(f"Feasibility rate    : {summary['feasibility_pct']:.1f} %")
    print(f"Occlusion rate      : {summary['occlusion_pct']:.1f} %")
    print(f"Self-collisions     : {int(summary['total_collisions'])}")
    print(f"Peak grip proxy     : {summary['peak_grip_force_n']:.1f} N")
    h_sum = hand_diag.summary()
    f_sum = feas_diag.summary()
    print("\n=== Hand Tracking Diagnostics ===")
    print(f"Identity switches   : {h_sum.left_right_identity_switches}")
    print(f"Ambiguous frames    : {h_sum.ambiguous_identity_frames}")
    print(f"Palm jumps (>0.55r) : {h_sum.palm_orientation_discontinuities} (max={h_sum.max_palm_orientation_jump_rad:.3f} rad)")
    print(f"Finger jumps        : {h_sum.finger_angle_discontinuities} (max={h_sum.max_finger_angle_jump_rad:.3f} rad)")
    print(f"Overlap jitter      : {h_sum.overlap_mean_landmark_jitter_m * 1000.0:.2f} mm ({h_sum.overlap_frames} frames)")
    print("\n=== Robot Feasibility Diagnostics ===")
    print(f"IK success rate     : {f_sum.ik_success_rate * 100.0:.1f} %")
    print(f"Mean IK residual    : {f_sum.mean_ik_residual_error_m * 100.0:.2f} cm")
    print(f"Limit violations    : {f_sum.joint_limit_violation_frames} frames")
    print(f"Self-col avoided    : {f_sum.self_collision_events} events (finger={f_sum.finger_collision_avoidance_events})")
    print(f"Unreachable rate    : {f_sum.unreachable_target_frequency * 100.0:.1f} %")
    print(f"Mean adapt error    : {f_sum.mean_retargeting_adaptation_error_rad:.4f} rad")
    print(f"Bimanual wrist err  : {f_sum.mean_bimanual_wrist_pos_error_m * 100.0:.2f} cm | ori={f_sum.mean_bimanual_wrist_ori_error_rad:.3f} rad")
    print(f"Head joints         : {'ACTUATED' if f_sum.head_actuated else 'NONE (fixed on torso_link)'} | mode={f_sum.head_imitation_mode} | yaw_err={f_sum.mean_head_yaw_error_rad:.3f} rad")
    print(f"Unintended resets   : {f_sum.unintended_neutral_resets}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
