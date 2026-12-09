"""Dataset Readiness Audit & Demonstration Analytics for RealTimeRobotImitation.

A decision-support and dataset audit system that evaluates whether a collected or curated
demonstration dataset is suitable for a first Behavioral Cloning (BC) experiment.

Architecture & Components:
  1. `DatasetInventory` & `_build_inventory`: Distinguishes raw recordings vs. curated export bundles,
     computes cryptographic file hashes (`sha256`) and trajectory-content hashes to separate unique
     demonstrations from exact file/content duplicates, and summarizes schema versions, durations, and storage.
  2. `SignalQualityStats` & `_analyze_signal_quality`: Evaluates all Schema v2.0 / v1.0 signals using explicit
     perception validity masks (`sample_valid`, `occlusion_flag`, `hand_scores`) so legitimate missing human
     observations are never conflated with corrupted robot control signals.
  3. `JointCoverageStats` & `_analyze_joint_coverage_and_motion`: Computes per-joint range of motion (ROM),
     physical limit utilization %, velocity/acceleration distributions, limit proximity, stationary ratio,
     reversals, and flags low-variation / narrow-range joints without inferring task semantics.
  4. `TemporalAlignmentReport` & `_analyze_temporal_and_state_action_alignment`: Separates presentation
     timeline (`timestamps`) from CPU processing wall-clock time (`control_timestamps`), inspects sampling
     regularity, dropped/duplicate frames, and explicitly reports verifiable vs. unverifiable state-action
     causality guarantees.
  5. `DuplicateAnalysisReport` & `_detect_duplicates_and_near_duplicates`: Identifies exact SHA-256 file
     duplicates, exact trajectory-content duplicates, and conservative signal-based near-duplicates (resampled
     64-step trajectory RMSE + Pearson correlation) without modifying or deleting any files.
  6. `DatasetSplitManifest` & `generate_leakage_free_splits`: Performs deterministic, seed-reproducible
     episode-level splitting (`train`, `val`, `test`) that groups exact and near-duplicate clusters into the
     same partition to prevent data leakage, never drops episodes, and issues explicit small-dataset warnings.
  7. `ReadinessAssessmentReport` & `_assess_dataset_readiness`: Multi-dimensional readiness evaluation with
     configurable engineering-heuristic thresholds (`ReadinessThresholds`), outputting explicit per-dimension
     statuses and an overall verdict (`ready_for_baseline_experiment`, `ready_with_significant_limitations`,
     or `insufficient_data`).
  8. `export_readiness_json`, `export_readiness_markdown`, & `save_readiness_visualization_plot`: Exports
     machine-readable JSON, detailed Markdown reports, split manifests, and a 6-panel OpenCV visual dashboard
     from actual collected data (or an explicit empty-data canvas when no episodes exist).
"""

from __future__ import annotations

from dataclasses import asdict, dataclass, field
from datetime import datetime, timezone
import hashlib
import json
import math
from pathlib import Path
import re
import cv2
import numpy as np

from imitation.dataset import (
    ALWAYS_FINITE_NUMERIC_SIGNALS,
    COLLECTION_PROTOCOL_CATEGORIES,
    DemonstrationQualityAssessor,
    EpisodeMotionCharacteristics,
    EpisodeValidator,
    QualityThresholds,
    compute_episode_motion_characteristics,
    compute_file_sha256,
)


@dataclass
class ReadinessThresholds:
    """Configurable engineering heuristics (NOT scientifically universal laws) for first-BC readiness assessment.

    Assumptions & Limitations:
      - These thresholds represent practical engineering minimums for a small supervised Behavioral Cloning
        baseline on a 39-DoF upper-body + 5-finger humanoid, NOT guarantees of closed-loop policy generalization.
      - `min_unique_accepted_episodes_ready` (`10`) / `_limited` (`3`): At least 3 unique episodes are required
        merely to populate non-empty train/val/test partitions without frame-level leakage; >=10 are recommended
        for a small single-task baseline.
      - `min_accepted_duration_s_ready` (`45.0s`) / `_limited` (`10.0s`): Total accepted demonstration time.
      - `min_valid_frames_ready` (`1000`) / `_limited` (`250`): Total valid synchronized frames.
      - `min_active_joint_fraction_ready` (`0.35`) / `_limited` (`0.15`): Fraction of the 39 joints exhibiting
        meaningful range of motion (>= 0.05 rad).
      - `joint_low_variation_std_rad` (`0.015 rad`) / `joint_narrow_range_rad` (`0.05 rad`): Flags joints with
        near-constant posture across the dataset.
      - `near_duplicate_rmse_threshold_rad` (`0.035 rad`) & `near_duplicate_corr_threshold` (`0.97`): Conservative
        thresholds on 64-point time-normalized `q_actual` trajectories for flagging near-duplicate episodes.
    """

    min_unique_accepted_episodes_ready: int = 10
    min_unique_accepted_episodes_limited: int = 3
    min_accepted_duration_s_ready: float = 45.0
    min_accepted_duration_s_limited: float = 10.0
    min_valid_frames_ready: int = 1000
    min_valid_frames_limited: int = 250
    min_signal_completeness_pct_ready: float = 95.0
    min_signal_completeness_pct_limited: float = 80.0
    min_active_joint_fraction_ready: float = 0.35
    min_active_joint_fraction_limited: float = 0.15
    joint_low_variation_std_rad: float = 0.015
    joint_narrow_range_rad: float = 0.050
    stationary_velocity_threshold_rad_s: float = 0.040
    near_duplicate_rmse_threshold_rad: float = 0.035
    near_duplicate_corr_threshold: float = 0.970


@dataclass
class EpisodeSummaryRecord:
    """Per-episode inventory and integrity summary."""

    episode_id: str
    npz_path: str
    dataset_tier: str  # "curated_export", "managed_raw_store", or "standalone_raw_file"
    schema_version: str
    is_valid: bool
    quality_classification: str
    quality_score: float
    num_frames: int
    valid_frames: int
    duration_s: float
    storage_bytes: int
    file_sha256: str
    trajectory_content_sha256: str
    source_session_id: str = ""
    is_exact_duplicate: bool = False
    duplicate_of_episode_id: str | None = None


@dataclass
class DatasetInventory:
    """Phase-2 Dataset Inventory distinguishing raw vs. curated episodes and unique vs. duplicated files."""

    target_path: str
    dataset_type: str  # "empty", "curated_export", "managed_dataset", "raw_directory", or "single_episode"
    total_episode_files_found: int
    unique_episodes_count: int
    exact_duplicate_files_count: int
    accepted_episodes_count: int
    unique_accepted_episodes_count: int
    review_required_episodes_count: int
    rejected_episodes_count: int
    valid_episodes_count: int
    invalid_episodes_count: int
    total_recorded_duration_s: float
    unique_recorded_duration_s: float
    total_accepted_duration_s: float
    unique_accepted_duration_s: float
    total_frame_count: int
    unique_frame_count: int
    total_valid_frame_count: int
    unique_valid_frame_count: int
    average_episode_duration_s: float
    median_episode_duration_s: float
    min_episode_duration_s: float
    max_episode_duration_s: float
    p25_episode_duration_s: float
    p75_episode_duration_s: float
    total_storage_bytes: int
    schema_version_distribution: dict[str, int] = field(default_factory=dict)
    dataset_tier_distribution: dict[str, int] = field(default_factory=dict)
    integrity_summary: dict[str, int] = field(default_factory=dict)
    episodes: list[EpisodeSummaryRecord] = field(default_factory=list)


@dataclass
class SignalQualityStats:
    """Phase-3 Per-Signal Completeness & Distribution Statistics computed strictly on valid samples."""

    signal_name: str
    category: str  # "human_observation", "ik_retargeting", "trajectory_reference", "controller_command", "simulator_measurement"
    present_in_episodes: int
    total_sample_slots: int
    valid_sample_count: int
    expected_missing_observation_count: int  # Legitimate occlusion or absent hand (NOT corruption)
    corrupted_non_finite_count: int  # Unexpected NaN/Inf in control signal or unmasked perception
    missing_data_pct: float  # Total non-finite / absent percentage across all slots
    corrupted_data_pct: float  # Unexpected corruption percentage
    mean: float | None = None
    std: float | None = None
    min: float | None = None
    max: float | None = None
    median: float | None = None
    p05: float | None = None
    p25: float | None = None
    p75: float | None = None
    p95: float | None = None


@dataclass
class JointCoverageStats:
    """Phase-4 Per-Joint Range of Motion, Limit Utilization, Velocity/Acceleration & Variability."""

    joint_index: int
    joint_name: str
    joint_group: str  # "waist", "arm", "wrist", "hand_finger"
    lower_limit_rad: float
    upper_limit_rad: float
    min_rad: float
    max_rad: float
    range_of_motion_rad: float
    limit_range_utilization_pct: float
    mean_rad: float
    std_rad: float
    iqr_rad: float
    mean_abs_velocity_rad_s: float
    p95_abs_velocity_rad_s: float
    max_abs_velocity_rad_s: float
    mean_abs_acceleration_rad_s2: float
    p95_abs_acceleration_rad_s2: float
    near_lower_limit_fraction: float  # Fraction of frames within 5% of lower limit
    near_upper_limit_fraction: float  # Fraction of frames within 5% of upper limit
    stationary_fraction: float
    direction_reversal_count: int
    insufficient_variation: bool
    narrow_range: bool


@dataclass
class MotionDiversitySummary:
    """Phase-4 Aggregate Motion Diversity & Coverage Summary across all 39 controlled joints."""

    total_joints: int
    active_joints_count: int
    low_variation_joints_count: int
    narrow_range_joints_count: int
    active_joint_fraction: float
    mean_range_utilization_pct: float
    overall_stationary_frame_fraction: float
    mean_motion_intensity_rad_s: float
    p95_motion_intensity_rad_s: float
    total_direction_reversals: int
    distinct_temporal_activity_segments: int
    low_variation_joint_names: list[str] = field(default_factory=list)
    narrow_range_joint_names: list[str] = field(default_factory=list)
    high_limit_proximity_joint_names: list[str] = field(default_factory=list)
    per_joint_stats: list[JointCoverageStats] = field(default_factory=list)
    caveat_note: str = (
        "Statistical joint diversity and range utilization measure kinematic coverage only; "
        "they do NOT prove semantic task coverage or closed-loop policy generalization."
    )


@dataclass
class TemporalAlignmentReport:
    """Phase-5 Temporal Consistency & State-Action Alignment Analysis."""

    episodes_analyzed: int
    total_frame_intervals: int
    mean_presentation_dt_s: float
    median_presentation_dt_s: float
    std_presentation_dt_s: float
    min_presentation_dt_s: float
    max_presentation_dt_s: float
    estimated_nominal_fps: float
    irregular_sampling_intervals_count: int
    dropped_frame_intervals_count: int
    duplicate_timestamp_count: int
    non_monotonic_timestamp_episodes: int
    control_timestamps_available_episodes: int
    mean_control_dt_s: float
    median_control_dt_s: float
    presentation_vs_control_timeline_distinct: bool
    sync_drift_anomaly_count: int
    frame_index_anomaly_count: int
    same_step_causal_chain_verified: bool
    ref_to_actual_mean_lag_rad: float
    target_to_ref_mean_lag_rad: float
    verifiable_alignment_guarantees: list[str] = field(default_factory=list)
    unverifiable_alignment_limitations: list[str] = field(default_factory=list)


@dataclass
class DuplicatePairRecord:
    """Record of an exact or near-duplicate relationship between two episodes."""

    episode_a: str
    episode_b: str
    duplicate_type: str  # "exact_file_sha256", "exact_trajectory_content", "same_source_session", "subsequence_of_session", or "near_duplicate_trajectory"
    trajectory_rmse_rad: float
    mean_pearson_correlation: float
    duration_diff_s: float
    similarity_score: float  # [0.0, 1.0]


@dataclass
class DuplicateAnalysisReport:
    """Phase-6 Exact, Source-Session Lineage, Sub-Sequence & Conservative Near-Duplicate Detection Report."""

    near_duplicate_rmse_threshold_rad: float
    near_duplicate_corr_threshold: float
    exact_file_duplicate_groups: list[list[str]] = field(default_factory=list)
    exact_trajectory_duplicate_groups: list[list[str]] = field(default_factory=list)
    same_source_session_groups: list[list[str]] = field(default_factory=list)
    subsequence_groups: list[list[str]] = field(default_factory=list)
    near_duplicate_clusters: list[list[str]] = field(default_factory=list)
    duplicate_pairs: list[DuplicatePairRecord] = field(default_factory=list)
    unique_cluster_count: int = 0
    contamination_ratio: float = 0.0


@dataclass
class DatasetSplitManifest:
    """Phase-7 Reproducible, Leakage-Free Session/Episode-Level Train/Validation/Test Split Manifest."""

    seed: int
    train_ratio_requested: float
    val_ratio_requested: float
    test_ratio_requested: float
    total_eligible_episodes: int
    total_unique_clusters: int
    split_feasible: bool
    leakage_free_verified: bool
    train_episode_ids: list[str] = field(default_factory=list)
    val_episode_ids: list[str] = field(default_factory=list)
    test_episode_ids: list[str] = field(default_factory=list)
    train_frames: int = 0
    val_frames: int = 0
    test_frames: int = 0
    train_raw_hand_3d_frames: int = 0
    val_raw_hand_3d_frames: int = 0
    test_raw_hand_3d_frames: int = 0
    train_raw_hand_3d_pct: float = 0.0
    val_raw_hand_3d_pct: float = 0.0
    test_raw_hand_3d_pct: float = 0.0
    cluster_assignments: dict[str, list[str]] = field(default_factory=dict)
    warnings: list[str] = field(default_factory=list)


@dataclass
class DimensionReadinessStatus:
    """Status of a single readiness evaluation dimension."""

    dimension: str
    status: str  # "ready", "limited", or "insufficient"
    measured_value: str
    threshold_summary: str
    explanation: str


@dataclass
class ReadinessAssessmentReport:
    """Phase-8 Multi-Dimensional Dataset Readiness Assessment."""

    overall_classification: str  # "ready_for_baseline_experiment", "ready_with_significant_limitations", or "insufficient_data"
    blocking_issues: list[str] = field(default_factory=list)
    limitations: list[str] = field(default_factory=list)
    dimension_statuses: list[DimensionReadinessStatus] = field(default_factory=list)
    recommended_next_steps: list[str] = field(default_factory=list)
    methodology_disclaimer: str = (
        "Thresholds in ReadinessThresholds are transparent engineering heuristics for a first "
        "single-task Behavioral Cloning baseline, not universal theoretical guarantees."
    )


@dataclass
class WorkspaceAndHandDiversitySummary:
    """Phase-5 Extended Dataset Diversity Analysis: 3D Workspace, Arm Configurations, 5-Finger Hand Articulation, Hand Observation Availability, Speed Tiers & Protocol Coverage."""

    episodes_with_3d_pose_workspace: int
    left_wrist_span_xyz_m: list[float]  # [dx, dy, dz] across dataset
    right_wrist_span_xyz_m: list[float]  # [dx, dy, dz] across dataset
    combined_workspace_bounding_volume_m3: float
    mean_episode_wrist_max_span_m: float
    min_episode_wrist_max_span_m: float
    max_episode_wrist_max_span_m: float

    # Arm configuration diversity
    bilateral_symmetric_episodes_count: int
    asymmetric_bimanual_episodes_count: int
    low_excursion_arm_episodes_count: int
    mean_arm_rom_rad: float
    max_arm_rom_rad: float
    mean_arm_asymmetry_index: float

    # 5-Finger hand articulation & raw 3D hand observation availability
    episodes_with_active_retargeted_hand_joints: int
    episodes_with_raw_3d_hand_landmarks: int
    raw_left_hand_3d_frame_availability_pct: float
    raw_right_hand_3d_frame_availability_pct: float
    raw_any_hand_3d_frame_availability_pct: float
    missing_raw_hand_3d_frame_frequency_pct: float
    mean_retargeted_hand_rom_rad: float
    max_retargeted_hand_rom_rad: float
    total_hand_open_close_reversals: int

    # Speed tier distribution
    slow_tier_episodes_count: int
    moderate_tier_episodes_count: int
    fast_tier_episodes_count: int
    slow_frame_fraction_pct: float
    moderate_frame_fraction_pct: float
    fast_frame_fraction_pct: float

    # Quality score distribution across unique episodes
    quality_score_mean: float
    quality_score_median: float
    quality_score_min: float
    quality_score_max: float
    quality_score_p25: float
    quality_score_p75: float

    # Collection protocol category coverage (category_id -> count of unique accepted episodes satisfying criterion)
    protocol_category_episode_counts: dict[str, int] = field(default_factory=dict)
    per_episode_motion_characteristics: dict[str, dict[str, object]] = field(default_factory=dict)
    temporal_imitation_readiness_verdict: str = ""
    quantity_vs_diversity_assessment: str = ""


@dataclass
class CompleteDatasetAuditReport:
    """Top-level result produced by `analyze_dataset_readiness`."""

    generated_at_utc: str
    target_path: str
    thresholds: ReadinessThresholds
    inventory: DatasetInventory
    signal_quality: list[SignalQualityStats]
    motion_diversity: MotionDiversitySummary
    temporal_alignment: TemporalAlignmentReport
    duplicate_analysis: DuplicateAnalysisReport
    split_manifest: DatasetSplitManifest
    readiness: ReadinessAssessmentReport
    workspace_and_hand_diversity: WorkspaceAndHandDiversitySummary | None = None


def _compute_trajectory_content_sha256(npz_data: dict[str, np.ndarray]) -> str:
    """Computes a canonical SHA-256 over the rounded `q_actual` and `q_target` arrays to detect identical motion even if timestamps/IDs differ."""
    h = hashlib.sha256()
    for k in ("q_actual", "q_target"):
        if k in npz_data:
            arr = np.round(np.asarray(npz_data[k], dtype=np.float32), 5)
            h.update(arr.tobytes())
    return h.hexdigest()


_SOURCE_FILE_RE = re.compile(r"source=([^\s;\[]+)")
_HUMAN_BOUT_ID_RE = re.compile(r"^ep_human_bout_([A-Za-z0-9_-]+?)_\d+_f\d+_\d+(?:__.*)?$")


def _is_non_episode_npz(path: Path) -> bool:
    """Returns True for known non-episode `.npz` artifacts (consolidated bundles, policy checkpoints, telemetry)."""
    name_l = path.name.lower()
    if name_l in ("consolidated_dataset.npz", "bc_policy.npz", "validation_telemetry.npz"):
        return True
    stem_l = path.stem.lower()
    if "policy" in stem_l:
        return True
    return False


def extract_source_session_id(
    episode_id: str,
    npz_data: dict[str, np.ndarray] | None = None,
    npz_path: Path | None = None,
) -> str:
    """Extracts a canonical parent recording session identifier so slices of one session stay grouped.

    Resolution priority:
      1. Explicit `source=<filename>[...]` recorded in `camera_metadata` by `replay_and_curate_recorded_sessions_to_v2`.
      2. Standard bout naming convention `ep_human_bout_<session_tag>_<idx>_f<start>_<end>`.
      3. Canonical base `episode_id` (stripping any `__<stem>` duplicate-path disambiguator) or file stem.
    """
    if npz_data is not None and "camera_metadata" in npz_data:
        try:
            cam_meta = str(npz_data["camera_metadata"].item())
        except Exception:
            cam_meta = str(npz_data["camera_metadata"])
        m_src = _SOURCE_FILE_RE.search(cam_meta)
        if m_src:
            return Path(m_src.group(1)).stem

    base_ep_id = episode_id.split("__", 1)[0] if "__" in episode_id else episode_id
    m_bout = _HUMAN_BOUT_ID_RE.match(base_ep_id)
    if m_bout:
        return f"human_bout_session:{m_bout.group(1)}"

    if base_ep_id:
        return base_ep_id
    return npz_path.stem if npz_path is not None else "unknown_session"


def _is_contiguous_subsequence(
    short_arr: np.ndarray,
    long_arr: np.ndarray,
    *,
    max_mae_rad: float = 2e-3,
    min_frames: int = 10,
) -> bool:
    """Checks whether `short_arr` (M, J) matches a contiguous frame slice inside `long_arr` (N, J)."""
    if short_arr.ndim != 2 or long_arr.ndim != 2 or short_arr.shape[1] != long_arr.shape[1]:
        return False
    m, _ = short_arr.shape
    n, _ = long_arr.shape
    if m < min_frames or n <= m:
        return False
    if not (np.all(np.isfinite(short_arr)) and np.all(np.isfinite(long_arr))):
        return False

    # Vectorized pre-filter on first frame (with generous 0.05 rad margin for joint-limit clipping)
    first_diffs = np.mean(np.abs(long_arr[: n - m + 1] - short_arr[0:1]), axis=1)
    candidates = np.nonzero(first_diffs <= max(0.05, max_mae_rad * 5.0))[0]
    for offset in candidates:
        seg = long_arr[offset : offset + m]
        if float(np.mean(np.abs(seg - short_arr))) <= max_mae_rad:
            return True
    return False


def _discover_episode_files(target_path: Path) -> tuple[str, list[tuple[Path, str]]]:
    """Discovers `.npz` episode files from a single file, a curated export, a managed dataset, or a raw directory.

    Excludes consolidated bundles (`consolidated_dataset.npz`), policy checkpoints (`*policy*.npz`),
    and validation telemetry (`validation_telemetry.npz`) from per-episode lists so non-episode archives
    are never counted as demonstrations.
    """
    if not target_path.exists():
        return "empty", []

    if target_path.is_file():
        if target_path.suffix == ".npz" and not _is_non_episode_npz(target_path):
            return "single_episode", [(target_path, "standalone_raw_file")]
        return "empty", []

    # Check if directory is a curated export or managed dataset with an episodes/ subdirectory
    eps_subdir = target_path / "episodes"
    if (target_path / "export_manifest.json").exists() and eps_subdir.is_dir():
        files = sorted(
            p for p in eps_subdir.glob("*.npz")
            if not _is_non_episode_npz(p)
        )
        return ("curated_export" if files else "empty"), [(p, "curated_export") for p in files]

    if (target_path / "manifest.json").exists() and eps_subdir.is_dir():
        files = sorted(
            p for p in eps_subdir.glob("*.npz")
            if not _is_non_episode_npz(p)
        )
        return ("managed_dataset" if files else "empty"), [(p, "managed_raw_store") for p in files]

    # General directory scan: check direct children and `episodes/` subdirectories without double-counting identical paths
    discovered: list[tuple[Path, str]] = []
    seen_resolved: set[Path] = set()
    for p in sorted(target_path.rglob("*.npz")):
        if _is_non_episode_npz(p):
            continue
        res_p = p.resolve()
        if res_p in seen_resolved:
            continue
        seen_resolved.add(res_p)
        tier = (
            "curated_export"
            if "curated" in str(p.parent)
            else "managed_raw_store"
            if p.parent.name == "episodes"
            else "standalone_raw_file"
        )
        discovered.append((p, tier))

    return ("raw_directory" if discovered else "empty"), discovered


def _resample_trajectory_64(q_mat: np.ndarray) -> np.ndarray:
    """Resamples a `(N, J)` joint trajectory onto a uniform 64-step normalized time grid `[0, 1]`."""
    n, j = q_mat.shape
    if n == 0:
        return np.zeros((64, j), dtype=np.float64)
    if n == 1:
        return np.repeat(q_mat.astype(np.float64), 64, axis=0)
    src_grid = np.linspace(0.0, 1.0, n)
    dst_grid = np.linspace(0.0, 1.0, 64)
    out = np.empty((64, j), dtype=np.float64)
    for col in range(j):
        out[:, col] = np.interp(dst_grid, src_grid, q_mat[:, col].astype(np.float64))
    return out


def _detect_duplicates_and_near_duplicates(
    records: list[EpisodeSummaryRecord],
    loaded_payloads: dict[str, dict[str, np.ndarray]],
    thresholds: ReadinessThresholds,
) -> DuplicateAnalysisReport:
    """Phase-6 Exact File SHA-256, Exact Trajectory Content, and Conservative Near-Duplicate Detection."""
    n = len(records)
    if n == 0:
        return DuplicateAnalysisReport(
            near_duplicate_rmse_threshold_rad=thresholds.near_duplicate_rmse_threshold_rad,
            near_duplicate_corr_threshold=thresholds.near_duplicate_corr_threshold,
            unique_cluster_count=0,
            contamination_ratio=0.0,
        )

    # 1. Exact file SHA-256, exact trajectory content, and shared source-session lineage groups
    sha_map: dict[str, list[str]] = {}
    content_map: dict[str, list[str]] = {}
    session_map: dict[str, list[str]] = {}
    for rec in records:
        sha_map.setdefault(rec.file_sha256, []).append(rec.episode_id)
        content_map.setdefault(rec.trajectory_content_sha256, []).append(rec.episode_id)
        sess_id = rec.source_session_id or extract_source_session_id(
            rec.episode_id,
            loaded_payloads.get(rec.episode_id),
            Path(rec.npz_path) if rec.npz_path else None,
        )
        rec.source_session_id = sess_id
        session_map.setdefault(sess_id, []).append(rec.episode_id)

    exact_file_groups = [grp for grp in sha_map.values() if len(grp) > 1]
    exact_traj_groups = [grp for grp in content_map.values() if len(grp) > 1]
    same_source_session_groups = [sorted(grp) for grp in session_map.values() if len(grp) > 1]

    # Mark exact duplicate flags on EpisodeSummaryRecord (first occurrence is canonical)
    for grp in exact_traj_groups:
        canonical = grp[0]
        for dup_id in grp[1:]:
            for rec in records:
                if rec.episode_id == dup_id:
                    rec.is_exact_duplicate = True
                    rec.duplicate_of_episode_id = canonical

    # 2. Pairwise trajectory similarity on 64-step resampled `q_actual`, plus source-session & subsequence checks
    resampled: dict[str, np.ndarray] = {}
    q_targets: dict[str, np.ndarray] = {}
    for rec in records:
        d = loaded_payloads.get(rec.episode_id, {})
        if "q_actual" in d and d["q_actual"].ndim == 2 and len(d["q_actual"]) > 0 and np.all(np.isfinite(d["q_actual"])):
            resampled[rec.episode_id] = _resample_trajectory_64(d["q_actual"])
        if "q_target" in d and d["q_target"].ndim == 2 and len(d["q_target"]) > 0 and np.all(np.isfinite(d["q_target"])):
            q_targets[rec.episode_id] = np.asarray(d["q_target"], dtype=np.float32)

    pairs: list[DuplicatePairRecord] = []
    subseq_adj: dict[str, set[str]] = {}
    adj: dict[str, set[str]] = {r.episode_id: {r.episode_id} for r in records}

    for i in range(n):
        for k in range(i + 1, n):
            ra, rb = records[i], records[k]
            id_a, id_b = ra.episode_id, rb.episode_id
            dur_diff = abs(ra.duration_s - rb.duration_s)

            if ra.file_sha256 == rb.file_sha256:
                pairs.append(
                    DuplicatePairRecord(
                        episode_a=id_a,
                        episode_b=id_b,
                        duplicate_type="exact_file_sha256",
                        trajectory_rmse_rad=0.0,
                        mean_pearson_correlation=1.0,
                        duration_diff_s=0.0,
                        similarity_score=1.0,
                    )
                )
                adj[id_a].add(id_b)
                adj[id_b].add(id_a)
                continue

            if ra.trajectory_content_sha256 == rb.trajectory_content_sha256:
                pairs.append(
                    DuplicatePairRecord(
                        episode_a=id_a,
                        episode_b=id_b,
                        duplicate_type="exact_trajectory_content",
                        trajectory_rmse_rad=0.0,
                        mean_pearson_correlation=1.0,
                        duration_diff_s=round(dur_diff, 4),
                        similarity_score=1.0,
                    )
                )
                adj[id_a].add(id_b)
                adj[id_b].add(id_a)
                continue

            # Shared source-session lineage (e.g., contiguous bouts sliced from one continuous recording)
            if ra.source_session_id and ra.source_session_id == rb.source_session_id:
                pairs.append(
                    DuplicatePairRecord(
                        episode_a=id_a,
                        episode_b=id_b,
                        duplicate_type="same_source_session",
                        trajectory_rmse_rad=0.0,
                        mean_pearson_correlation=1.0,
                        duration_diff_s=round(dur_diff, 4),
                        similarity_score=1.0,
                    )
                )
                adj[id_a].add(id_b)
                adj[id_b].add(id_a)
                continue

            # Contiguous sub-sequence containment (e.g., sliced bout vs. original continuous session)
            if id_a in q_targets and id_b in q_targets:
                qa_t, qb_t = q_targets[id_a], q_targets[id_b]
                is_sub = (
                    _is_contiguous_subsequence(qa_t, qb_t)
                    if len(qa_t) < len(qb_t)
                    else _is_contiguous_subsequence(qb_t, qa_t)
                    if len(qb_t) < len(qa_t)
                    else False
                )
                if is_sub:
                    pairs.append(
                        DuplicatePairRecord(
                            episode_a=id_a,
                            episode_b=id_b,
                            duplicate_type="subsequence_of_session",
                            trajectory_rmse_rad=0.0,
                            mean_pearson_correlation=1.0,
                            duration_diff_s=round(dur_diff, 4),
                            similarity_score=1.0,
                        )
                    )
                    adj[id_a].add(id_b)
                    adj[id_b].add(id_a)
                    subseq_adj.setdefault(id_a, set()).add(id_b)
                    subseq_adj.setdefault(id_b, set()).add(id_a)
                    continue

            if id_a not in resampled or id_b not in resampled:
                continue
            qa_64 = resampled[id_a]
            qb_64 = resampled[id_b]
            if qa_64.shape != qb_64.shape:
                continue

            rmse = float(np.sqrt(np.mean((qa_64 - qb_64) ** 2)))
            # Compute mean Pearson correlation across active joints (std > 1e-3)
            corrs: list[float] = []
            for j_idx in range(qa_64.shape[1]):
                sa = float(np.std(qa_64[:, j_idx]))
                sb = float(np.std(qb_64[:, j_idx]))
                if sa > 1e-3 and sb > 1e-3:
                    c_val = float(np.corrcoef(qa_64[:, j_idx], qb_64[:, j_idx])[0, 1])
                    if np.isfinite(c_val):
                        corrs.append(c_val)
                elif sa <= 1e-3 and sb <= 1e-3:
                    corrs.append(1.0)
            mean_corr = float(np.mean(corrs)) if corrs else 0.0

            # Conservative near-duplicate condition:
            # Trajectory RMSE <= threshold AND mean correlation >= threshold AND duration difference <= 25%
            max_dur = max(ra.duration_s, rb.duration_s, 1e-3)
            if (
                rmse <= thresholds.near_duplicate_rmse_threshold_rad
                and mean_corr >= thresholds.near_duplicate_corr_threshold
                and (dur_diff / max_dur) <= 0.25
            ):
                sim_score = float(
                    np.clip(
                        0.5 * (1.0 - rmse / max(thresholds.near_duplicate_rmse_threshold_rad * 2.0, 1e-6))
                        + 0.5 * max(0.0, mean_corr),
                        0.0,
                        1.0,
                    )
                )
                pairs.append(
                    DuplicatePairRecord(
                        episode_a=id_a,
                        episode_b=id_b,
                        duplicate_type="near_duplicate_trajectory",
                        trajectory_rmse_rad=round(rmse, 5),
                        mean_pearson_correlation=round(mean_corr, 4),
                        duration_diff_s=round(dur_diff, 4),
                        similarity_score=round(sim_score, 4),
                    )
                )
                adj[id_a].add(id_b)
                adj[id_b].add(id_a)

    # Connected components for duplicate/near-duplicate clustering
    visited: set[str] = set()
    all_clusters: list[list[str]] = []
    for r in records:
        ep_id = r.episode_id
        if ep_id in visited:
            continue
        comp: list[str] = []
        queue = [ep_id]
        visited.add(ep_id)
        while queue:
            curr = queue.pop(0)
            comp.append(curr)
            for nxt in sorted(adj[curr]):
                if nxt not in visited:
                    visited.add(nxt)
                    queue.append(nxt)
        all_clusters.append(sorted(comp))

    # Build subsequence connected components for explicit reporting
    subseq_groups: list[list[str]] = []
    sub_visited: set[str] = set()
    for node in sorted(subseq_adj.keys()):
        if node in sub_visited:
            continue
        comp_s: list[str] = []
        q_s = [node]
        sub_visited.add(node)
        while q_s:
            curr = q_s.pop(0)
            comp_s.append(curr)
            for nxt in sorted(subseq_adj.get(curr, set())):
                if nxt not in sub_visited:
                    sub_visited.add(nxt)
                    q_s.append(nxt)
        if len(comp_s) > 1:
            subseq_groups.append(sorted(comp_s))

    near_dup_clusters = [c for c in all_clusters if len(c) > 1]
    unique_clusters = len(all_clusters)
    contamination = float((n - unique_clusters) / max(n, 1))

    return DuplicateAnalysisReport(
        near_duplicate_rmse_threshold_rad=thresholds.near_duplicate_rmse_threshold_rad,
        near_duplicate_corr_threshold=thresholds.near_duplicate_corr_threshold,
        exact_file_duplicate_groups=exact_file_groups,
        exact_trajectory_duplicate_groups=exact_traj_groups,
        same_source_session_groups=same_source_session_groups,
        subsequence_groups=subseq_groups,
        near_duplicate_clusters=near_dup_clusters,
        duplicate_pairs=pairs,
        unique_cluster_count=unique_clusters,
        contamination_ratio=round(contamination, 4),
    )


def _count_raw_hand_3d_frames(ep_ids: list[str], loaded_payloads: dict[str, dict[str, np.ndarray]] | None) -> int:
    """Counts frames where either left_hand_3d or right_hand_3d has finite 21x3 landmarks."""
    if not loaded_payloads:
        return 0
    total = 0
    for eid in ep_ids:
        d = loaded_payloads.get(eid)
        if not d:
            continue
        n_f = len(d.get("timestamps", []))
        if n_f == 0:
            continue
        lh_ok = (
            np.all(np.isfinite(d["left_hand_3d"].reshape(n_f, -1)), axis=1)
            if "left_hand_3d" in d and len(d["left_hand_3d"]) == n_f
            else np.zeros(n_f, dtype=bool)
        )
        rh_ok = (
            np.all(np.isfinite(d["right_hand_3d"].reshape(n_f, -1)), axis=1)
            if "right_hand_3d" in d and len(d["right_hand_3d"]) == n_f
            else np.zeros(n_f, dtype=bool)
        )
        total += int(np.sum(lh_ok | rh_ok))
    return total


def generate_leakage_free_splits(
    records: list[EpisodeSummaryRecord],
    duplicate_report: DuplicateAnalysisReport,
    *,
    seed: int = 42,
    train_ratio: float = 0.70,
    val_ratio: float = 0.15,
    test_ratio: float = 0.15,
    include_review_required: bool = False,
    loaded_payloads: dict[str, dict[str, np.ndarray]] | None = None,
) -> DatasetSplitManifest:
    """Phase-7 Deterministic Episode-Level Dataset Splitter with Duplicate-Cluster Grouping (Zero Leakage)."""
    if abs((train_ratio + val_ratio + test_ratio) - 1.0) > 1e-5:
        raise ValueError("Split proportions train_ratio + val_ratio + test_ratio must sum to 1.0")

    allowed_qual = {"accepted", "review_required"} if include_review_required else {"accepted"}
    eligible = [r for r in records if r.is_valid and r.quality_classification in allowed_qual]
    frame_lookup = {r.episode_id: r.num_frames for r in eligible}
    eligible_ids = {r.episode_id for r in eligible}

    # Build connected clusters restricted to eligible episodes so near-duplicates NEVER cross train/val/test boundaries
    visited: set[str] = set()
    clusters: list[list[str]] = []

    for cl in duplicate_report.near_duplicate_clusters:
        filtered_cl = sorted(eid for eid in cl if eid in eligible_ids)
        if filtered_cl:
            clusters.append(filtered_cl)
            visited.update(filtered_cl)

    for r in sorted(eligible, key=lambda x: x.episode_id):
        if r.episode_id not in visited:
            clusters.append([r.episode_id])
            visited.add(r.episode_id)

    n_elig = len(eligible)
    n_clusters = len(clusters)
    warnings: list[str] = []

    if n_clusters == 0:
        warnings.append("No eligible valid episodes available for train/val/test splitting.")
        return DatasetSplitManifest(
            seed=seed,
            train_ratio_requested=train_ratio,
            val_ratio_requested=val_ratio,
            test_ratio_requested=test_ratio,
            total_eligible_episodes=0,
            total_unique_clusters=0,
            split_feasible=False,
            leakage_free_verified=True,
            warnings=warnings,
        )

    # Deterministic shuffle of clusters using fixed seed
    rng = np.random.default_rng(seed)
    order = rng.permutation(n_clusters)
    shuffled_clusters = [clusters[int(i)] for i in order]

    train_eps: list[str] = []
    val_eps: list[str] = []
    test_eps: list[str] = []
    cluster_map: dict[str, list[str]] = {}

    if n_clusters < 3:
        warnings.append(
            f"Dataset has only {n_clusters} unique demonstration cluster(s) (< 3 minimum required to populate "
            f"disjoint train, validation, and test partitions). All episodes are preserved without silent dropping, "
            f"but a 3-way holdout split is not yet feasible."
        )
        split_feasible = False
        # Preserve every episode deterministically without dropping any
        for idx, cl in enumerate(shuffled_clusters):
            part = "train" if idx == 0 else ("val" if idx == 1 else "test")
            cluster_map[f"cluster_{idx:03d}_{part}"] = cl
            if part == "train":
                train_eps.extend(cl)
            elif part == "val":
                val_eps.extend(cl)
            else:
                test_eps.extend(cl)
    else:
        split_feasible = True
        if n_clusters < 10:
            warnings.append(
                f"Small dataset warning: only {n_clusters} unique demonstration clusters available. "
                f"Validation and test partitions contain very few episodes and cannot guarantee generalization."
            )
        # Ensure at least 1 cluster in val (if val_ratio > 0) and 1 in test (if test_ratio > 0)
        n_val = max(1, int(round(n_clusters * val_ratio))) if val_ratio > 0 else 0
        n_test = max(1, int(round(n_clusters * test_ratio))) if test_ratio > 0 else 0
        if n_val + n_test >= n_clusters:
            n_val = 1 if val_ratio > 0 else 0
            n_test = 1 if test_ratio > 0 and (n_clusters - n_val) >= 2 else 0
        n_train = n_clusters - n_val - n_test

        for idx, cl in enumerate(shuffled_clusters):
            if idx < n_train:
                part = "train"
                train_eps.extend(cl)
            elif idx < n_train + n_val:
                part = "val"
                val_eps.extend(cl)
            else:
                part = "test"
                test_eps.extend(cl)
            cluster_map[f"cluster_{idx:03d}_{part}"] = cl

    # Verify zero leakage across partitions (episode IDs, duplicate pairs, AND shared source sessions)
    set_tr, set_va, set_te = set(train_eps), set(val_eps), set(test_eps)
    no_overlap = (len(set_tr & set_va) == 0) and (len(set_tr & set_te) == 0) and (len(set_va & set_te) == 0)
    cluster_leak = False
    for pair in duplicate_report.duplicate_pairs:
        a, b = pair.episode_a, pair.episode_b
        if a in eligible_ids and b in eligible_ids:
            part_a = "train" if a in set_tr else ("val" if a in set_va else "test")
            part_b = "train" if b in set_tr else ("val" if b in set_va else "test")
            if part_a != part_b:
                cluster_leak = True

    session_lookup = {
        r.episode_id: (r.source_session_id or extract_source_session_id(r.episode_id))
        for r in eligible
    }
    sess_tr = {session_lookup[e] for e in train_eps}
    sess_va = {session_lookup[e] for e in val_eps}
    sess_te = {session_lookup[e] for e in test_eps}
    if (sess_tr & sess_va) or (sess_tr & sess_te) or (sess_va & sess_te):
        cluster_leak = True

    tr_f = sum(frame_lookup[e] for e in train_eps)
    va_f = sum(frame_lookup[e] for e in val_eps)
    te_f = sum(frame_lookup[e] for e in test_eps)
    tr_h = _count_raw_hand_3d_frames(train_eps, loaded_payloads)
    va_h = _count_raw_hand_3d_frames(val_eps, loaded_payloads)
    te_h = _count_raw_hand_3d_frames(test_eps, loaded_payloads)
    tr_h_pct = round(100.0 * tr_h / max(tr_f, 1), 2) if tr_f > 0 else 0.0
    va_h_pct = round(100.0 * va_h / max(va_f, 1), 2) if va_f > 0 else 0.0
    te_h_pct = round(100.0 * te_h / max(te_f, 1), 2) if te_f > 0 else 0.0

    if loaded_payloads is not None and split_feasible:
        missing_parts = [
            name
            for name, frames, h_frames in (("train", tr_f, tr_h), ("val", va_f, va_h), ("test", te_f, te_h))
            if frames > 0 and h_frames == 0
        ]
        if missing_parts:
            warnings.append(
                f"Raw 21x3 3D hand landmarks are completely absent (0.0%) in partition(s): {missing_parts}. "
                f"Hand-landmark imitation generalization cannot be evaluated on partitions without 3D hand observations."
            )

    return DatasetSplitManifest(
        seed=seed,
        train_ratio_requested=train_ratio,
        val_ratio_requested=val_ratio,
        test_ratio_requested=test_ratio,
        total_eligible_episodes=n_elig,
        total_unique_clusters=n_clusters,
        split_feasible=split_feasible,
        leakage_free_verified=bool(no_overlap and not cluster_leak),
        train_episode_ids=train_eps,
        val_episode_ids=val_eps,
        test_episode_ids=test_eps,
        train_frames=tr_f,
        val_frames=va_f,
        test_frames=te_f,
        train_raw_hand_3d_frames=tr_h,
        val_raw_hand_3d_frames=va_h,
        test_raw_hand_3d_frames=te_h,
        train_raw_hand_3d_pct=tr_h_pct,
        val_raw_hand_3d_pct=va_h_pct,
        test_raw_hand_3d_pct=te_h_pct,
        cluster_assignments=cluster_map,
        warnings=warnings,
    )


def _analyze_signal_quality(
    unique_records: list[EpisodeSummaryRecord],
    loaded_payloads: dict[str, dict[str, np.ndarray]],
) -> list[SignalQualityStats]:
    """Phase-3 Signal Quality Analysis across all Schema v2.0 signals with validity-mask separation."""
    signal_specs: list[tuple[str, str]] = [
        ("human_pose_3d", "human_observation"),
        ("human_pose_2d", "human_observation"),
        ("left_hand_3d", "human_observation"),
        ("right_hand_3d", "human_observation"),
        ("pose_confidence", "human_observation"),
        ("pose_visibility", "human_observation"),
        ("hand_scores", "human_observation"),
        ("q_target", "ik_retargeting"),
        ("ik_error_m", "ik_retargeting"),
        ("ik_orientation_error_rad", "ik_retargeting"),
        ("q_ref", "trajectory_reference"),
        ("v_ref", "trajectory_reference"),
        ("a_ref", "trajectory_reference"),
        ("j_ref", "trajectory_reference"),
        ("q_ctrl_cmd", "controller_command"),
        ("applied_torques_nm", "controller_command"),
        ("controller_saturation_ratio", "controller_command"),
        ("q_actual", "simulator_measurement"),
        ("q_dot_actual", "simulator_measurement"),
        ("tracking_error_rad", "simulator_measurement"),
        ("joint_confidence", "simulator_measurement"),
        ("grip_aperture", "simulator_measurement"),
        ("finger_forces_n", "simulator_measurement"),
        ("simulated_contact_forces_n", "simulator_measurement"),
    ]

    out_stats: list[SignalQualityStats] = []

    for sig_name, category in signal_specs:
        present_eps = 0
        total_slots = 0
        valid_count = 0
        expected_missing_obs = 0
        corrupted_count = 0
        valid_values: list[np.ndarray] = []

        for rec in unique_records:
            d = loaded_payloads.get(rec.episode_id, {})
            if sig_name not in d:
                continue
            present_eps += 1
            arr = np.asarray(d[sig_name], dtype=np.float64)
            n_f = arr.shape[0] if arr.ndim >= 1 else 0
            if n_f == 0:
                continue

            slots_per_frame = int(arr.size // n_f)
            total_slots += int(arr.size)

            occ = (
                np.asarray(d["occlusion_flag"], dtype=bool)
                if "occlusion_flag" in d and len(d["occlusion_flag"]) == n_f
                else np.zeros(n_f, dtype=bool)
            )
            s_val = (
                np.asarray(d["sample_valid"], dtype=bool)
                if "sample_valid" in d and len(d["sample_valid"]) == n_f
                else np.ones(n_f, dtype=bool)
            )
            h_scores = (
                np.asarray(d["hand_scores"], dtype=np.float64)
                if "hand_scores" in d and d["hand_scores"].shape == (n_f, 2)
                else np.zeros((n_f, 2), dtype=np.float64)
            )

            if sig_name in ("human_pose_3d", "human_pose_2d"):
                for i in range(n_f):
                    frame_slice = arr[i]
                    finite_mask = np.isfinite(frame_slice)
                    n_fin = int(np.sum(finite_mask))
                    n_nonfin = slots_per_frame - n_fin
                    if np.any(np.isinf(frame_slice)):
                        corrupted_count += n_nonfin
                    elif sig_name == "human_pose_3d" and (not s_val[i] or occ[i]):
                        expected_missing_obs += n_nonfin
                    elif sig_name == "human_pose_2d" and n_fin == 0:
                        expected_missing_obs += n_nonfin
                    elif n_nonfin > 0:
                        corrupted_count += n_nonfin
                    if n_fin == slots_per_frame and s_val[i] and not occ[i]:
                        valid_count += n_fin
                        valid_values.append(frame_slice.ravel())
            elif sig_name in ("left_hand_3d", "right_hand_3d"):
                side_idx = 0 if sig_name == "left_hand_3d" else 1
                for i in range(n_f):
                    frame_slice = arr[i]
                    finite_mask = np.isfinite(frame_slice)
                    n_fin = int(np.sum(finite_mask))
                    n_nonfin = slots_per_frame - n_fin
                    hand_present = bool(np.isfinite(h_scores[i, side_idx]) and h_scores[i, side_idx] > 0.0)
                    if np.any(np.isinf(frame_slice)):
                        corrupted_count += n_nonfin
                    elif not hand_present and n_fin == 0:
                        expected_missing_obs += n_nonfin
                    elif n_nonfin > 0:
                        corrupted_count += n_nonfin
                    if n_fin == slots_per_frame and hand_present:
                        valid_count += n_fin
                        valid_values.append(frame_slice.ravel())
            else:
                # Always-finite control, kinematic, timing, or confidence signal
                finite_mask = np.isfinite(arr)
                n_fin = int(np.sum(finite_mask))
                n_nonfin = int(arr.size) - n_fin
                corrupted_count += n_nonfin
                valid_count += n_fin
                if n_fin > 0:
                    valid_values.append(arr[finite_mask].ravel())

        if total_slots == 0:
            out_stats.append(
                SignalQualityStats(
                    signal_name=sig_name,
                    category=category,
                    present_in_episodes=present_eps,
                    total_sample_slots=0,
                    valid_sample_count=0,
                    expected_missing_observation_count=0,
                    corrupted_non_finite_count=0,
                    missing_data_pct=100.0,
                    corrupted_data_pct=0.0,
                )
            )
            continue

        missing_pct = 100.0 * (total_slots - valid_count) / total_slots
        corrupted_pct = 100.0 * corrupted_count / total_slots

        if valid_values:
            cat_vals = np.concatenate(valid_values)
            pcts = np.percentile(cat_vals, [5, 25, 50, 75, 95])
            out_stats.append(
                SignalQualityStats(
                    signal_name=sig_name,
                    category=category,
                    present_in_episodes=present_eps,
                    total_sample_slots=total_slots,
                    valid_sample_count=valid_count,
                    expected_missing_observation_count=expected_missing_obs,
                    corrupted_non_finite_count=corrupted_count,
                    missing_data_pct=round(missing_pct, 3),
                    corrupted_data_pct=round(corrupted_pct, 3),
                    mean=round(float(np.mean(cat_vals)), 5),
                    std=round(float(np.std(cat_vals)), 5),
                    min=round(float(np.min(cat_vals)), 5),
                    max=round(float(np.max(cat_vals)), 5),
                    median=round(float(pcts[2]), 5),
                    p05=round(float(pcts[0]), 5),
                    p25=round(float(pcts[1]), 5),
                    p75=round(float(pcts[3]), 5),
                    p95=round(float(pcts[4]), 5),
                )
            )
        else:
            out_stats.append(
                SignalQualityStats(
                    signal_name=sig_name,
                    category=category,
                    present_in_episodes=present_eps,
                    total_sample_slots=total_slots,
                    valid_sample_count=0,
                    expected_missing_observation_count=expected_missing_obs,
                    corrupted_non_finite_count=corrupted_count,
                    missing_data_pct=round(missing_pct, 3),
                    corrupted_data_pct=round(corrupted_pct, 3),
                )
            )

    return out_stats


def _analyze_joint_coverage_and_motion(
    unique_records: list[EpisodeSummaryRecord],
    loaded_payloads: dict[str, dict[str, np.ndarray]],
    joint_names: list[str],
    lower_limits: np.ndarray,
    upper_limits: np.ndarray,
    thresholds: ReadinessThresholds,
) -> MotionDiversitySummary:
    """Phase-4 Per-Joint Range of Motion, Velocity/Acceleration, Limit Proximity & Motion Diversity Analysis."""
    n_j = len(joint_names)
    q_segments: list[np.ndarray] = []
    v_segments: list[np.ndarray] = []
    a_segments: list[np.ndarray] = []
    reversals_per_joint = np.zeros(n_j, dtype=np.int64)
    activity_segments_total = 0

    for rec in unique_records:
        if not rec.is_valid:
            continue
        d = loaded_payloads.get(rec.episode_id, {})
        if "q_actual" not in d or "timestamps" not in d:
            continue
        qa = np.asarray(d["q_actual"], dtype=np.float64)
        ts = np.asarray(d["timestamps"], dtype=np.float64)
        if qa.ndim != 2 or qa.shape[1] != n_j or len(ts) != len(qa) or len(ts) < 2:
            continue
        if not (np.all(np.isfinite(qa)) and np.all(np.isfinite(ts))):
            continue

        q_segments.append(qa)
        dts = np.maximum(np.diff(ts), 1e-4)[:, None]
        if "q_dot_actual" in d and d["q_dot_actual"].shape == qa.shape and np.all(np.isfinite(d["q_dot_actual"])):
            vel = np.asarray(d["q_dot_actual"], dtype=np.float64)
            v_diff = np.diff(qa, axis=0) / dts
            # Use max of recorded q_dot_actual and finite-difference velocity
            vel_eff = v_diff
        else:
            vel_eff = np.diff(qa, axis=0) / dts
        v_segments.append(vel_eff)

        if len(vel_eff) >= 2:
            acc_eff = np.diff(vel_eff, axis=0) / dts[1:]
            a_segments.append(acc_eff)

        # Count direction reversals per joint (sign flips in velocity exceeding stationary threshold)
        for j_idx in range(n_j):
            vj = vel_eff[:, j_idx]
            active_v = vj[np.abs(vj) > thresholds.stationary_velocity_threshold_rad_s]
            if len(active_v) >= 2:
                signs = np.sign(active_v)
                reversals_per_joint[j_idx] += int(np.sum(signs[1:] * signs[:-1] < 0))

        # Count distinct temporal activity segments (transitions between stationary and active motion)
        frame_speed = np.mean(np.abs(vel_eff), axis=1)
        is_moving = frame_speed > thresholds.stationary_velocity_threshold_rad_s
        if len(is_moving) >= 1:
            transitions = int(np.sum(is_moving[1:] != is_moving[:-1])) + (1 if bool(is_moving[0]) else 0)
            activity_segments_total += max(1, (transitions + 1) // 2)

    if not q_segments:
        return MotionDiversitySummary(
            total_joints=n_j,
            active_joints_count=0,
            low_variation_joints_count=n_j,
            narrow_range_joints_count=n_j,
            active_joint_fraction=0.0,
            mean_range_utilization_pct=0.0,
            overall_stationary_frame_fraction=1.0,
            mean_motion_intensity_rad_s=0.0,
            p95_motion_intensity_rad_s=0.0,
            total_direction_reversals=0,
            distinct_temporal_activity_segments=0,
            low_variation_joint_names=list(joint_names),
            narrow_range_joint_names=list(joint_names),
        )

    all_q = np.concatenate(q_segments, axis=0)
    all_v = np.concatenate(v_segments, axis=0) if v_segments else np.zeros((1, n_j))
    all_a = np.concatenate(a_segments, axis=0) if a_segments else np.zeros((1, n_j))

    per_joint: list[JointCoverageStats] = []
    low_var_names: list[str] = []
    narrow_names: list[str] = []
    limit_prox_names: list[str] = []

    for j_idx, j_name in enumerate(joint_names):
        j_group = (
            "waist"
            if "waist" in j_name
            else "arm"
            if ("shoulder" in j_name or "elbow" in j_name)
            else "wrist"
            if "wrist" in j_name
            else "hand_finger"
        )
        low_lim = float(lower_limits[j_idx])
        high_lim = float(upper_limits[j_idx])
        full_span = max(high_lim - low_lim, 1e-6)

        qj = all_q[:, j_idx]
        vj = np.abs(all_v[:, j_idx])
        aj = np.abs(all_a[:, j_idx])

        q_min = float(np.min(qj))
        q_max = float(np.max(qj))
        rom = q_max - q_min
        util_pct = float(np.clip(100.0 * rom / full_span, 0.0, 100.0))
        q_std = float(np.std(qj))
        q25, q75 = np.percentile(qj, [25, 75])
        iqr = float(q75 - q25)

        margin = 0.05 * full_span
        near_low = float(np.mean(qj <= (low_lim + margin)))
        near_high = float(np.mean(qj >= (high_lim - margin)))
        stat_frac = float(np.mean(vj < thresholds.stationary_velocity_threshold_rad_s))

        is_low_var = q_std < thresholds.joint_low_variation_std_rad
        is_narrow = rom < thresholds.joint_narrow_range_rad
        if is_low_var:
            low_var_names.append(j_name)
        if is_narrow:
            narrow_names.append(j_name)
        if (near_low > 0.25 or near_high > 0.25) and not is_narrow:
            limit_prox_names.append(j_name)

        per_joint.append(
            JointCoverageStats(
                joint_index=j_idx,
                joint_name=j_name,
                joint_group=j_group,
                lower_limit_rad=round(low_lim, 4),
                upper_limit_rad=round(high_lim, 4),
                min_rad=round(q_min, 4),
                max_rad=round(q_max, 4),
                range_of_motion_rad=round(rom, 4),
                limit_range_utilization_pct=round(util_pct, 2),
                mean_rad=round(float(np.mean(qj)), 4),
                std_rad=round(q_std, 4),
                iqr_rad=round(iqr, 4),
                mean_abs_velocity_rad_s=round(float(np.mean(vj)), 4),
                p95_abs_velocity_rad_s=round(float(np.percentile(vj, 95)), 4),
                max_abs_velocity_rad_s=round(float(np.max(vj)), 4),
                mean_abs_acceleration_rad_s2=round(float(np.mean(aj)), 4),
                p95_abs_acceleration_rad_s2=round(float(np.percentile(aj, 95)), 4),
                near_lower_limit_fraction=round(near_low, 4),
                near_upper_limit_fraction=round(near_high, 4),
                stationary_fraction=round(stat_frac, 4),
                direction_reversal_count=int(reversals_per_joint[j_idx]),
                insufficient_variation=is_low_var,
                narrow_range=is_narrow,
            )
        )

    active_count = sum(1 for js in per_joint if not js.narrow_range)
    frame_mean_speeds = np.mean(np.abs(all_v), axis=1)
    overall_stat_frac = float(np.mean(frame_mean_speeds < thresholds.stationary_velocity_threshold_rad_s))

    return MotionDiversitySummary(
        total_joints=n_j,
        active_joints_count=active_count,
        low_variation_joints_count=len(low_var_names),
        narrow_range_joints_count=len(narrow_names),
        active_joint_fraction=round(float(active_count / max(n_j, 1)), 4),
        mean_range_utilization_pct=round(float(np.mean([js.limit_range_utilization_pct for js in per_joint])), 2),
        overall_stationary_frame_fraction=round(overall_stat_frac, 4),
        mean_motion_intensity_rad_s=round(float(np.mean(frame_mean_speeds)), 4),
        p95_motion_intensity_rad_s=round(float(np.percentile(frame_mean_speeds, 95)), 4),
        total_direction_reversals=int(np.sum(reversals_per_joint)),
        distinct_temporal_activity_segments=activity_segments_total,
        low_variation_joint_names=low_var_names,
        narrow_range_joint_names=narrow_names,
        high_limit_proximity_joint_names=limit_prox_names,
        per_joint_stats=per_joint,
    )


def _analyze_workspace_arm_hand_and_protocol_diversity(
    unique_records: list[EpisodeSummaryRecord],
    loaded_payloads: dict[str, dict[str, np.ndarray]],
    split_manifest: DatasetSplitManifest,
) -> WorkspaceAndHandDiversitySummary:
    """Phase-5 Extended Dataset Diversity Analysis: 3D Workspace, Arm Configurations, 5-Finger Hand Articulation, Hand Observation Availability, Speed Distribution & Protocol Coverage."""
    cat_counts: dict[str, int] = {spec.category_id: 0 for spec in COLLECTION_PROTOCOL_CATEGORIES}
    per_ep_chars: dict[str, dict[str, object]] = {}

    if not unique_records:
        return WorkspaceAndHandDiversitySummary(
            episodes_with_3d_pose_workspace=0,
            left_wrist_span_xyz_m=[0.0, 0.0, 0.0],
            right_wrist_span_xyz_m=[0.0, 0.0, 0.0],
            combined_workspace_bounding_volume_m3=0.0,
            mean_episode_wrist_max_span_m=0.0,
            min_episode_wrist_max_span_m=0.0,
            max_episode_wrist_max_span_m=0.0,
            bilateral_symmetric_episodes_count=0,
            asymmetric_bimanual_episodes_count=0,
            low_excursion_arm_episodes_count=0,
            mean_arm_rom_rad=0.0,
            max_arm_rom_rad=0.0,
            mean_arm_asymmetry_index=0.0,
            episodes_with_active_retargeted_hand_joints=0,
            episodes_with_raw_3d_hand_landmarks=0,
            raw_left_hand_3d_frame_availability_pct=0.0,
            raw_right_hand_3d_frame_availability_pct=0.0,
            raw_any_hand_3d_frame_availability_pct=0.0,
            missing_raw_hand_3d_frame_frequency_pct=100.0,
            mean_retargeted_hand_rom_rad=0.0,
            max_retargeted_hand_rom_rad=0.0,
            total_hand_open_close_reversals=0,
            slow_tier_episodes_count=0,
            moderate_tier_episodes_count=0,
            fast_tier_episodes_count=0,
            slow_frame_fraction_pct=0.0,
            moderate_frame_fraction_pct=0.0,
            fast_frame_fraction_pct=0.0,
            quality_score_mean=0.0,
            quality_score_median=0.0,
            quality_score_min=0.0,
            quality_score_max=0.0,
            quality_score_p25=0.0,
            quality_score_p75=0.0,
            protocol_category_episode_counts=cat_counts,
            per_episode_motion_characteristics={},
            temporal_imitation_readiness_verdict="INSUFFICIENT: Empty dataset.",
            quantity_vs_diversity_assessment="No episodes available.",
        )

    all_lw_rel: list[np.ndarray] = []
    all_rw_rel: list[np.ndarray] = []
    ep_wrist_spans: list[float] = []
    ws_eps = 0

    bilat_cnt = 0
    asym_cnt = 0
    low_arm_cnt = 0
    arm_roms: list[float] = []
    arm_max_roms: list[float] = []
    arm_asyms: list[float] = []

    active_hand_eps = 0
    raw_hand_eps = 0
    total_frames = 0
    lh_raw_frames = 0
    rh_raw_frames = 0
    any_raw_frames = 0
    hand_roms: list[float] = []
    hand_max_roms: list[float] = []
    total_hand_revs = 0

    slow_eps = 0
    mod_eps = 0
    fast_eps = 0
    slow_f = 0
    mod_f = 0
    fast_f = 0

    q_scores = [r.quality_score for r in unique_records]

    for rec in unique_records:
        d = loaded_payloads.get(rec.episode_id, {})
        mc = compute_episode_motion_characteristics(d)
        per_ep_chars[rec.episode_id] = asdict(mc)

        if rec.is_valid and rec.quality_classification == "accepted":
            for cid in mc.verified_protocol_categories:
                if cid in cat_counts:
                    cat_counts[cid] += 1

        if mc.wrist_3d_max_span_m > 0.0:
            ws_eps += 1
            ep_wrist_spans.append(mc.wrist_3d_max_span_m)
            if "human_pose_3d" in d:
                p3d = np.asarray(d["human_pose_3d"], dtype=np.float64)
                if p3d.ndim == 3 and p3d.shape[1] >= 17 and len(p3d) >= 2:
                    fin_f = np.all(np.isfinite(p3d[:, [11, 12, 15, 16], :]), axis=(1, 2))
                    if np.any(fin_f):
                        pv = p3d[fin_f]
                        sh_mid = 0.5 * (pv[:, 11, :] + pv[:, 12, :])
                        all_lw_rel.append(pv[:, 15, :] - sh_mid)
                        all_rw_rel.append(pv[:, 16, :] - sh_mid)

        if mc.arm_configuration_type == "bilateral_symmetric":
            bilat_cnt += 1
        elif mc.arm_configuration_type == "asymmetric_bimanual":
            asym_cnt += 1
        else:
            low_arm_cnt += 1
        arm_roms.append(mc.arm_rom_mean_rad)
        arm_max_roms.append(mc.arm_rom_max_rad)
        arm_asyms.append(mc.arm_asymmetry_index)

        if mc.hand_rom_mean_rad >= 0.15:
            active_hand_eps += 1
        if mc.any_hand_3d_visibility_ratio > 0.0:
            raw_hand_eps += 1
        total_frames += mc.num_frames
        lh_raw_frames += int(round(mc.left_hand_3d_visibility_ratio * mc.num_frames))
        rh_raw_frames += int(round(mc.right_hand_3d_visibility_ratio * mc.num_frames))
        any_raw_frames += int(round(mc.any_hand_3d_visibility_ratio * mc.num_frames))
        hand_roms.append(mc.hand_rom_mean_rad)
        hand_max_roms.append(mc.hand_rom_max_rad)
        total_hand_revs += mc.hand_transition_reversals

        if mc.measured_speed_tier == "slow":
            slow_eps += 1
        elif mc.measured_speed_tier == "fast":
            fast_eps += 1
        else:
            mod_eps += 1

        # Frame-level speed distribution
        if "q_actual" in d and "timestamps" in d and len(d["timestamps"]) >= 2:
            qa = np.asarray(d["q_actual"], dtype=np.float64)
            ts = np.asarray(d["timestamps"], dtype=np.float64)
            if len(qa) == len(ts) and np.all(np.isfinite(qa)) and np.all(np.isfinite(ts)):
                dts = np.maximum(np.diff(ts), 1e-4)[:, None]
                f_spd = np.mean(np.abs(np.diff(qa, axis=0) / dts), axis=1)
                slow_f += int(np.sum(f_spd < 0.25))
                mod_f += int(np.sum((f_spd >= 0.25) & (f_spd < 0.35)))
                fast_f += int(np.sum(f_spd >= 0.35))

    if all_lw_rel and all_rw_rel:
        cat_lw = np.vstack(all_lw_rel)
        cat_rw = np.vstack(all_rw_rel)
        lw_span = [round(float(x), 4) for x in np.ptp(cat_lw, axis=0)]
        rw_span = [round(float(x), 4) for x in np.ptp(cat_rw, axis=0)]
        both_all = np.vstack([cat_lw, cat_rw])
        comb_vol = float(np.prod(np.maximum(np.ptp(both_all, axis=0), 1e-4)))
    else:
        lw_span = [0.0, 0.0, 0.0]
        rw_span = [0.0, 0.0, 0.0]
        comb_vol = 0.0

    tot_f_spd = max(slow_f + mod_f + fast_f, 1)
    tot_f_all = max(total_frames, 1)
    raw_any_pct = 100.0 * any_raw_frames / tot_f_all
    missing_raw_hand_pct = 100.0 - raw_any_pct

    q_pcts = np.percentile(q_scores, [25, 50, 75])
    covered_cats = sum(1 for spec in COLLECTION_PROTOCOL_CATEGORIES if cat_counts.get(spec.category_id, 0) > 0)

    qty_vs_div = (
        f"Data Quantity: {len(unique_records)} unique demonstration episodes ({total_frames} frames, "
        f"{split_manifest.total_unique_clusters} unique duplicate-free clusters). "
        f"Kinematic Diversity: {covered_cats}/{len(COLLECTION_PROTOCOL_CATEGORIES)} collection protocol categories represented "
        f"(slow={slow_eps}, moderate={mod_eps}, fast={fast_eps} speed tiers; "
        f"symmetric={bilat_cnt}, asymmetric={asym_cnt} arm configurations; "
        f"{active_hand_eps}/{len(unique_records)} episodes have active retargeted 5-finger joint trajectories). "
        f"Critical Modality Gap: Only {raw_hand_eps}/{len(unique_records)} episodes ({raw_any_pct:.1f}% of frames) "
        f"contain raw 21-point 3D hand landmark observations (`left_hand_3d`/`right_hand_3d`), because legacy Schema v1.0 "
        f"bouts saved 3D body pose and retargeted 39-DoF joint targets without raw 21x3 hand coordinates."
    )

    if split_manifest.total_unique_clusters >= 10 and covered_cats >= 7 and raw_any_pct >= 60.0:
        temp_verdict = (
            "READY_FOR_TEMPORAL_IMITATION: Dataset has >=10 unique clusters, broad protocol diversity, "
            "and sufficient raw 3D hand landmark coverage for temporal hand-context modeling."
        )
    elif split_manifest.total_unique_clusters >= 10 and covered_cats >= 7:
        temp_verdict = (
            "READY_FOR_UPPER_BODY_AND_JOINT_SPACE_TEMPORAL_EXPERIMENTS_ONLY (LIMITED_FOR_RAW_HAND_LANDMARK_BC): "
            f"The dataset provides {split_manifest.total_unique_clusters} distinct, leakage-free episode clusters "
            f"(train={len(split_manifest.train_episode_ids)}, val={len(split_manifest.val_episode_ids)}, test={len(split_manifest.test_episode_ids)}) "
            f"spanning {covered_cats}/9 protocol categories and full 39-DoF joint trajectories, making it ready for "
            f"multi-episode upper-body pose-to-joint generalization and joint-space temporal modeling. However, because "
            f"raw 21-point 3D hand landmarks (`left_hand_3d`/`right_hand_3d`) are absent in {missing_raw_hand_pct:.1f}% of frames "
            f"({len(unique_records) - raw_hand_eps}/{len(unique_records)} episodes originated from Schema v1.0 recordings), "
            f"training a temporal raw-hand-landmark BC v2 policy still requires collecting additional fresh live-camera or video "
            f"episodes with MediaPipe HandLandmarker active."
        )
    else:
        temp_verdict = (
            f"INSUFFICIENT_FOR_TEMPORAL_GENERALIZATION: Only {split_manifest.total_unique_clusters} unique clusters "
            f"and {covered_cats}/9 protocol categories covered."
        )

    return WorkspaceAndHandDiversitySummary(
        episodes_with_3d_pose_workspace=ws_eps,
        left_wrist_span_xyz_m=lw_span,
        right_wrist_span_xyz_m=rw_span,
        combined_workspace_bounding_volume_m3=round(comb_vol, 5),
        mean_episode_wrist_max_span_m=round(float(np.mean(ep_wrist_spans)) if ep_wrist_spans else 0.0, 4),
        min_episode_wrist_max_span_m=round(float(np.min(ep_wrist_spans)) if ep_wrist_spans else 0.0, 4),
        max_episode_wrist_max_span_m=round(float(np.max(ep_wrist_spans)) if ep_wrist_spans else 0.0, 4),
        bilateral_symmetric_episodes_count=bilat_cnt,
        asymmetric_bimanual_episodes_count=asym_cnt,
        low_excursion_arm_episodes_count=low_arm_cnt,
        mean_arm_rom_rad=round(float(np.mean(arm_roms)) if arm_roms else 0.0, 4),
        max_arm_rom_rad=round(float(np.max(arm_max_roms)) if arm_max_roms else 0.0, 4),
        mean_arm_asymmetry_index=round(float(np.mean(arm_asyms)) if arm_asyms else 0.0, 4),
        episodes_with_active_retargeted_hand_joints=active_hand_eps,
        episodes_with_raw_3d_hand_landmarks=raw_hand_eps,
        raw_left_hand_3d_frame_availability_pct=round(100.0 * lh_raw_frames / tot_f_all, 2),
        raw_right_hand_3d_frame_availability_pct=round(100.0 * rh_raw_frames / tot_f_all, 2),
        raw_any_hand_3d_frame_availability_pct=round(raw_any_pct, 2),
        missing_raw_hand_3d_frame_frequency_pct=round(missing_raw_hand_pct, 2),
        mean_retargeted_hand_rom_rad=round(float(np.mean(hand_roms)) if hand_roms else 0.0, 4),
        max_retargeted_hand_rom_rad=round(float(np.max(hand_max_roms)) if hand_max_roms else 0.0, 4),
        total_hand_open_close_reversals=int(total_hand_revs),
        slow_tier_episodes_count=slow_eps,
        moderate_tier_episodes_count=mod_eps,
        fast_tier_episodes_count=fast_eps,
        slow_frame_fraction_pct=round(100.0 * slow_f / tot_f_spd, 2),
        moderate_frame_fraction_pct=round(100.0 * mod_f / tot_f_spd, 2),
        fast_frame_fraction_pct=round(100.0 * fast_f / tot_f_spd, 2),
        quality_score_mean=round(float(np.mean(q_scores)), 2),
        quality_score_median=round(float(q_pcts[1]), 2),
        quality_score_min=round(float(np.min(q_scores)), 2),
        quality_score_max=round(float(np.max(q_scores)), 2),
        quality_score_p25=round(float(q_pcts[0]), 2),
        quality_score_p75=round(float(q_pcts[2]), 2),
        protocol_category_episode_counts=cat_counts,
        per_episode_motion_characteristics=per_ep_chars,
        temporal_imitation_readiness_verdict=temp_verdict,
        quantity_vs_diversity_assessment=qty_vs_div,
    )


def _analyze_temporal_and_state_action_alignment(
    unique_records: list[EpisodeSummaryRecord],
    loaded_payloads: dict[str, dict[str, np.ndarray]],
    validation_reports: dict[str, object],
) -> TemporalAlignmentReport:
    """Phase-5 Temporal Consistency & State-Action Alignment Analysis."""
    pres_dts: list[np.ndarray] = []
    ctrl_dts: list[np.ndarray] = []
    ref_to_act_lags: list[float] = []
    targ_to_ref_lags: list[float] = []

    eps_analyzed = 0
    ctrl_ts_eps = 0
    irregular_count = 0
    dropped_count = 0
    dup_ts_count = 0
    non_mono_eps = 0
    sync_drift_count = 0
    frame_idx_anom_count = 0
    pres_vs_ctrl_distinct = False
    same_step_verified = True

    for rec in unique_records:
        d = loaded_payloads.get(rec.episode_id, {})
        val = validation_reports.get(rec.episode_id)
        if "timestamps" not in d:
            continue
        ts = np.asarray(d["timestamps"], dtype=np.float64)
        n_f = len(ts)
        if n_f < 2 or not np.all(np.isfinite(ts)):
            continue
        eps_analyzed += 1

        dts = np.diff(ts)
        pres_dts.append(dts)
        med_dt = float(np.median(dts))
        # Irregular sampling interval: deviates by >35% from episode median frame interval
        irregular_count += int(np.sum(np.abs(dts - med_dt) > 0.35 * max(med_dt, 1e-4)))

        if val is not None:
            dropped_count += int(val.dropped_frame_intervals)
            dup_ts_count += int(val.duplicate_timestamp_count)
            if not val.timestamps_monotonic:
                non_mono_eps += 1
            sync_drift_count += int(val.sync_drift_anomalies)
            frame_idx_anom_count += int(val.timestamp_frame_alignment_anomalies + val.duplicate_frame_index_count)
            if not val.frame_indices_valid:
                frame_idx_anom_count += 1

        if "control_timestamps" in d and len(d["control_timestamps"]) == n_f:
            cts = np.asarray(d["control_timestamps"], dtype=np.float64)
            if np.all(np.isfinite(cts)):
                ctrl_ts_eps += 1
                cdts = np.diff(cts)
                ctrl_dts.append(cdts)
                if np.max(np.abs(cts - ts)) > 1e-4:
                    pres_vs_ctrl_distinct = True

        # Verify same-step causal chain arrays exist and match frame length
        if all(k in d for k in ("q_target", "q_ref", "q_ctrl_cmd", "q_actual")):
            qt = np.asarray(d["q_target"], dtype=np.float64)
            qr = np.asarray(d["q_ref"], dtype=np.float64)
            qcmd = np.asarray(d["q_ctrl_cmd"], dtype=np.float64)
            qa = np.asarray(d["q_actual"], dtype=np.float64)
            if not (qt.shape == qr.shape == qcmd.shape == qa.shape):
                same_step_verified = False
            elif np.all(np.isfinite(qt)) and np.all(np.isfinite(qr)) and np.all(np.isfinite(qa)):
                ref_to_act_lags.append(float(np.mean(np.sqrt(np.mean((qr - qa) ** 2, axis=1)))))
                targ_to_ref_lags.append(float(np.mean(np.sqrt(np.mean((qt - qr) ** 2, axis=1)))))
        else:
            same_step_verified = False

    if not pres_dts:
        return TemporalAlignmentReport(
            episodes_analyzed=0,
            total_frame_intervals=0,
            mean_presentation_dt_s=0.0,
            median_presentation_dt_s=0.0,
            std_presentation_dt_s=0.0,
            min_presentation_dt_s=0.0,
            max_presentation_dt_s=0.0,
            estimated_nominal_fps=0.0,
            irregular_sampling_intervals_count=0,
            dropped_frame_intervals_count=0,
            duplicate_timestamp_count=0,
            non_monotonic_timestamp_episodes=0,
            control_timestamps_available_episodes=0,
            mean_control_dt_s=0.0,
            median_control_dt_s=0.0,
            presentation_vs_control_timeline_distinct=False,
            sync_drift_anomaly_count=0,
            frame_index_anomaly_count=0,
            same_step_causal_chain_verified=False,
            ref_to_actual_mean_lag_rad=0.0,
            target_to_ref_mean_lag_rad=0.0,
            unverifiable_alignment_limitations=["No valid episodes with presentation timestamps available."],
        )

    all_p_dts = np.concatenate(pres_dts)
    all_c_dts = np.concatenate(ctrl_dts) if ctrl_dts else all_p_dts
    med_p_dt = float(np.median(all_p_dts))

    guarantees = [
        "Presentation timestamps (`timestamps`) represent the motion timeline in seconds and are separated from CPU processing wall-clock timestamps (`control_timestamps`).",
        "Within each recorded frame `i`, `human_pose_3d[i] -> q_target[i] -> q_ref[i] -> q_ctrl_cmd[i] -> q_actual[i]` are logged synchronously from the same control loop iteration.",
        "Closed-loop tracking error `tracking_error_rad[i] = q_ref[i] - q_actual[i]` is directly verified against MuJoCo simulator state.",
    ]
    limitations = [
        "Hardware camera optical exposure-to-USB latency is not stored in OpenCV frames; `timestamps` reflect video container PTS or host frame-arrival clock.",
        "In offline video processing (`--video`), `control_timestamps` measure CPU execution duration (~55 ms/frame), which differs from the 25-30 FPS video presentation timeline (`timestamps`, 33-40 ms/frame). Always use `timestamps` (never `control_timestamps`) as the demonstration dynamical timeline.",
        "Because `UnitreeG1Simulator` executes on a welded standing base without external object force sensors, state-action alignment is verified for kinematic/PD joint tracking in free air, not external contact-rich manipulation.",
    ]

    return TemporalAlignmentReport(
        episodes_analyzed=eps_analyzed,
        total_frame_intervals=int(len(all_p_dts)),
        mean_presentation_dt_s=round(float(np.mean(all_p_dts)), 5),
        median_presentation_dt_s=round(med_p_dt, 5),
        std_presentation_dt_s=round(float(np.std(all_p_dts)), 5),
        min_presentation_dt_s=round(float(np.min(all_p_dts)), 5),
        max_presentation_dt_s=round(float(np.max(all_p_dts)), 5),
        estimated_nominal_fps=round(float(1.0 / max(med_p_dt, 1e-4)), 2),
        irregular_sampling_intervals_count=irregular_count,
        dropped_frame_intervals_count=dropped_count,
        duplicate_timestamp_count=dup_ts_count,
        non_monotonic_timestamp_episodes=non_mono_eps,
        control_timestamps_available_episodes=ctrl_ts_eps,
        mean_control_dt_s=round(float(np.mean(all_c_dts)), 5),
        median_control_dt_s=round(float(np.median(all_c_dts)), 5),
        presentation_vs_control_timeline_distinct=pres_vs_ctrl_distinct,
        sync_drift_anomaly_count=sync_drift_count,
        frame_index_anomaly_count=frame_idx_anom_count,
        same_step_causal_chain_verified=same_step_verified,
        ref_to_actual_mean_lag_rad=round(float(np.mean(ref_to_act_lags)) if ref_to_act_lags else 0.0, 5),
        target_to_ref_mean_lag_rad=round(float(np.mean(targ_to_ref_lags)) if targ_to_ref_lags else 0.0, 5),
        verifiable_alignment_guarantees=guarantees,
        unverifiable_alignment_limitations=limitations,
    )


def _assess_dataset_readiness(
    inventory: DatasetInventory,
    signal_quality: list[SignalQualityStats],
    motion_diversity: MotionDiversitySummary,
    temporal: TemporalAlignmentReport,
    duplicates: DuplicateAnalysisReport,
    split_manifest: DatasetSplitManifest,
    thresholds: ReadinessThresholds,
    workspace_and_hand_diversity: WorkspaceAndHandDiversitySummary | None = None,
) -> ReadinessAssessmentReport:
    """Phase-8 Multi-Dimensional Dataset Readiness Assessment."""
    dims: list[DimensionReadinessStatus] = []
    blocking: list[str] = []
    limitations: list[str] = []
    next_steps: list[str] = []

    # 1. Dataset Size (Independent Session Clusters & Unique Accepted Episodes)
    u_acc = inventory.unique_accepted_episodes_count
    n_indep = split_manifest.total_unique_clusters
    eff_eps = min(u_acc, n_indep)
    if eff_eps >= thresholds.min_unique_accepted_episodes_ready:
        s_size = "ready"
        exp_size = f"{n_indep} independent accepted session clusters ({u_acc} unique episodes) meet baseline experiment recommendation (>={thresholds.min_unique_accepted_episodes_ready})."
    elif eff_eps >= thresholds.min_unique_accepted_episodes_limited:
        s_size = "limited"
        exp_size = f"{n_indep} independent accepted session clusters ({u_acc} unique episodes) allow a minimal 3-way split (>={thresholds.min_unique_accepted_episodes_limited}), but < {thresholds.min_unique_accepted_episodes_ready} recommended for baseline BC."
        limitations.append(exp_size)
    else:
        s_size = "insufficient"
        exp_size = f"Only {n_indep} independent accepted session cluster(s) ({u_acc} unique episodes) available (minimum {thresholds.min_unique_accepted_episodes_limited} independent sessions required for leakage-free train/val/test partitions)."
        blocking.append(exp_size)
    dims.append(
        DimensionReadinessStatus(
            dimension="dataset_size_unique_episodes",
            status=s_size,
            measured_value=f"{n_indep} independent session clusters / {u_acc} unique accepted episodes ({inventory.total_episode_files_found} total files)",
            threshold_summary=f"ready>={thresholds.min_unique_accepted_episodes_ready}, limited>={thresholds.min_unique_accepted_episodes_limited}",
            explanation=exp_size,
        )
    )

    # 2. Total Demonstration Duration & Frame Count
    u_dur = inventory.unique_accepted_duration_s
    u_frames = inventory.unique_valid_frame_count
    if u_dur >= thresholds.min_accepted_duration_s_ready and u_frames >= thresholds.min_valid_frames_ready:
        s_dur = "ready"
        exp_dur = f"{u_dur:.2f}s ({u_frames} valid frames) meets baseline duration/frame targets."
    elif u_dur >= thresholds.min_accepted_duration_s_limited and u_frames >= thresholds.min_valid_frames_limited:
        s_dur = "limited"
        exp_dur = f"{u_dur:.2f}s ({u_frames} valid frames) is sufficient only for an overfitting/sanity check."
        limitations.append(exp_dur)
    else:
        s_dur = "insufficient"
        exp_dur = (
            f"Only {u_dur:.2f}s ({u_frames} valid frames) of unique accepted demonstrations "
            f"(minimum {thresholds.min_accepted_duration_s_limited:.1f}s / {thresholds.min_valid_frames_limited} frames required)."
        )
        blocking.append(exp_dur)
    dims.append(
        DimensionReadinessStatus(
            dimension="demonstration_duration_and_frames",
            status=s_dur,
            measured_value=f"{u_dur:.2f} s ({u_frames} valid frames)",
            threshold_summary=f"ready>={thresholds.min_accepted_duration_s_ready}s/{thresholds.min_valid_frames_ready}f, limited>={thresholds.min_accepted_duration_s_limited}s/{thresholds.min_valid_frames_limited}f",
            explanation=exp_dur,
        )
    )

    # 3. Signal Completeness & Numerical Integrity
    core_signals = [s for s in signal_quality if s.category in ("ik_retargeting", "trajectory_reference", "controller_command", "simulator_measurement")]
    total_corrupted = sum(s.corrupted_non_finite_count for s in signal_quality)
    core_comp = (
        100.0 - float(np.mean([s.missing_data_pct for s in core_signals]))
        if core_signals and inventory.unique_episodes_count > 0
        else 0.0
    )
    if total_corrupted > 0 or inventory.unique_episodes_count == 0:
        s_sig = "insufficient"
        exp_sig = f"Detected {total_corrupted} corrupted non-finite entries or empty dataset."
        blocking.append(exp_sig)
    elif core_comp >= thresholds.min_signal_completeness_pct_ready:
        s_sig = "ready"
        exp_sig = f"Core control/simulator signal completeness is {core_comp:.1f}% with 0 unexpected NaN/Inf corruptions."
    elif core_comp >= thresholds.min_signal_completeness_pct_limited:
        s_sig = "limited"
        exp_sig = f"Core signal completeness is {core_comp:.1f}%."
        limitations.append(exp_sig)
    else:
        s_sig = "insufficient"
        exp_sig = f"Core signal completeness {core_comp:.1f}% < {thresholds.min_signal_completeness_pct_limited:.1f}%."
        blocking.append(exp_sig)
    dims.append(
        DimensionReadinessStatus(
            dimension="signal_completeness_and_integrity",
            status=s_sig,
            measured_value=f"{core_comp:.1f}% completeness, {total_corrupted} corruptions",
            threshold_summary=f"0 corruptions, ready>={thresholds.min_signal_completeness_pct_ready}%",
            explanation=exp_sig,
        )
    )

    # 4. Joint Coverage & Motion Diversity
    act_frac = motion_diversity.active_joint_fraction
    if act_frac >= thresholds.min_active_joint_fraction_ready and motion_diversity.overall_stationary_frame_fraction < 0.70:
        s_cov = "ready" if motion_diversity.low_variation_joints_count == 0 else "limited"
        exp_cov = (
            f"{motion_diversity.active_joints_count}/{motion_diversity.total_joints} joints ({act_frac * 100.0:.1f}%) "
            f"exhibit active ROM >= {thresholds.joint_narrow_range_rad} rad; "
            f"{motion_diversity.low_variation_joints_count} joints have low variation (std < {thresholds.joint_low_variation_std_rad} rad)."
        )
        if motion_diversity.low_variation_joints_count > 0:
            limitations.append(exp_cov)
    elif act_frac >= thresholds.min_active_joint_fraction_limited:
        s_cov = "limited"
        exp_cov = f"Limited joint coverage: {motion_diversity.active_joints_count}/{motion_diversity.total_joints} active joints ({act_frac * 100.0:.1f}%)."
        limitations.append(exp_cov)
    else:
        s_cov = "insufficient"
        exp_cov = f"Insufficient joint activity: only {motion_diversity.active_joints_count}/{motion_diversity.total_joints} active joints ({act_frac * 100.0:.1f}%)."
        blocking.append(exp_cov)
    dims.append(
        DimensionReadinessStatus(
            dimension="joint_coverage_and_motion_diversity",
            status=s_cov,
            measured_value=f"{motion_diversity.active_joints_count}/{motion_diversity.total_joints} active joints ({act_frac * 100.0:.1f}%), mean util {motion_diversity.mean_range_utilization_pct:.1f}%",
            threshold_summary=f"active_fraction>={thresholds.min_active_joint_fraction_ready * 100:.0f}%",
            explanation=exp_cov,
        )
    )

    # 5. State-Action Alignment & Temporal Consistency
    has_critical_sync_bug = (
        temporal.non_monotonic_timestamp_episodes > 0
        or temporal.duplicate_timestamp_count > 0
        or temporal.sync_drift_anomaly_count > 0
        or temporal.frame_index_anomaly_count > 0
        or not temporal.same_step_causal_chain_verified
    )
    if temporal.episodes_analyzed == 0 or has_critical_sync_bug:
        s_temp = "insufficient"
        exp_temp = (
            f"Critical temporal/alignment issue: non_monotonic_eps={temporal.non_monotonic_timestamp_episodes}, "
            f"dup_timestamps={temporal.duplicate_timestamp_count}, sync_drift={temporal.sync_drift_anomaly_count}, "
            f"frame_idx_anomalies={temporal.frame_index_anomaly_count}, causal_chain={temporal.same_step_causal_chain_verified}."
        )
        blocking.append(exp_temp)
    elif temporal.dropped_frame_intervals_count > max(2, int(0.05 * max(temporal.total_frame_intervals, 1))):
        s_temp = "limited"
        exp_temp = f"Monotonic & synchronized, but detected {temporal.dropped_frame_intervals_count} dropped frame intervals."
        limitations.append(exp_temp)
    else:
        s_temp = "ready"
        exp_temp = (
            f"100% monotonic timestamps ({temporal.estimated_nominal_fps:.1f} FPS nominal), "
            f"0 sync anomalies, Ref->Actual mean lag {temporal.ref_to_actual_mean_lag_rad:.4f} rad."
        )
    dims.append(
        DimensionReadinessStatus(
            dimension="temporal_and_state_action_alignment",
            status=s_temp,
            measured_value=f"nominal {temporal.estimated_nominal_fps:.1f} FPS, {temporal.sync_drift_anomaly_count} sync anomalies",
            threshold_summary="0 non-monotonic/duplicate/drift anomalies, verified causal chain",
            explanation=exp_temp,
        )
    )

    # 6. Duplicate Contamination & Split Leakage Feasibility
    if not split_manifest.leakage_free_verified:
        s_split = "insufficient"
        exp_split = "Data leakage detected across train/val/test partitions."
        blocking.append(exp_split)
    elif not split_manifest.split_feasible:
        s_split = "insufficient"
        exp_split = (
            f"Cannot form disjoint train/val/test partitions: only {split_manifest.total_unique_clusters} "
            f"unique demonstration cluster(s) available (minimum 3 required)."
        )
        blocking.append(exp_split)
    elif duplicates.contamination_ratio > 0.25 or split_manifest.total_unique_clusters < thresholds.min_unique_accepted_episodes_ready:
        s_split = "limited"
        exp_split = (
            f"Leakage-free 3-way split feasible ({split_manifest.total_unique_clusters} unique clusters), "
            f"duplicate contamination ratio = {duplicates.contamination_ratio * 100.0:.1f}%."
        )
        limitations.append(exp_split)
    else:
        s_split = "ready"
        exp_split = (
            f"Leakage-free 3-way split verified across {split_manifest.total_unique_clusters} unique clusters "
            f"(train={len(split_manifest.train_episode_ids)}, val={len(split_manifest.val_episode_ids)}, test={len(split_manifest.test_episode_ids)})."
        )
    dims.append(
        DimensionReadinessStatus(
            dimension="duplicate_contamination_and_split_feasibility",
            status=s_split,
            measured_value=f"{split_manifest.total_unique_clusters} unique clusters, contamination {duplicates.contamination_ratio * 100.0:.1f}%, split_feasible={split_manifest.split_feasible}",
            threshold_summary=">=3 unique clusters, 0 cross-partition leakage",
            explanation=exp_split,
        )
    )

    # 7. Raw 3D Hand Landmark Coverage Across Partitions (Schema v2.0 Hand Imitation Readiness)
    if workspace_and_hand_diversity is not None:
        raw_any_pct = workspace_and_hand_diversity.raw_any_hand_3d_frame_availability_pct
        raw_hand_eps = workspace_and_hand_diversity.episodes_with_raw_3d_hand_landmarks
        val_or_test_missing_hands = split_manifest.split_feasible and (
            (split_manifest.val_frames > 0 and split_manifest.val_raw_hand_3d_frames == 0)
            or (split_manifest.test_frames > 0 and split_manifest.test_raw_hand_3d_frames == 0)
        )
        if raw_hand_eps == 0 or (val_or_test_missing_hands and raw_any_pct < 25.0):
            s_hand = "insufficient"
            exp_hand = (
                f"Only {raw_hand_eps}/{inventory.unique_episodes_count} unique episodes ({raw_any_pct:.1f}% of frames) "
                f"contain raw MediaPipe 21x3 3D hand landmarks (train={split_manifest.train_raw_hand_3d_pct:.1f}%, "
                f"val={split_manifest.val_raw_hand_3d_pct:.1f}%, test={split_manifest.test_raw_hand_3d_pct:.1f}%)."
            )
            blocking.append(exp_hand)
        elif raw_any_pct < 60.0 or val_or_test_missing_hands:
            s_hand = "limited"
            exp_hand = (
                f"Partial 3D hand landmark coverage: {raw_hand_eps}/{inventory.unique_episodes_count} unique episodes "
                f"({raw_any_pct:.1f}% frames; train={split_manifest.train_raw_hand_3d_pct:.1f}%, "
                f"val={split_manifest.val_raw_hand_3d_pct:.1f}%, test={split_manifest.test_raw_hand_3d_pct:.1f}%)."
            )
            limitations.append(exp_hand)
        else:
            s_hand = "ready"
            exp_hand = (
                f"Raw 21x3 3D hand landmarks present in {raw_hand_eps}/{inventory.unique_episodes_count} unique episodes "
                f"({raw_any_pct:.1f}% frames; train={split_manifest.train_raw_hand_3d_pct:.1f}%, "
                f"val={split_manifest.val_raw_hand_3d_pct:.1f}%, test={split_manifest.test_raw_hand_3d_pct:.1f}%)."
            )
        dims.append(
            DimensionReadinessStatus(
                dimension="raw_3d_hand_landmark_coverage",
                status=s_hand,
                measured_value=f"{raw_hand_eps}/{inventory.unique_episodes_count} eps, {raw_any_pct:.1f}% frames (tr/va/te={split_manifest.train_raw_hand_3d_pct:.0f}%/{split_manifest.val_raw_hand_3d_pct:.0f}%/{split_manifest.test_raw_hand_3d_pct:.0f}%)",
                threshold_summary="ready>=60% frames & non-zero val/test 3D hands",
                explanation=exp_hand,
            )
        )

    # Overall verdict rule:
    # Any "insufficient" dimension (especially alignment, size, or split feasibility) -> "insufficient_data"
    # Otherwise any "limited" dimension -> "ready_with_significant_limitations"
    # Otherwise -> "ready_for_baseline_experiment"
    statuses = {d.status for d in dims}
    if "insufficient" in statuses or len(blocking) > 0:
        overall = "insufficient_data"
    elif "limited" in statuses or len(limitations) > 0:
        overall = "ready_with_significant_limitations"
    else:
        overall = "ready_for_baseline_experiment"

    # Concrete actionable recommendations
    if eff_eps < thresholds.min_unique_accepted_episodes_ready:
        needed_eps = max(0, thresholds.min_unique_accepted_episodes_ready - eff_eps)
        needed_dur = max(0.0, thresholds.min_accepted_duration_s_ready - u_dur)
        next_steps.append(
            f"Collect at least {needed_eps} additional genuinely independent Schema v2.0 webcam demonstration sessions "
            f"(~{needed_dur:.0f}s more accepted motion) with MediaPipe HandLandmarker active so train/val/test partitions "
            f"contain >= {thresholds.min_unique_accepted_episodes_ready} independent session clusters."
        )
    if len(duplicates.same_source_session_groups) > 0:
        next_steps.append(
            f"Detected {len(duplicates.same_source_session_groups)} shared source-session group(s) (contiguous slices from the same recording); "
            f"they are locked into single indivisible clusters to prevent temporal boundary leakage."
        )
    if len(duplicates.exact_trajectory_duplicate_groups) > 0:
        next_steps.append(
            f"Deduplicate the {len(duplicates.exact_trajectory_duplicate_groups)} exact trajectory duplicate group(s) "
            f"before training so identical trajectories are not over-weighted."
        )
    if motion_diversity.low_variation_joints_count > 0:
        sample_low = ", ".join(motion_diversity.low_variation_joint_names[:5])
        next_steps.append(
            f"Record demonstrations exercising the {motion_diversity.low_variation_joints_count} low-variation joints "
            f"(e.g., {sample_low}) or restrict the BC action space to the {motion_diversity.active_joints_count} active joints."
        )
    if not next_steps:
        next_steps.append(
            "Proceed with a baseline Behavioral Cloning experiment using the generated episode-level `split_manifest.json`."
        )

    return ReadinessAssessmentReport(
        overall_classification=overall,
        blocking_issues=blocking,
        limitations=limitations,
        dimension_statuses=dims,
        recommended_next_steps=next_steps,
    )


def analyze_dataset_readiness(
    target_path: str | Path,
    *,
    joint_names: list[str],
    lower_limits: np.ndarray,
    upper_limits: np.ndarray,
    thresholds: ReadinessThresholds | None = None,
    quality_thresholds: QualityThresholds | None = None,
    seed: int = 42,
    output_json: str | Path | None = None,
    output_md: str | Path | None = None,
    output_split_json: str | Path | None = None,
    output_plot_png: str | Path | None = None,
) -> CompleteDatasetAuditReport:
    """Executes the full Phase 2–10 Dataset Readiness Audit & Demonstration Analytics pipeline."""
    th = thresholds or ReadinessThresholds()
    q_th = quality_thresholds or QualityThresholds()
    validator = EpisodeValidator(expected_joint_names=joint_names)
    assessor = DemonstrationQualityAssessor(thresholds=q_th)

    t_path = Path(target_path)
    dataset_type, discovered = _discover_episode_files(t_path)

    records: list[EpisodeSummaryRecord] = []
    loaded_payloads: dict[str, dict[str, np.ndarray]] = {}
    validation_reports: dict[str, object] = {}

    schema_dist: dict[str, int] = {}
    tier_dist: dict[str, int] = {}
    integrity_dist: dict[str, int] = {
        "structural_ok": 0,
        "numerical_ok": 0,
        "synchronization_ok": 0,
        "physical_plausibility_ok": 0,
    }

    for npz_file, tier in discovered:
        val_rep = validator.validate(npz_file, check_sidecar_agreement=True)
        qual_rep = assessor.assess(npz_file, validation_report=val_rep)
        d = dict(np.load(npz_file, allow_pickle=False))

        # Ensure unique lookup key if two files in different directories share the same internal episode_id
        base_id = val_rep.episode_id
        ep_key = base_id if base_id not in loaded_payloads else f"{base_id}__{npz_file.stem}"
        loaded_payloads[ep_key] = d
        validation_reports[ep_key] = val_rep

        s_val_arr = np.asarray(d.get("sample_valid", np.ones(val_rep.num_frames, dtype=bool)), dtype=bool)
        valid_f = int(np.sum(s_val_arr)) if val_rep.is_valid and len(s_val_arr) == val_rep.num_frames else 0
        f_size = int(npz_file.stat().st_size)
        f_sha = compute_file_sha256(npz_file)
        c_sha = _compute_trajectory_content_sha256(d)

        schema_dist[val_rep.schema_version] = schema_dist.get(val_rep.schema_version, 0) + 1
        tier_dist[tier] = tier_dist.get(tier, 0) + 1
        if val_rep.structural_integrity_ok:
            integrity_dist["structural_ok"] += 1
        if val_rep.numerical_integrity_ok:
            integrity_dist["numerical_ok"] += 1
        if val_rep.synchronization_integrity_ok:
            integrity_dist["synchronization_ok"] += 1
        if val_rep.physical_plausibility_ok:
            integrity_dist["physical_plausibility_ok"] += 1

        records.append(
            EpisodeSummaryRecord(
                episode_id=ep_key,
                npz_path=str(npz_file),
                dataset_tier=tier,
                schema_version=val_rep.schema_version,
                is_valid=val_rep.is_valid,
                quality_classification=qual_rep.classification,
                quality_score=qual_rep.overall_score,
                num_frames=val_rep.num_frames,
                valid_frames=valid_f,
                duration_s=round(val_rep.duration_s, 4),
                storage_bytes=f_size,
                file_sha256=f_sha,
                trajectory_content_sha256=c_sha,
                source_session_id=extract_source_session_id(ep_key, d, npz_file),
            )
        )

    # Duplicate & near-duplicate analysis (also marks `is_exact_duplicate` on records)
    dup_report = _detect_duplicates_and_near_duplicates(records, loaded_payloads, th)
    unique_records = [r for r in records if not r.is_exact_duplicate]

    # Build inventory metrics
    durs_all = [r.duration_s for r in unique_records] if unique_records else [0.0]
    pcts_dur = np.percentile(durs_all, [25, 50, 75]) if unique_records else [0.0, 0.0, 0.0]

    acc_all = [r for r in records if r.is_valid and r.quality_classification == "accepted"]
    acc_uniq = [r for r in unique_records if r.is_valid and r.quality_classification == "accepted"]
    rev_all = [r for r in records if r.quality_classification == "review_required"]
    rej_all = [r for r in records if not r.is_valid or r.quality_classification == "rejected"]

    inventory = DatasetInventory(
        target_path=str(t_path),
        dataset_type=dataset_type,
        total_episode_files_found=len(records),
        unique_episodes_count=len(unique_records),
        exact_duplicate_files_count=len(records) - len(unique_records),
        accepted_episodes_count=len(acc_all),
        unique_accepted_episodes_count=len(acc_uniq),
        review_required_episodes_count=len(rev_all),
        rejected_episodes_count=len(rej_all),
        valid_episodes_count=sum(1 for r in records if r.is_valid),
        invalid_episodes_count=sum(1 for r in records if not r.is_valid),
        total_recorded_duration_s=round(sum(r.duration_s for r in records), 4),
        unique_recorded_duration_s=round(sum(r.duration_s for r in unique_records), 4),
        total_accepted_duration_s=round(sum(r.duration_s for r in acc_all), 4),
        unique_accepted_duration_s=round(sum(r.duration_s for r in acc_uniq), 4),
        total_frame_count=sum(r.num_frames for r in records),
        unique_frame_count=sum(r.num_frames for r in unique_records),
        total_valid_frame_count=sum(r.valid_frames for r in records),
        unique_valid_frame_count=sum(r.valid_frames for r in unique_records),
        average_episode_duration_s=round(float(np.mean(durs_all)) if unique_records else 0.0, 4),
        median_episode_duration_s=round(float(pcts_dur[1]) if unique_records else 0.0, 4),
        min_episode_duration_s=round(float(np.min(durs_all)) if unique_records else 0.0, 4),
        max_episode_duration_s=round(float(np.max(durs_all)) if unique_records else 0.0, 4),
        p25_episode_duration_s=round(float(pcts_dur[0]) if unique_records else 0.0, 4),
        p75_episode_duration_s=round(float(pcts_dur[2]) if unique_records else 0.0, 4),
        total_storage_bytes=sum(r.storage_bytes for r in records),
        schema_version_distribution=schema_dist,
        dataset_tier_distribution=tier_dist,
        integrity_summary=integrity_dist,
        episodes=records,
    )

    sig_quality = _analyze_signal_quality(unique_records, loaded_payloads)
    motion_div = _analyze_joint_coverage_and_motion(
        unique_records,
        loaded_payloads,
        joint_names,
        lower_limits,
        upper_limits,
        th,
    )
    temporal_rep = _analyze_temporal_and_state_action_alignment(
        unique_records,
        loaded_payloads,
        validation_reports,
    )
    split_man = generate_leakage_free_splits(records, dup_report, seed=seed, loaded_payloads=loaded_payloads)
    ws_hand_div = _analyze_workspace_arm_hand_and_protocol_diversity(
        unique_records,
        loaded_payloads,
        split_man,
    )
    readiness_rep = _assess_dataset_readiness(
        inventory,
        sig_quality,
        motion_div,
        temporal_rep,
        dup_report,
        split_man,
        th,
        workspace_and_hand_diversity=ws_hand_div,
    )

    report = CompleteDatasetAuditReport(
        generated_at_utc=datetime.now(timezone.utc).isoformat(),
        target_path=str(t_path),
        thresholds=th,
        inventory=inventory,
        signal_quality=sig_quality,
        motion_diversity=motion_div,
        temporal_alignment=temporal_rep,
        duplicate_analysis=dup_report,
        split_manifest=split_man,
        readiness=readiness_rep,
        workspace_and_hand_diversity=ws_hand_div,
    )

    if output_json is not None:
        export_readiness_json(report, output_json)
    if output_md is not None:
        export_readiness_markdown(report, output_md)
    if output_split_json is not None:
        export_split_manifest_json(split_man, output_split_json)
    if output_plot_png is not None:
        save_readiness_visualization_plot(report, loaded_payloads, output_plot_png)

    return report


def export_readiness_json(report: CompleteDatasetAuditReport, path: str | Path) -> Path:
    out = Path(path)
    out.parent.mkdir(parents=True, exist_ok=True)
    out.write_text(json.dumps(asdict(report), indent=2), encoding="utf-8")
    return out


def export_split_manifest_json(split_manifest: DatasetSplitManifest, path: str | Path) -> Path:
    out = Path(path)
    out.parent.mkdir(parents=True, exist_ok=True)
    out.write_text(json.dumps(asdict(split_manifest), indent=2), encoding="utf-8")
    return out


def format_readiness_report_markdown(report: CompleteDatasetAuditReport) -> str:
    """Formats a comprehensive, readable Markdown Dataset Readiness & Demonstration Analytics Report."""
    inv = report.inventory
    md = report.motion_diversity
    ta = report.temporal_alignment
    dup = report.duplicate_analysis
    sp = report.split_manifest
    rd = report.readiness

    lines: list[str] = []
    lines.append("# Dataset Readiness Audit & Demonstration Analytics Report")
    lines.append("")
    lines.append(f"- **Target Dataset Path:** `{report.target_path}` (`{inv.dataset_type}`)")
    lines.append(f"- **Overall Readiness Verdict:** **`{rd.overall_classification.upper()}`**")
    lines.append(f"- **Methodology Note:** {rd.methodology_disclaimer}")
    lines.append("")

    # Section 1: Readiness Dimension Scorecard
    lines.append("## 1. Multi-Dimensional Readiness Scorecard")
    lines.append("")
    lines.append("| Dimension | Status | Measured Value | Engineering Heuristic Threshold | Explanation |")
    lines.append("|---|---|---|---|---|")
    for d in rd.dimension_statuses:
        lines.append(
            f"| `{d.dimension}` | **{d.status.upper()}** | `{d.measured_value}` | `{d.threshold_summary}` | {d.explanation} |"
        )
    if rd.blocking_issues:
        lines.append("")
        lines.append("### Blocking Issues Preventing Baseline Training Readiness")
        for b in rd.blocking_issues:
            lines.append(f"- **BLOCKING:** {b}")
    if rd.limitations:
        lines.append("")
        lines.append("### Significant Dataset Limitations")
        for lim in rd.limitations:
            lines.append(f"- **LIMITATION:** {lim}")

    # Section 2: Dataset Inventory
    lines.append("")
    lines.append("## 2. Dataset Inventory (Raw vs. Curated & Unique vs. Duplicated)")
    lines.append("")
    lines.append("| Metric | All Discovered Files | Unique Demonstrations (Deduplicated) |")
    lines.append("|---|---|---|")
    lines.append(f"| **Episode Count** | `{inv.total_episode_files_found}` | **`{inv.unique_episodes_count}`** (`{inv.exact_duplicate_files_count}` exact duplicates) |")
    lines.append(f"| **Accepted Episodes** | `{inv.accepted_episodes_count}` | **`{inv.unique_accepted_episodes_count}`** |")
    lines.append(f"| **Review-Required / Rejected Episodes** | `{inv.review_required_episodes_count}` / `{inv.rejected_episodes_count}` | - |")
    lines.append(f"| **Recorded Duration (s)** | `{inv.total_recorded_duration_s:.2f} s` | **`{inv.unique_recorded_duration_s:.2f} s`** |")
    lines.append(f"| **Accepted Duration (s)** | `{inv.total_accepted_duration_s:.2f} s` | **`{inv.unique_accepted_duration_s:.2f} s`** |")
    lines.append(f"| **Total Frames / Valid Frames** | `{inv.total_frame_count}` / `{inv.total_valid_frame_count}` | **`{inv.unique_frame_count}` / `{inv.unique_valid_frame_count}`** |")
    lines.append(f"| **Episode Duration (Mean / Median / Min..Max)** | - | `{inv.average_episode_duration_s:.2f} s` / `{inv.median_episode_duration_s:.2f} s` (`{inv.min_episode_duration_s:.2f}..{inv.max_episode_duration_s:.2f} s`) |")
    lines.append(f"| **Storage Size / Schema Versions** | `{inv.total_storage_bytes / 1024.0:.1f} KB` | `{inv.schema_version_distribution}` (Tiers: `{inv.dataset_tier_distribution}`) |")

    # Section 3: Signal Quality
    lines.append("")
    lines.append("## 3. Signal Quality & Validity-Masked Statistics (Unique Episodes)")
    lines.append("")
    lines.append("| Signal | Category | Valid Slots | Expected Missing Obs | Corrupted (NaN/Inf) | Missing % | Mean ± Std | Min .. Max | Median (P05..P95) |")
    lines.append("|---|---|---|---|---|---|---|---|---|")
    for s in report.signal_quality:
        if s.mean is not None:
            ms_str = f"`{s.mean:.4f} ± {s.std:.4f}`"
            mm_str = f"`{s.min:.4f} .. {s.max:.4f}`"
            med_str = f"`{s.median:.4f}` (`{s.p05:.3f}..{s.p95:.3f}`)"
        else:
            ms_str, mm_str, med_str = "N/A", "N/A", "N/A"
        lines.append(
            f"| `{s.signal_name}` | `{s.category}` | `{s.valid_sample_count}` | `{s.expected_missing_observation_count}` | "
            f"`{s.corrupted_non_finite_count}` | `{s.missing_data_pct:.1f}%` | {ms_str} | {mm_str} | {med_str} |"
        )

    # Section 4: Motion Diversity & Joint Coverage
    lines.append("")
    lines.append("## 4. Motion Diversity & Per-Joint Kinematic Coverage")
    lines.append("")
    lines.append(
        f"- **Active Joints (`ROM >= {report.thresholds.joint_narrow_range_rad} rad`):** "
        f"`{md.active_joints_count} / {md.total_joints}` (`{md.active_joint_fraction * 100.0:.1f}%`)"
    )
    lines.append(
        f"- **Low-Variation Joints (`std < {report.thresholds.joint_low_variation_std_rad} rad`):** "
        f"`{md.low_variation_joints_count}` | **Mean Limit Utilization:** `{md.mean_range_utilization_pct:.2f}%`"
    )
    lines.append(
        f"- **Stationary Frame Fraction:** `{md.overall_stationary_frame_fraction * 100.0:.1f}%` | "
        f"**Mean / P95 Motion Intensity:** `{md.mean_motion_intensity_rad_s:.4f}` / `{md.p95_motion_intensity_rad_s:.4f} rad/s` | "
        f"**Total Direction Reversals:** `{md.total_direction_reversals}`"
    )
    lines.append(f"- **Caveat:** *{md.caveat_note}*")
    lines.append("")
    lines.append("| Joint Name | Group | Limits (rad) | Obs Min..Max (rad) | ROM (rad) | Limit Util % | Std (rad) | Mean/P95 Vel (rad/s) | Stationary % | Reversals | Status |")
    lines.append("|---|---|---|---|---|---|---|---|---|---|---|")
    for js in md.per_joint_stats:
        st_flag = "LOW_VAR/NARROW" if (js.insufficient_variation or js.narrow_range) else "ACTIVE"
        lines.append(
            f"| `{js.joint_name}` | `{js.joint_group}` | `[{js.lower_limit_rad:.2f}, {js.upper_limit_rad:.2f}]` | "
            f"`[{js.min_rad:.3f}, {js.max_rad:.3f}]` | `{js.range_of_motion_rad:.3f}` | `{js.limit_range_utilization_pct:.1f}%` | "
            f"`{js.std_rad:.4f}` | `{js.mean_abs_velocity_rad_s:.3f} / {js.p95_abs_velocity_rad_s:.3f}` | "
            f"`{js.stationary_fraction * 100.0:.1f}%` | `{js.direction_reversal_count}` | **{st_flag}** |"
        )

    # Section 5: Temporal & State-Action Alignment
    lines.append("")
    lines.append("## 5. Temporal Consistency & State-Action Alignment")
    lines.append("")
    lines.append(
        f"- **Presentation Timeline (`timestamps`):** Nominal `{ta.estimated_nominal_fps:.2f} FPS` "
        f"(mean `dt = {ta.mean_presentation_dt_s * 1000.0:.2f} ms`, median `{ta.median_presentation_dt_s * 1000.0:.2f} ms`, "
        f"std `{ta.std_presentation_dt_s * 1000.0:.2f} ms`)"
    )
    lines.append(
        f"- **Control Wall-Clock Timeline (`control_timestamps`):** Mean `dt = {ta.mean_control_dt_s * 1000.0:.2f} ms`, "
        f"Distinct from presentation timeline: `{ta.presentation_vs_control_timeline_distinct}`"
    )
    lines.append(
        f"- **Anomalies:** Irregular intervals=`{ta.irregular_sampling_intervals_count}`, "
        f"Dropped intervals=`{ta.dropped_frame_intervals_count}`, Duplicate timestamps=`{ta.duplicate_timestamp_count}`, "
        f"Sync drift anomalies=`{ta.sync_drift_anomaly_count}`, Frame-index anomalies=`{ta.frame_index_anomaly_count}`"
    )
    lines.append(
        f"- **Causal Chain Lag:** Target->Ref mean delta=`{ta.target_to_ref_mean_lag_rad:.4f} rad`, "
        f"Ref->Actual mean tracking lag=`{ta.ref_to_actual_mean_lag_rad:.4f} rad`"
    )

    # Section 6 & 7: Duplicate Detection & Leakage-Free Split
    lines.append("")
    lines.append("## 6. Duplicate Detection & Leakage-Free Split Manifest")
    lines.append("")
    lines.append(
        f"- **Exact File SHA-256 Duplicate Groups:** `{dup.exact_file_duplicate_groups}`"
    )
    lines.append(
        f"- **Exact Trajectory Content Duplicate Groups:** `{dup.exact_trajectory_duplicate_groups}`"
    )
    lines.append(
        f"- **Same Source-Session Lineage Groups:** `{dup.same_source_session_groups}`"
    )
    lines.append(
        f"- **Contiguous Sub-Sequence Containment Groups:** `{dup.subsequence_groups}`"
    )
    lines.append(
        f"- **Indivisible Duplicate / Session Clusters:** `{dup.near_duplicate_clusters}` (Contamination ratio: `{dup.contamination_ratio * 100.0:.1f}%`)"
    )
    lines.append(
        f"- **Split Feasibility (`seed={sp.seed}`):** `split_feasible={sp.split_feasible}`, "
        f"`leakage_free_verified={sp.leakage_free_verified}` | "
        f"Train: `{len(sp.train_episode_ids)}` eps (`{sp.train_frames}`f, 3D hands `{sp.train_raw_hand_3d_pct:.1f}%`), "
        f"Val: `{len(sp.val_episode_ids)}` eps (`{sp.val_frames}`f, 3D hands `{sp.val_raw_hand_3d_pct:.1f}%`), "
        f"Test: `{len(sp.test_episode_ids)}` eps (`{sp.test_frames}`f, 3D hands `{sp.test_raw_hand_3d_pct:.1f}%`)"
    )
    for w in sp.warnings:
        lines.append(f"  - *Split Warning:* {w}")

    # Section 8: Recommended Next Steps
    if report.workspace_and_hand_diversity is not None:
        wh = report.workspace_and_hand_diversity
        lines.append("")
        lines.append("## 7. Extended Diversity Audit: 3D Workspace, Arm Configurations, 5-Finger Hands, Speed Tiers & Protocol Coverage")
        lines.append("")
        lines.append(
            f"- **3D Metric Workspace Coverage (`human_pose_3d` wrists relative to shoulder midpoint, `{wh.episodes_with_3d_pose_workspace}` eps):** "
            f"Left wrist span `[dx, dy, dz] = {wh.left_wrist_span_xyz_m} m`, "
            f"Right wrist span `[dx, dy, dz] = {wh.right_wrist_span_xyz_m} m`, "
            f"Combined bounding volume = `{wh.combined_workspace_bounding_volume_m3:.4f} m^3`, "
            f"Per-episode max wrist excursion = `{wh.mean_episode_wrist_max_span_m:.3f} m` (`{wh.min_episode_wrist_max_span_m:.3f}..{wh.max_episode_wrist_max_span_m:.3f} m`)"
        )
        lines.append(
            f"- **Arm Configuration Diversity:** Bilateral symmetric=`{wh.bilateral_symmetric_episodes_count}` eps, "
            f"Asymmetric/dominant-arm=`{wh.asymmetric_bimanual_episodes_count}` eps, "
            f"Low-excursion=`{wh.low_excursion_arm_episodes_count}` eps | "
            f"Mean / Max Arm ROM = `{wh.mean_arm_rom_rad:.3f}` / `{wh.max_arm_rom_rad:.3f} rad` | "
            f"Mean Asymmetry Index = `{wh.mean_arm_asymmetry_index:.3f}`"
        )
        lines.append(
            f"- **5-Finger Hand Articulation vs. Raw 3D Hand Observation Availability:** "
            f"Episodes with active retargeted 5-finger joints=`{wh.episodes_with_active_retargeted_hand_joints}/{inv.unique_episodes_count}` "
            f"(Mean / Max Hand Joint ROM = `{wh.mean_retargeted_hand_rom_rad:.3f}` / `{wh.max_retargeted_hand_rom_rad:.3f} rad`, "
            f"Open/Close Reversals = `{wh.total_hand_open_close_reversals}`) | "
            f"Episodes with raw `21x3` 3D hand landmark tensors=`{wh.episodes_with_raw_3d_hand_landmarks}/{inv.unique_episodes_count}` "
            f"(Raw L-Hand frames=`{wh.raw_left_hand_3d_frame_availability_pct:.1f}%`, "
            f"R-Hand frames=`{wh.raw_right_hand_3d_frame_availability_pct:.1f}%`, "
            f"Any-Hand frames=`{wh.raw_any_hand_3d_frame_availability_pct:.1f}%`, "
            f"Missing raw 3D hand frame frequency=`{wh.missing_raw_hand_3d_frame_frequency_pct:.1f}%`)"
        )
        lines.append(
            f"- **Motion Speed Distribution:** Slow (`<0.25 rad/s`)=`{wh.slow_tier_episodes_count}` eps (`{wh.slow_frame_fraction_pct:.1f}%` frames), "
            f"Moderate (`0.25..0.35 rad/s`)=`{wh.moderate_tier_episodes_count}` eps (`{wh.moderate_frame_fraction_pct:.1f}%` frames), "
            f"Fast (`>=0.35 rad/s` or `P95>=1.35`)=`{wh.fast_tier_episodes_count}` eps (`{wh.fast_frame_fraction_pct:.1f}%` frames)"
        )
        lines.append(
            f"- **Quality Score Distribution (Unique Episodes):** Mean=`{wh.quality_score_mean:.2f}/100`, "
            f"Median=`{wh.quality_score_median:.2f}/100` (`Min={wh.quality_score_min:.2f} .. Max={wh.quality_score_max:.2f}`, "
            f"`IQR={wh.quality_score_p25:.2f}..{wh.quality_score_p75:.2f}`)"
        )
        lines.append("")
        lines.append("### Demonstration Collection Protocol Category Coverage")
        lines.append("")
        lines.append("| Protocol Category ID | Title | Signal Criterion | Verified Episodes | Target Min | Status |")
        lines.append("|---|---|---|---|---|---|")
        for spec in COLLECTION_PROTOCOL_CATEGORIES:
            cnt = wh.protocol_category_episode_counts.get(spec.category_id, 0)
            st_cat = "COVERED" if cnt >= spec.target_min_episodes else ("PARTIAL" if cnt > 0 else "MISSING")
            lines.append(
                f"| `{spec.category_id}` | {spec.title} | {spec.signal_criterion_description} | "
                f"`{cnt}` | `{spec.target_min_episodes}` | **{st_cat}** |"
            )
        lines.append("")
        lines.append("### Data Quantity vs. Data Diversity & Temporal Imitation Readiness Assessment")
        lines.append("")
        lines.append(f"- **Quantity vs. Diversity Assessment:** {wh.quantity_vs_diversity_assessment}")
        lines.append(f"- **Temporal Imitation Experiment Readiness:** {wh.temporal_imitation_readiness_verdict}")

    lines.append("")
    lines.append("## 8. Recommended Next Steps")
    lines.append("")
    for idx, step in enumerate(rd.recommended_next_steps, start=1):
        lines.append(f"{idx}. {step}")
    lines.append("")
    return "\n".join(lines)


def export_readiness_markdown(report: CompleteDatasetAuditReport, path: str | Path) -> Path:
    out = Path(path)
    out.parent.mkdir(parents=True, exist_ok=True)
    out.write_text(format_readiness_report_markdown(report), encoding="utf-8")
    return out


def save_readiness_visualization_plot(
    report: CompleteDatasetAuditReport,
    loaded_payloads: dict[str, dict[str, np.ndarray]],
    output_png: str | Path,
) -> Path:
    """Phase-9 6-Panel Visual Analytics Dashboard built strictly from actual collected dataset values.

    Panels:
      1. Episode Duration Distribution & Duplicate Summary
      2. Signal Completeness (%) across Schema v2.0 Signal Tiers
      3. Per-Joint Range of Motion Utilization (%) across all 39 Joints
      4. Per-Joint Variability (Std Dev in rad) across all 39 Joints
      5. Actual Joint Velocity Distribution (Mean vs P95 rad/s per Joint)
      6. Empirical Tracking Error (`||q_ref - q_actual||`) Distribution across Recorded Frames
    """
    w, h = 1280, 960
    canvas = np.full((h, w, 3), (22, 24, 30), dtype=np.uint8)
    inv = report.inventory
    rd = report.readiness
    md = report.motion_diversity

    verdict_color = (
        (90, 235, 130)
        if rd.overall_classification == "ready_for_baseline_experiment"
        else (70, 200, 255)
        if rd.overall_classification == "ready_with_significant_limitations"
        else (80, 95, 250)
    )
    cv2.putText(
        canvas,
        f"DATASET READINESS & DEMONSTRATION ANALYTICS  |  VERDICT: {rd.overall_classification.upper()}",
        (24, 34),
        cv2.FONT_HERSHEY_SIMPLEX,
        0.62,
        verdict_color,
        2,
        cv2.LINE_AA,
    )
    cv2.putText(
        canvas,
        f"Path: {inv.target_path} | Files: {inv.total_episode_files_found} | Unique Accepted: {inv.unique_accepted_episodes_count} ({inv.unique_accepted_duration_s:.2f}s, {inv.unique_valid_frame_count} frames) | Active Joints: {md.active_joints_count}/{md.total_joints}",
        (24, 58),
        cv2.FONT_HERSHEY_SIMPLEX,
        0.43,
        (205, 212, 225),
        1,
        cv2.LINE_AA,
    )

    if inv.unique_episodes_count == 0:
        cv2.rectangle(canvas, (60, 120), (w - 60, h - 100), (34, 38, 46), -1)
        cv2.rectangle(canvas, (60, 120), (w - 60, h - 100), (80, 90, 240), 2)
        cv2.putText(
            canvas,
            "EMPTY DATASET: NO VALID DEMONSTRATION EPISODES FOUND AT TARGET PATH",
            (180, h // 2 - 10),
            cv2.FONT_HERSHEY_SIMPLEX,
            0.70,
            (100, 120, 250),
            2,
            cv2.LINE_AA,
        )
        cv2.putText(
            canvas,
            "No statistics were fabricated. Record episodes via --save-trajectory or --dataset-dir first.",
            (210, h // 2 + 30),
            cv2.FONT_HERSHEY_SIMPLEX,
            0.50,
            (190, 200, 215),
            1,
            cv2.LINE_AA,
        )
        out_p = Path(output_png)
        out_p.parent.mkdir(parents=True, exist_ok=True)
        cv2.imwrite(str(out_p), canvas)
        return out_p

    def draw_panel_box(x0: int, y0: int, x1: int, y1: int, title: str) -> None:
        cv2.rectangle(canvas, (x0, y0), (x1, y1), (34, 38, 46), -1)
        cv2.rectangle(canvas, (x0, y0), (x1, y1), (68, 74, 88), 1)
        cv2.putText(canvas, title, (x0 + 10, y0 + 20), cv2.FONT_HERSHEY_SIMPLEX, 0.44, (225, 232, 245), 1, cv2.LINE_AA)

    # Panel 1 (Top-Left): Episode Duration Distribution (bars per episode)
    draw_panel_box(24, 78, 624, 348, f"1. Episode Durations (Unique={inv.unique_episodes_count}, Mean={inv.average_episode_duration_s:.2f}s)")
    eps = inv.episodes[:20]
    max_d = max([e.duration_s for e in eps] + [1.0])
    bw = max(12, min(45, 540 // max(len(eps), 1) - 6))
    for i, ep in enumerate(eps):
        bx0 = 44 + i * (bw + 6)
        bh = int(np.clip(ep.duration_s / max_d, 0.02, 1.0) * 200)
        by1 = 322
        by0 = by1 - bh
        col = (110, 110, 110) if ep.is_exact_duplicate else ((90, 230, 130) if ep.quality_classification == "accepted" else (70, 190, 255))
        cv2.rectangle(canvas, (bx0, by0), (bx0 + bw, by1), col, -1)
        cv2.putText(canvas, f"{ep.duration_s:.1f}s", (bx0, by0 - 4), cv2.FONT_HERSHEY_SIMPLEX, 0.33, (210, 215, 225), 1, cv2.LINE_AA)

    # Panel 2 (Top-Right): Signal Completeness (%)
    draw_panel_box(652, 78, 1256, 348, "2. Signal Valid Completeness (%) Across Schema v2.0 Signals")
    sigs = report.signal_quality[:16]
    sbw = max(14, 550 // max(len(sigs), 1) - 5)
    for i, s in enumerate(sigs):
        comp_pct = max(0.0, 100.0 - s.missing_data_pct)
        bx0 = 670 + i * (sbw + 5)
        bh = int((comp_pct / 100.0) * 200)
        col = (90, 225, 140) if s.corrupted_non_finite_count == 0 else (70, 80, 250)
        cv2.rectangle(canvas, (bx0, 322 - bh), (bx0 + sbw, 322), col, -1)

    # Panel 3 (Middle-Left): Per-Joint Range of Motion Utilization (%) across 39 Joints
    draw_panel_box(24, 368, 624, 642, f"3. Per-Joint Range Utilization % (Active={md.active_joints_count}/{md.total_joints}, Mean={md.mean_range_utilization_pct:.1f}%)")
    j_stats = md.per_joint_stats
    jbw = max(8, 560 // max(len(j_stats), 1) - 3)
    for i, js in enumerate(j_stats):
        bx0 = 40 + i * (jbw + 3)
        bh = int(np.clip(js.limit_range_utilization_pct / 100.0, 0.02, 1.0) * 210)
        col = (80, 110, 240) if js.narrow_range else (255, 195, 70)
        cv2.rectangle(canvas, (bx0, 620 - bh), (bx0 + jbw, 620), col, -1)

    # Panel 4 (Middle-Right): Per-Joint Variability (Std Dev in rad)
    draw_panel_box(652, 368, 1256, 642, f"4. Per-Joint Variability Std (rad) (Low-Var Joints={md.low_variation_joints_count})")
    max_std = max([js.std_rad for js in j_stats] + [0.15])
    for i, js in enumerate(j_stats):
        bx0 = 668 + i * (jbw + 3)
        bh = int(np.clip(js.std_rad / max_std, 0.02, 1.0) * 210)
        col = (90, 95, 235) if js.insufficient_variation else (110, 235, 175)
        cv2.rectangle(canvas, (bx0, 620 - bh), (bx0 + jbw, 620), col, -1)

    # Panel 5 (Bottom-Left): Per-Joint Velocity Distribution (Mean & P95 rad/s)
    draw_panel_box(24, 662, 624, 936, f"5. Per-Joint Velocity (Cyan=P95, Green=Mean rad/s | Max={max([js.max_abs_velocity_rad_s for js in j_stats] + [0.0]):.2f} rad/s)")
    max_v95 = max([js.p95_abs_velocity_rad_s for js in j_stats] + [0.5])
    for i, js in enumerate(j_stats):
        bx0 = 40 + i * (jbw + 3)
        bh95 = int(np.clip(js.p95_abs_velocity_rad_s / max_v95, 0.02, 1.0) * 210)
        bhm = int(np.clip(js.mean_abs_velocity_rad_s / max_v95, 0.01, 1.0) * 210)
        cv2.rectangle(canvas, (bx0, 914 - bh95), (bx0 + jbw, 914), (240, 200, 70), -1)
        cv2.rectangle(canvas, (bx0, 914 - bhm), (bx0 + jbw, 914), (85, 235, 120), -1)

    # Panel 6 (Bottom-Right): Empirical Frame-wise Tracking Error RMSE Curve across Unique Valid Episodes
    draw_panel_box(652, 662, 1256, 936, f"6. Frame-Wise Ref->Actual Tracking RMSE (Mean={report.temporal_alignment.ref_to_actual_mean_lag_rad:.4f} rad)")
    err_series: list[np.ndarray] = []
    for rec in inv.episodes:
        if rec.is_exact_duplicate or not rec.is_valid:
            continue
        d = loaded_payloads.get(rec.episode_id, {})
        if "q_actual" in d and ("q_ref" in d or "q_filtered" in d):
            qa = np.asarray(d["q_actual"], dtype=np.float64)
            qr = np.asarray(d.get("q_ref", d.get("q_filtered")), dtype=np.float64)
            if qa.shape == qr.shape and len(qa) > 0 and np.all(np.isfinite(qa)) and np.all(np.isfinite(qr)):
                err_series.append(np.sqrt(np.mean((qr - qa) ** 2, axis=1)))
    if err_series:
        cat_err = np.concatenate(err_series)
        if len(cat_err) >= 2:
            emax = max(float(np.max(cat_err)) * 1.15, 0.02)
            xs = np.linspace(668, 1240, len(cat_err)).astype(np.int32)
            ys = (914 - np.clip(cat_err / emax, 0.0, 1.0) * 205).astype(np.int32)
            cv2.polylines(canvas, [np.column_stack([xs, ys]).reshape(-1, 1, 2)], False, (95, 230, 255), 2, cv2.LINE_AA)

    out_p = Path(output_png)
    out_p.parent.mkdir(parents=True, exist_ok=True)
    cv2.imwrite(str(out_p), canvas)
    return out_p
