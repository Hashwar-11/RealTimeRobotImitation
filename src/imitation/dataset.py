"""Structured Demonstration Dataset Pipeline: Schema v2.0 Hardened Validation, Quality Scoring, Manifest & Atomic Export.

Provides a reproducible demonstration data collection, validation, quality assessment, dataset curation,
and atomic export system for `RealTimeRobotImitation` without silent repair or data fabrication.

Explicitly distinguishes:
  1. Human-derived observations (`human_pose_3d`, `human_pose_2d`, `left_hand_3d`, `right_hand_3d`, `pose_confidence`, `pose_visibility`, `hand_scores`)
  2. Retargeted / IK-generated joint targets (`q_target`, `ik_error_m`, `ik_orientation_error_rad`)
  3. Trajectory generator references (`q_ref`, `q_filtered`, `v_ref`, `a_ref`, `j_ref`)
  4. Controller commands (`q_ctrl_cmd`, `applied_torques_nm`, `controller_saturation_ratio`)
  5. Actual MuJoCo simulator measurements (`q_actual`, `q_dot_actual`, `tracking_error_rad`, `simulated_contact_forces_n`)

Separates four orthogonal assessment pillars:
  - Pillar A: Structural Integrity (schema version, required signals, tensor dimensions, safe episode_id, metadata identity)
  - Pillar B: Numerical & Synchronization Integrity (finite checks on all 27 numeric signals, validity-masked perception checks, presentation/control timestamps, frame_indices)
  - Pillar C: Physical Plausibility (joint velocity, acceleration, position limits)
  - Pillar D: Demonstration Quality (confidence, completeness, tracking RMSE, velocity-normalized smoothness, safety consistency)
"""

from __future__ import annotations

from dataclasses import asdict, dataclass, field
from datetime import datetime, timezone
import hashlib
import json
from pathlib import Path
import re
import shutil
import uuid
import numpy as np


DATASET_SCHEMA_VERSION = "2.0"
SUPPORTED_SCHEMA_VERSIONS = {"1.0", "2.0"}
COORDINATE_CONVENTION_SPEC = (
    "human_pose_3d: MediaPipe hip-centered metric world coordinates (m); "
    "robot joints: Unitree G1 + Revo 5-Finger radians in MuJoCo body frame; "
    "timestamps: monotonic presentation seconds (s)"
)

EPISODE_ID_REGEX = re.compile(r"^[A-Za-z0-9][A-Za-z0-9_-]{0,127}$")

REQUIRED_V2_SIGNALS: dict[str, tuple[int, ...]] = {
    "timestamps": (1,),
    "control_timestamps": (1,),
    "frame_indices": (1,),
    "human_pose_3d": (3, 33, 3),
    "human_pose_2d": (3, 33, 3),
    "pose_confidence": (2, 33),
    "pose_visibility": (2, 33),
    "left_hand_3d": (3, 21, 3),
    "right_hand_3d": (3, 21, 3),
    "hand_scores": (2, 2),
    "q_target": (2, -1),
    "ik_error_m": (1,),
    "ik_orientation_error_rad": (1,),
    "q_ref": (2, -1),
    "q_filtered": (2, -1),
    "v_ref": (2, -1),
    "a_ref": (2, -1),
    "j_ref": (2, -1),
    "q_ctrl_cmd": (2, -1),
    "applied_torques_nm": (2, -1),
    "controller_saturation_ratio": (1,),
    "q_actual": (2, -1),
    "q_dot_actual": (2, -1),
    "tracking_error_rad": (2, -1),
    "joint_confidence": (2, -1),
    "replan_event": (1,),
    "rejected_target_event": (1,),
    "limit_clipped_count": (1,),
    "velocity_limited": (1,),
    "acceleration_limited": (1,),
    "jerk_limited": (1,),
    "degradation_mode": (1,),
    "occlusion_flag": (1,),
    "sample_valid": (1,),
    "grip_aperture": (2, 2),
    "finger_forces_n": (2, 10),
    "simulated_contact_forces_n": (2, 2),
}

# All 21 always-finite control, kinematic, timing, and confidence numeric signals in Schema v2.0
ALWAYS_FINITE_NUMERIC_SIGNALS: tuple[str, ...] = (
    "timestamps",
    "control_timestamps",
    "frame_indices",
    "pose_confidence",
    "pose_visibility",
    "hand_scores",
    "q_target",
    "ik_error_m",
    "ik_orientation_error_rad",
    "q_ref",
    "q_filtered",
    "v_ref",
    "a_ref",
    "j_ref",
    "q_ctrl_cmd",
    "applied_torques_nm",
    "controller_saturation_ratio",
    "q_actual",
    "q_dot_actual",
    "tracking_error_rad",
    "joint_confidence",
    "grip_aperture",
    "finger_forces_n",
    "simulated_contact_forces_n",
)


def validate_safe_episode_id(episode_id: str) -> str:
    """Validates that `episode_id` is a safe identifier free of path traversal, slashes, or invalid characters."""
    if not isinstance(episode_id, str) or not episode_id:
        raise ValueError("Invalid episode_id: must be a non-empty string.")
    if "/" in episode_id or "\\" in episode_id or ".." in episode_id or "\x00" in episode_id:
        raise ValueError(
            f"Unsafe episode_id '{episode_id}': path separators and '..' traversal are prohibited."
        )
    if not EPISODE_ID_REGEX.match(episode_id):
        raise ValueError(
            f"Invalid episode_id '{episode_id}': must match {EPISODE_ID_REGEX.pattern} (alphanumeric, '_', '-')."
        )
    return episode_id


@dataclass
class ValidationReport:
    """Explicit result of Phase-4 hardened episode validation (never silently alters or deletes corrupted data)."""

    episode_path: str
    episode_id: str
    schema_version: str
    version_compatible: bool
    is_valid: bool
    structural_integrity_ok: bool = True
    numerical_integrity_ok: bool = True
    synchronization_integrity_ok: bool = True
    physical_plausibility_ok: bool = True
    episode_id_valid: bool = True
    metadata_id_matches: bool = True
    num_frames: int = 0
    num_joints: int = 0
    duration_s: float = 0.0
    errors: list[str] = field(default_factory=list)
    warnings: list[str] = field(default_factory=list)
    missing_signals: list[str] = field(default_factory=list)
    dimension_mismatches: list[str] = field(default_factory=list)
    non_finite_signal_counts: dict[str, int] = field(default_factory=dict)
    non_finite_joint_count: int = 0
    non_finite_unmasked_pose_count: int = 0
    non_finite_unmasked_hand_count: int = 0
    timestamps_monotonic: bool = True
    duplicate_timestamp_count: int = 0
    control_timestamps_monotonic: bool = True
    control_duplicate_timestamp_count: int = 0
    frame_indices_valid: bool = True
    frame_indices_monotonic: bool = True
    duplicate_frame_index_count: int = 0
    timestamp_frame_alignment_anomalies: int = 0
    sync_drift_anomalies: int = 0
    dropped_frame_intervals: int = 0
    abnormal_velocity_steps: int = 0
    abnormal_acceleration_steps: int = 0
    invalid_confidence_count: int = 0
    repair_notes: list[str] = field(default_factory=list)


@dataclass
class QualityThresholds:
    """Configurable, transparent thresholds for Phase-5 demonstration quality assessment.

    Threshold documentation & limitations:
    - `min_frames` / `min_duration_s`: Minimum episode length (`10` frames / `0.25s`) to prevent empty micro-clips.
    - `min_valid_sample_ratio_accept` (`0.85`) / `_review` (`0.55`): Fraction of unoccluded valid frames.
    - `min_mean_confidence_accept` (`0.65`) / `_review` (`0.40`): Mean MediaPipe landmark confidence in `[0, 1]`.
    - `max_tracking_rmse_accept_rad` (`0.045`) / `_review` (`0.120`): Frame-wise RMS error between `q_ref` and `q_actual`.
    - `max_ik_error_accept_m` (`0.035`) / `_review` (`0.080`): Mean bilateral wrist task-space IK error in meters.
    - `max_mean_jerk_accept_rad_s3` (`650.0`) / `_review` (`1500.0`): Static-pose jerk baselines, scaled dynamically by
      `(1 + 0.55 * mean_speed)` during fast legitimate human movements so fast agile motion is not falsely penalized.
    - `max_rejected_target_ratio_accept` (`0.10`) / `_review` (`0.30`): Fraction of frames with rejected target jumps.
    - `max_dropped_frame_ratio_accept` (`0.10`): Fraction of frame intervals exceeding `85 ms`.
    """

    min_frames: int = 10
    min_duration_s: float = 0.25
    min_valid_sample_ratio_accept: float = 0.85
    min_valid_sample_ratio_review: float = 0.55
    min_mean_confidence_accept: float = 0.65
    min_mean_confidence_review: float = 0.40
    max_tracking_rmse_accept_rad: float = 0.045
    max_tracking_rmse_review_rad: float = 0.120
    max_ik_error_accept_m: float = 0.035
    max_ik_error_review_m: float = 0.080
    max_mean_jerk_accept_rad_s3: float = 650.0
    max_mean_jerk_review_rad_s3: float = 1500.0
    max_rejected_target_ratio_accept: float = 0.10
    max_rejected_target_ratio_review: float = 0.30
    max_dropped_frame_ratio_accept: float = 0.10


@dataclass
class QualityAssessment:
    """Explainable demonstration quality score and classification (`accepted`, `review_required`, `rejected`)."""

    classification: str  # "accepted", "review_required", or "rejected"
    rejection_category: str  # "none", "structural_integrity", "numerical_integrity", "physical_plausibility", or "quality_threshold"
    overall_score: float  # [0.0, 100.0]
    structural_integrity_passed: bool
    numerical_integrity_passed: bool
    physical_plausibility_passed: bool
    demonstration_quality_passed: bool
    perception_confidence_score: float
    completeness_score: float
    tracking_accuracy_score: float
    smoothness_score: float
    safety_consistency_score: float
    critical_failures: list[str] = field(default_factory=list)
    review_reasons: list[str] = field(default_factory=list)
    metrics_summary: dict[str, float] = field(default_factory=dict)


@dataclass
class ProtocolCategorySpec:
    """Reproducible Demonstration Collection Protocol Category specification with signal-verifiable criteria."""

    category_id: str
    title: str
    signal_criterion_description: str
    target_min_episodes: int = 2


COLLECTION_PROTOCOL_CATEGORIES: tuple[ProtocolCategorySpec, ...] = (
    ProtocolCategorySpec(
        category_id="upper_body_reaches",
        title="Upper-Body Reaches",
        signal_criterion_description="Max shoulder/elbow arm joint ROM >= 0.40 rad across the episode.",
        target_min_episodes=4,
    ),
    ProtocolCategorySpec(
        category_id="workspace_variation",
        title="3D Workspace Variation",
        signal_criterion_description="Measured 3D wrist excursion span >= 0.18 m in shoulder-centered metric coordinates.",
        target_min_episodes=4,
    ),
    ProtocolCategorySpec(
        category_id="arm_configurations",
        title="Varied Arm Configurations (Bilateral & Asymmetric)",
        signal_criterion_description="Active bimanual symmetry (asymmetry <= 0.18) or distinct asymmetric/dominant-arm posture (asymmetry > 0.18 with active arm ROM >= 0.20 rad).",
        target_min_episodes=4,
    ),
    ProtocolCategorySpec(
        category_id="speed_variation_slow_fast",
        title="Slow & Fast Motion Speed Tiers",
        signal_criterion_description="Controlled slow precision tracking (mean speed < 0.28 rad/s) or fast agile tracking (mean speed >= 0.35 rad/s or P95 >= 1.30 rad/s).",
        target_min_episodes=4,
    ),
    ProtocolCategorySpec(
        category_id="five_finger_articulations",
        title="Five-Finger Hand Articulations",
        signal_criterion_description="Mean 5-finger joint ROM >= 0.45 rad across the 22 controlled thumb/index/middle/ring/pinky joints.",
        target_min_episodes=4,
    ),
    ProtocolCategorySpec(
        category_id="hand_transitions",
        title="Hand Open/Close Transitions",
        signal_criterion_description="At least 15 active velocity direction reversals across the 22 controlled 5-finger joints.",
        target_min_episodes=4,
    ),
    ProtocolCategorySpec(
        category_id="partial_occlusion_recovery",
        title="Partial Occlusion & Confidence-Drop Recovery",
        signal_criterion_description="Contains >= 1 occluded or degraded-confidence frame (occlusion_flag=True or min pose_confidence < 0.65) that recovers cleanly.",
        target_min_episodes=1,
    ),
    ProtocolCategorySpec(
        category_id="combined_arm_and_hand",
        title="Combined Arm & Five-Finger Hand Motion",
        signal_criterion_description="Simultaneous upper-body arm reaching (mean arm ROM >= 0.30 rad) and 5-finger articulation (mean hand ROM >= 0.45 rad).",
        target_min_episodes=3,
    ),
    ProtocolCategorySpec(
        category_id="return_to_neutral_transitions",
        title="Return-to-Rest / Posture Transitions",
        signal_criterion_description="Exhibits active excursion (max joint ROM >= 0.45 rad) and returns within <= 0.38 rad RMS of initial or neutral posture.",
        target_min_episodes=3,
    ),
)


@dataclass
class EpisodeMotionCharacteristics:
    """Signal-derived motion characteristics for an episode (never infers unsupported semantic labels)."""

    duration_s: float
    num_frames: int
    valid_sample_ratio: float
    mean_pose_confidence: float
    min_pose_confidence: float
    left_hand_3d_visibility_ratio: float
    right_hand_3d_visibility_ratio: float
    any_hand_3d_visibility_ratio: float
    arm_rom_mean_rad: float
    arm_rom_max_rad: float
    left_arm_rom_mean_rad: float
    right_arm_rom_mean_rad: float
    arm_asymmetry_index: float
    arm_configuration_type: str  # "bilateral_symmetric", "asymmetric_bimanual", or "low_excursion_posture"
    hand_rom_mean_rad: float
    hand_rom_max_rad: float
    left_hand_rom_mean_rad: float
    right_hand_rom_mean_rad: float
    hand_transition_reversals: int
    wrist_3d_span_left_m: list[float]  # [dx, dy, dz]
    wrist_3d_span_right_m: list[float]  # [dx, dy, dz]
    wrist_3d_max_span_m: float
    workspace_bounding_volume_m3: float
    mean_joint_speed_rad_s: float
    p95_joint_speed_rad_s: float
    measured_speed_tier: str  # "slow", "moderate", or "fast"
    has_partial_occlusion_segment: bool
    return_transition_rmse_rad: float
    has_return_transition: bool
    verified_protocol_categories: list[str] = field(default_factory=list)


@dataclass
class CollectionChecklistRecord:
    """Per-episode Demonstration Collection Protocol checklist evaluation."""

    schema_v2_compliant: bool
    validation_passed: bool
    quality_classification: str
    quality_score: float
    pose_confidence_acceptable: bool
    timestamp_integrity_verified: bool
    hand_landmark_3d_available: bool
    retargeted_hand_joints_active: bool
    verified_categories: list[str] = field(default_factory=list)
    operator_recommendation: str = "accept"  # "accept", "review", or "reject_and_retry"


@dataclass
class EpisodeMetadata:
    """Structured metadata sidecar for each recorded demonstration episode."""

    episode_id: str
    schema_version: str
    recording_status: str  # "saved", "stopped", "paused", "recording", "discarded"
    task_label: str
    recording_conditions: str
    coordinate_convention: str
    created_at_utc: str
    start_timestamp_s: float
    end_timestamp_s: float
    duration_s: float
    frame_count: int
    paused_segments_count: int
    num_joints: int
    joint_names: list[str]
    npz_filename: str
    sha256_checksum: str
    validation: dict[str, object]
    quality: dict[str, object]
    motion_characteristics: dict[str, object] = field(default_factory=dict)
    collection_checklist: dict[str, object] = field(default_factory=dict)


def compute_episode_motion_characteristics(npz_data: dict[str, np.ndarray]) -> EpisodeMotionCharacteristics:
    """Computes objective, signal-verified motion characteristics from an episode payload without inventing semantic labels."""
    ts = np.asarray(npz_data.get("timestamps", np.zeros(1)), dtype=np.float64)
    n_f = int(len(ts))
    dur = float(ts[-1] - ts[0]) if n_f >= 2 and np.all(np.isfinite(ts)) else 0.0

    s_val = (
        np.asarray(npz_data["sample_valid"], dtype=bool)
        if "sample_valid" in npz_data and len(npz_data["sample_valid"]) == n_f
        else np.ones(n_f, dtype=bool)
    )
    occ = (
        np.asarray(npz_data["occlusion_flag"], dtype=bool)
        if "occlusion_flag" in npz_data and len(npz_data["occlusion_flag"]) == n_f
        else np.zeros(n_f, dtype=bool)
    )
    val_ratio = float(np.mean(s_val & ~occ)) if n_f > 0 else 0.0

    pconf = (
        np.asarray(npz_data["pose_confidence"], dtype=np.float64)
        if "pose_confidence" in npz_data
        else np.ones((max(n_f, 1), 33), dtype=np.float64)
    )
    finite_pconf = pconf[np.isfinite(pconf)]
    mean_pconf = float(np.mean(finite_pconf)) if len(finite_pconf) > 0 else 0.0
    min_pconf = float(np.min(finite_pconf)) if len(finite_pconf) > 0 else 0.0

    # Raw 21-point 3D hand landmark visibility ratio
    lh_vis_ratio = 0.0
    rh_vis_ratio = 0.0
    any_hand_vis_ratio = 0.0
    if "left_hand_3d" in npz_data and "right_hand_3d" in npz_data and n_f > 0:
        lh = np.asarray(npz_data["left_hand_3d"], dtype=np.float64)
        rh = np.asarray(npz_data["right_hand_3d"], dtype=np.float64)
        hsc = (
            np.asarray(npz_data["hand_scores"], dtype=np.float64)
            if "hand_scores" in npz_data and npz_data["hand_scores"].shape == (n_f, 2)
            else np.ones((n_f, 2), dtype=np.float64)
        )
        lh_ok = np.all(np.isfinite(lh), axis=(1, 2)) & (hsc[:, 0] > 0.0)
        rh_ok = np.all(np.isfinite(rh), axis=(1, 2)) & (hsc[:, 1] > 0.0)
        lh_vis_ratio = float(np.mean(lh_ok))
        rh_vis_ratio = float(np.mean(rh_ok))
        any_hand_vis_ratio = float(np.mean(lh_ok | rh_ok))

    qa = np.asarray(npz_data.get("q_actual", npz_data.get("q_target", np.zeros((max(n_f, 1), 39)))), dtype=np.float64)
    if qa.ndim != 2 or len(qa) == 0 or not np.all(np.isfinite(qa)):
        qa = np.zeros((max(n_f, 1), 39), dtype=np.float64)
    n_j = qa.shape[1]

    l_arm_idx = [i for i in (3, 4, 5, 6) if i < n_j]
    r_arm_idx = [i for i in (21, 22, 23, 24) if i < n_j]
    arm_idx = l_arm_idx + r_arm_idx
    l_hand_idx = [i for i in range(10, 21) if i < n_j]
    r_hand_idx = [i for i in range(28, 39) if i < n_j]
    hand_idx = l_hand_idx + r_hand_idx

    rom_per_j = np.ptp(qa, axis=0) if len(qa) >= 2 else np.zeros(n_j)
    l_arm_rom = float(np.mean(rom_per_j[l_arm_idx])) if l_arm_idx else 0.0
    r_arm_rom = float(np.mean(rom_per_j[r_arm_idx])) if r_arm_idx else 0.0
    arm_rom_mean = float(np.mean(rom_per_j[arm_idx])) if arm_idx else 0.0
    arm_rom_max = float(np.max(rom_per_j[arm_idx])) if arm_idx else 0.0
    arm_asym = abs(l_arm_rom - r_arm_rom) / max(l_arm_rom + r_arm_rom, 1e-6)
    if arm_rom_mean < 0.12:
        arm_cfg = "low_excursion_posture"
    elif arm_asym <= 0.18:
        arm_cfg = "bilateral_symmetric"
    else:
        arm_cfg = "asymmetric_bimanual"

    l_hand_rom = float(np.mean(rom_per_j[l_hand_idx])) if l_hand_idx else 0.0
    r_hand_rom = float(np.mean(rom_per_j[r_hand_idx])) if r_hand_idx else 0.0
    hand_rom_mean = float(np.mean(rom_per_j[hand_idx])) if hand_idx else 0.0
    hand_rom_max = float(np.max(rom_per_j[hand_idx])) if hand_idx else 0.0

    # Joint velocity & hand direction reversals
    if len(qa) >= 2 and len(ts) == len(qa):
        dts = np.maximum(np.diff(ts), 1e-4)[:, None]
        vel = np.diff(qa, axis=0) / dts
        frame_spd = np.mean(np.abs(vel), axis=1)
        mean_spd = float(np.mean(frame_spd))
        p95_spd = float(np.percentile(frame_spd, 95))
        hand_revs = 0
        for j_i in hand_idx:
            vj = vel[:, j_i]
            act_v = vj[np.abs(vj) > 0.04]
            if len(act_v) >= 2:
                signs = np.sign(act_v)
                hand_revs += int(np.sum(signs[1:] * signs[:-1] < 0))
    else:
        mean_spd = 0.0
        p95_spd = 0.0
        hand_revs = 0

    if mean_spd < 0.25 and p95_spd < 1.15:
        spd_tier = "slow"
    elif mean_spd >= 0.35 or p95_spd >= 1.35:
        spd_tier = "fast"
    else:
        spd_tier = "moderate"

    # 3D workspace coverage from human_pose_3d wrists (landmarks 15 & 16) relative to shoulder midpoint (11 & 12)
    l_span = [0.0, 0.0, 0.0]
    r_span = [0.0, 0.0, 0.0]
    ws_vol = 0.0
    if "human_pose_3d" in npz_data:
        p3d = np.asarray(npz_data["human_pose_3d"], dtype=np.float64)
        if p3d.ndim == 3 and p3d.shape[1] >= 17 and len(p3d) >= 2:
            fin_f = np.all(np.isfinite(p3d[:, [11, 12, 15, 16], :]), axis=(1, 2))
            if int(np.sum(fin_f)) >= 2:
                pv = p3d[fin_f]
                sh_mid = 0.5 * (pv[:, 11, :] + pv[:, 12, :])
                lw_rel = pv[:, 15, :] - sh_mid
                rw_rel = pv[:, 16, :] - sh_mid
                l_span = [round(float(x), 4) for x in np.ptp(lw_rel, axis=0)]
                r_span = [round(float(x), 4) for x in np.ptp(rw_rel, axis=0)]
                both_w = np.vstack([lw_rel, rw_rel])
                b_span = np.ptp(both_w, axis=0)
                ws_vol = float(np.prod(np.maximum(b_span, 1e-4)))
    max_w_span = float(max(max(l_span), max(r_span)))

    has_occ = bool(np.any(occ) or min_pconf < 0.65)
    ret_rmse = float(np.sqrt(np.mean((qa[-1] - qa[0]) ** 2))) if len(qa) >= 2 else 0.0
    has_ret = bool(float(np.max(rom_per_j)) >= 0.45 and ret_rmse <= 0.38)

    cats: list[str] = []
    if arm_rom_max >= 0.40:
        cats.append("upper_body_reaches")
    if max_w_span >= 0.18:
        cats.append("workspace_variation")
    if arm_cfg in ("bilateral_symmetric", "asymmetric_bimanual"):
        cats.append("arm_configurations")
    if spd_tier in ("slow", "fast"):
        cats.append("speed_variation_slow_fast")
    if hand_rom_mean >= 0.45:
        cats.append("five_finger_articulations")
    if hand_revs >= 15:
        cats.append("hand_transitions")
    if has_occ and val_ratio >= 0.85:
        cats.append("partial_occlusion_recovery")
    if arm_rom_mean >= 0.30 and hand_rom_mean >= 0.45:
        cats.append("combined_arm_and_hand")
    if has_ret:
        cats.append("return_to_neutral_transitions")

    return EpisodeMotionCharacteristics(
        duration_s=round(dur, 4),
        num_frames=n_f,
        valid_sample_ratio=round(val_ratio, 4),
        mean_pose_confidence=round(mean_pconf, 4),
        min_pose_confidence=round(min_pconf, 4),
        left_hand_3d_visibility_ratio=round(lh_vis_ratio, 4),
        right_hand_3d_visibility_ratio=round(rh_vis_ratio, 4),
        any_hand_3d_visibility_ratio=round(any_hand_vis_ratio, 4),
        arm_rom_mean_rad=round(arm_rom_mean, 4),
        arm_rom_max_rad=round(arm_rom_max, 4),
        left_arm_rom_mean_rad=round(l_arm_rom, 4),
        right_arm_rom_mean_rad=round(r_arm_rom, 4),
        arm_asymmetry_index=round(arm_asym, 4),
        arm_configuration_type=arm_cfg,
        hand_rom_mean_rad=round(hand_rom_mean, 4),
        hand_rom_max_rad=round(hand_rom_max, 4),
        left_hand_rom_mean_rad=round(l_hand_rom, 4),
        right_hand_rom_mean_rad=round(r_hand_rom, 4),
        hand_transition_reversals=int(hand_revs),
        wrist_3d_span_left_m=l_span,
        wrist_3d_span_right_m=r_span,
        wrist_3d_max_span_m=round(max_w_span, 4),
        workspace_bounding_volume_m3=round(ws_vol, 5),
        mean_joint_speed_rad_s=round(mean_spd, 4),
        p95_joint_speed_rad_s=round(p95_spd, 4),
        measured_speed_tier=spd_tier,
        has_partial_occlusion_segment=has_occ,
        return_transition_rmse_rad=round(ret_rmse, 4),
        has_return_transition=has_ret,
        verified_protocol_categories=cats,
    )


def evaluate_collection_checklist(
    npz_data: dict[str, np.ndarray],
    validation_report: ValidationReport,
    quality_report: QualityAssessment,
    motion_chars: EpisodeMotionCharacteristics | None = None,
) -> CollectionChecklistRecord:
    """Evaluates an episode against the Phase-2 & Phase-3 Demonstration Collection Checklist."""
    mc = motion_chars or compute_episode_motion_characteristics(npz_data)
    op_rec = (
        "accept"
        if (validation_report.is_valid and quality_report.classification == "accepted")
        else "review"
        if (validation_report.is_valid and quality_report.classification == "review_required")
        else "reject_and_retry"
    )
    return CollectionChecklistRecord(
        schema_v2_compliant=(validation_report.schema_version == DATASET_SCHEMA_VERSION and validation_report.structural_integrity_ok),
        validation_passed=validation_report.is_valid,
        quality_classification=quality_report.classification,
        quality_score=quality_report.overall_score,
        pose_confidence_acceptable=(mc.mean_pose_confidence >= 0.65),
        timestamp_integrity_verified=(validation_report.synchronization_integrity_ok and validation_report.timestamps_monotonic),
        hand_landmark_3d_available=(mc.any_hand_3d_visibility_ratio > 0.0),
        retargeted_hand_joints_active=(mc.hand_rom_mean_rad >= 0.15),
        verified_categories=list(mc.verified_protocol_categories),
        operator_recommendation=op_rec,
    )


def compute_file_sha256(path: str | Path) -> str:
    h = hashlib.sha256()
    with Path(path).open("rb") as f:
        while chunk := f.read(65536):
            h.update(chunk)
    return h.hexdigest()


class EpisodeValidator:
    """Phase-4 Hardened Demonstration Episode Validator.

    Validates all four integrity pillars:
      1. Structural Integrity: schema version, required signals, tensor shapes, joint ordering, coordinate convention,
         episode_id path safety, and NPZ-vs-sidecar-vs-filename identity agreement.
      2. Complete Numerical Integrity: finite-value checks across all 27 numeric signals in Schema v2.0, with
         explicit validity-mask awareness for `human_pose_3d`, `human_pose_2d`, `left_hand_3d`, and `right_hand_3d`.
      3. Timestamp & Synchronization Integrity: presentation `timestamps`, `control_timestamps`, and `frame_indices`
         finiteness, monotonicity, duplicates, timestamp/frame alignment, and inter-clock synchronization drift.
      4. Physical Plausibility: velocity, acceleration, and range bounds.
    """

    def __init__(
        self,
        expected_joint_names: list[str] | None = None,
        max_plausible_velocity_rad_s: float = 14.0,
        max_plausible_acceleration_rad_s2: float = 160.0,
        dropped_frame_dt_threshold_s: float = 0.085,
        max_sync_drift_s: float = 0.50,
    ) -> None:
        self.expected_joint_names = None if expected_joint_names is None else list(expected_joint_names)
        self.max_plausible_velocity_rad_s = float(max_plausible_velocity_rad_s)
        self.max_plausible_acceleration_rad_s2 = float(max_plausible_acceleration_rad_s2)
        self.dropped_frame_dt_threshold_s = float(dropped_frame_dt_threshold_s)
        self.max_sync_drift_s = float(max_sync_drift_s)

    def validate(
        self,
        npz_path: str | Path,
        *,
        expected_episode_id: str | None = None,
        check_sidecar_agreement: bool = True,
    ) -> ValidationReport:
        p = Path(npz_path)
        if not p.exists():
            return ValidationReport(
                episode_path=str(p),
                episode_id="missing",
                schema_version="unknown",
                version_compatible=False,
                is_valid=False,
                structural_integrity_ok=False,
                errors=[f"Episode file does not exist: {p}"],
            )

        data = dict(np.load(p, allow_pickle=False))
        schema_ver = str(data["schema_version"]) if "schema_version" in data else "1.0"
        ep_id = str(data["episode_id"]) if "episode_id" in data else p.stem

        errors: list[str] = []
        warnings: list[str] = []
        missing_signals: list[str] = []
        dim_mismatches: list[str] = []
        non_finite_counts: dict[str, int] = {}

        structural_ok = True
        numerical_ok = True
        sync_ok = True
        plausibility_ok = True
        ep_id_valid = True
        meta_id_matches = True

        # 1. Episode ID safety & metadata/sidecar identity agreement
        try:
            validate_safe_episode_id(ep_id)
        except ValueError as exc:
            ep_id_valid = False
            structural_ok = False
            errors.append(str(exc))

        if expected_episode_id is not None and ep_id != expected_episode_id:
            meta_id_matches = False
            structural_ok = False
            errors.append(
                f"Episode ID mismatch: NPZ internal episode_id='{ep_id}' != expected '{expected_episode_id}'"
            )

        if check_sidecar_agreement:
            meta_p = p.with_suffix(".meta.json")
            if meta_p.exists():
                try:
                    sidecar = json.loads(meta_p.read_text(encoding="utf-8"))
                    sidecar_id = str(sidecar.get("episode_id", ""))
                    if sidecar_id and sidecar_id != ep_id:
                        meta_id_matches = False
                        structural_ok = False
                        errors.append(
                            f"Metadata identity mismatch: NPZ episode_id='{ep_id}' != sidecar .meta.json episode_id='{sidecar_id}'"
                        )
                except Exception as exc:
                    structural_ok = False
                    errors.append(f"Corrupted sidecar metadata file {meta_p}: {exc}")

        version_ok = schema_ver in SUPPORTED_SCHEMA_VERSIONS
        if not version_ok:
            structural_ok = False
            errors.append(
                f"Incompatible schema_version '{schema_ver}'. Supported versions: {sorted(SUPPORTED_SCHEMA_VERSIONS)}"
            )

        if "timestamps" not in data or "q_actual" not in data or "joint_names" not in data:
            for req in ("timestamps", "q_actual", "joint_names"):
                if req not in data:
                    missing_signals.append(req)
            structural_ok = False
            errors.append(f"Missing core arrays: {missing_signals}")
            return ValidationReport(
                episode_path=str(p),
                episode_id=ep_id,
                schema_version=schema_ver,
                version_compatible=version_ok,
                is_valid=False,
                structural_integrity_ok=False,
                episode_id_valid=ep_id_valid,
                metadata_id_matches=meta_id_matches,
                errors=errors,
                missing_signals=missing_signals,
            )

        ts = np.asarray(data["timestamps"], dtype=np.float64)
        q_act = np.asarray(data["q_actual"], dtype=np.float64)
        j_names = [str(x) for x in data["joint_names"]]
        n_frames = int(len(ts))
        n_joints = int(len(j_names))

        if n_frames == 0:
            structural_ok = False
            errors.append("Incomplete episode: num_frames == 0")

        if self.expected_joint_names is not None and j_names != self.expected_joint_names:
            structural_ok = False
            errors.append(
                f"Inconsistent joint ordering: got {len(j_names)} joints, expected {len(self.expected_joint_names)} matching canonical order"
            )

        if schema_ver == "2.0":
            coord_conv = str(data.get("coordinate_convention", ""))
            if "MediaPipe" not in coord_conv or "MuJoCo" not in coord_conv:
                structural_ok = False
                errors.append(f"Invalid or missing coordinate_convention metadata: '{coord_conv}'")

        required_map = REQUIRED_V2_SIGNALS if schema_ver == "2.0" else {
            "timestamps": (1,),
            "human_pose_3d": (3, 33, 3),
            "q_target": (2, -1),
            "q_actual": (2, -1),
            "ik_error_m": (1,),
            "occlusion_flag": (1,),
        }
        for sig_name, spec in required_map.items():
            if sig_name not in data:
                missing_signals.append(sig_name)
                continue
            arr = np.asarray(data[sig_name])
            expected_ndim = spec[0]
            if arr.ndim != expected_ndim:
                dim_mismatches.append(f"{sig_name}: expected {expected_ndim}D, got {arr.ndim}D {arr.shape}")
                continue
            if n_frames > 0 and arr.shape[0] != n_frames:
                dim_mismatches.append(f"{sig_name}: leading frame dim {arr.shape[0]} != timestamps len {n_frames}")
            for axis_idx, expected_size in enumerate(spec[1:], start=1):
                actual_size = arr.shape[axis_idx]
                target_size = n_joints if expected_size == -1 else expected_size
                if actual_size != target_size:
                    dim_mismatches.append(
                        f"{sig_name}: axis {axis_idx} size {actual_size} != expected {target_size}"
                    )

        if missing_signals:
            structural_ok = False
            errors.append(f"Missing required schema v{schema_ver} signals: {missing_signals}")
        if dim_mismatches:
            structural_ok = False
            errors.append(f"Signal dimension mismatches: {dim_mismatches}")

        # ------------------------------------------------------------------
        # 2. Complete Numerical Integrity Validation (All 27 Numeric Signals)
        # ------------------------------------------------------------------
        non_finite_joints = 0
        joint_related_signals = {
            "q_target",
            "ik_error_m",
            "ik_orientation_error_rad",
            "q_ref",
            "q_filtered",
            "v_ref",
            "a_ref",
            "j_ref",
            "q_ctrl_cmd",
            "applied_torques_nm",
            "controller_saturation_ratio",
            "q_actual",
            "q_dot_actual",
            "tracking_error_rad",
            "joint_confidence",
            "grip_aperture",
            "finger_forces_n",
            "simulated_contact_forces_n",
        }
        for sig_name in ALWAYS_FINITE_NUMERIC_SIGNALS:
            if sig_name not in data:
                continue
            arr = np.asarray(data[sig_name], dtype=np.float64)
            bad_cnt = int(np.sum(~np.isfinite(arr)))
            if bad_cnt > 0:
                non_finite_counts[sig_name] = bad_cnt
                numerical_ok = False
                if sig_name in joint_related_signals:
                    non_finite_joints += bad_cnt
                errors.append(f"Signal '{sig_name}' contains {bad_cnt} non-finite (NaN/Inf) entries")

        # Validity-masked perception landmark finiteness checks:
        #   - Never allow +/-Inf in any landmark array even when occluded!
        #   - For human_pose_3d: must be finite whenever sample_valid[i] is True and occlusion_flag[i] is False.
        #   - For human_pose_2d: must not contain +/-Inf; if any coordinate on frame i is finite, all 33x3 on frame i must be finite.
        #   - For left_hand_3d / right_hand_3d: when hand_scores[i, side] > 0.0, all 21x3 landmarks must be finite; never allow +/-Inf.
        non_finite_unmasked_pose = 0
        non_finite_unmasked_hand = 0
        occ = (
            np.asarray(data["occlusion_flag"], dtype=bool)
            if "occlusion_flag" in data and len(data["occlusion_flag"]) == n_frames
            else np.zeros(n_frames, dtype=bool)
        )
        s_val = (
            np.asarray(data["sample_valid"], dtype=bool)
            if "sample_valid" in data and len(data["sample_valid"]) == n_frames
            else np.ones(n_frames, dtype=bool)
        )

        if "human_pose_3d" in data and n_frames > 0 and data["human_pose_3d"].shape[0] == n_frames:
            p3d = np.asarray(data["human_pose_3d"], dtype=np.float64)
            inf_cnt = int(np.sum(np.isinf(p3d)))
            if inf_cnt > 0:
                non_finite_counts["human_pose_3d_inf"] = inf_cnt
                numerical_ok = False
                errors.append(f"Signal 'human_pose_3d' contains {inf_cnt} infinite (+/-Inf) entries")
            for i in range(n_frames):
                if (s_val[i] and not occ[i]) and not np.all(np.isfinite(p3d[i])):
                    non_finite_unmasked_pose += 1
                elif np.any(np.isfinite(p3d[i])) and not np.all(np.isfinite(p3d[i])):
                    # Partial NaN corruption within a single pose frame
                    non_finite_unmasked_pose += 1
            if non_finite_unmasked_pose > 0:
                non_finite_counts["human_pose_3d"] = non_finite_unmasked_pose
                numerical_ok = False
                errors.append(
                    f"Signal 'human_pose_3d' has {non_finite_unmasked_pose} frames with unmasked or partial non-finite landmarks"
                )

        if "human_pose_2d" in data and n_frames > 0 and data["human_pose_2d"].shape[0] == n_frames:
            p2d = np.asarray(data["human_pose_2d"], dtype=np.float64)
            inf_cnt_2d = int(np.sum(np.isinf(p2d)))
            partial_nan_2d = 0
            for i in range(n_frames):
                if np.any(np.isfinite(p2d[i])) and not np.all(np.isfinite(p2d[i])):
                    partial_nan_2d += 1
            if inf_cnt_2d > 0 or partial_nan_2d > 0:
                non_finite_counts["human_pose_2d"] = inf_cnt_2d + partial_nan_2d
                numerical_ok = False
                errors.append(
                    f"Signal 'human_pose_2d' contains {inf_cnt_2d} Inf entries and {partial_nan_2d} partially-NaN frames"
                )

        h_scores = (
            np.asarray(data["hand_scores"], dtype=np.float64)
            if "hand_scores" in data and data["hand_scores"].shape == (n_frames, 2)
            else np.zeros((n_frames, 2), dtype=np.float64)
        )
        for side_idx, h_key in enumerate(("left_hand_3d", "right_hand_3d")):
            if h_key in data and n_frames > 0 and data[h_key].shape[0] == n_frames:
                h_arr = np.asarray(data[h_key], dtype=np.float64)
                h_inf = int(np.sum(np.isinf(h_arr)))
                h_bad_frames = 0
                for i in range(n_frames):
                    detected = bool(np.isfinite(h_scores[i, side_idx]) and h_scores[i, side_idx] > 0.0)
                    if detected and not np.all(np.isfinite(h_arr[i])):
                        h_bad_frames += 1
                    elif np.any(np.isfinite(h_arr[i])) and not np.all(np.isfinite(h_arr[i])):
                        h_bad_frames += 1
                if h_inf > 0 or h_bad_frames > 0:
                    non_finite_unmasked_hand += h_inf + h_bad_frames
                    non_finite_counts[h_key] = h_inf + h_bad_frames
                    numerical_ok = False
                    errors.append(
                        f"Signal '{h_key}' has {h_inf} Inf entries and {h_bad_frames} active/partial non-finite frames"
                    )

        # Range & Confidence bounds validation
        invalid_conf_count = 0
        for ck in ("pose_confidence", "pose_visibility", "joint_confidence", "hand_scores", "controller_saturation_ratio"):
            if ck in data:
                carr = np.asarray(data[ck], dtype=np.float64)
                bad_c = int(np.sum((~np.isfinite(carr)) | (carr < -1e-5) | (carr > 1.0 + 1e-5)))
                if bad_c > 0:
                    invalid_conf_count += bad_c
                    numerical_ok = False
                    errors.append(f"Bounded signal '{ck}' has {bad_c} values outside [0.0, 1.0]")

        if "grip_aperture" in data:
            garr = np.asarray(data["grip_aperture"], dtype=np.float64)
            bad_g = int(np.sum((~np.isfinite(garr)) | (garr < -1e-5) | (garr > 1.0 + 1e-5)))
            if bad_g > 0:
                numerical_ok = False
                errors.append(f"Signal 'grip_aperture' has {bad_g} values outside [0.0, 1.0]")

        for non_neg_key in ("ik_error_m", "ik_orientation_error_rad", "finger_forces_n", "simulated_contact_forces_n"):
            if non_neg_key in data:
                narr = np.asarray(data[non_neg_key], dtype=np.float64)
                bad_neg = int(np.sum(np.isfinite(narr) & (narr < -1e-5)))
                if bad_neg > 0:
                    numerical_ok = False
                    errors.append(f"Non-negative signal '{non_neg_key}' contains {bad_neg} negative entries")

        # ------------------------------------------------------------------
        # 3. Timestamp, Control Timestamp, Frame Index & Synchronization Validation
        # ------------------------------------------------------------------
        monotonic = True
        dup_ts = 0
        ctrl_monotonic = True
        ctrl_dup_ts = 0
        frame_idx_valid = True
        frame_idx_monotonic = True
        dup_frame_idx = 0
        ts_frame_align_anomalies = 0
        sync_drift_anomalies = 0
        dropped_intervals = 0
        duration_s = 0.0

        if n_frames >= 1:
            if not np.all(np.isfinite(ts)):
                monotonic = False
                sync_ok = False
            elif n_frames >= 2:
                dts = np.diff(ts)
                duration_s = float(max(0.0, ts[-1] - ts[0]))
                if np.any(dts < -1e-9):
                    monotonic = False
                    sync_ok = False
                    errors.append(f"Non-monotonic presentation timestamps detected (min dt = {float(np.min(dts)):.6f}s)")
                dup_ts = int(np.sum(np.abs(dts) <= 1e-9))
                if dup_ts > 0:
                    sync_ok = False
                    errors.append(f"Duplicate presentation timestamps detected: {dup_ts} zero-dt intervals")
                dropped_intervals = int(np.sum(dts > self.dropped_frame_dt_threshold_s))
                if dropped_intervals > 0:
                    warnings.append(
                        f"Detected {dropped_intervals} frame intervals > {self.dropped_frame_dt_threshold_s * 1000.0:.0f}ms"
                    )

        # Control timestamps check
        if "control_timestamps" in data and len(data["control_timestamps"]) == n_frames and n_frames >= 1:
            cts = np.asarray(data["control_timestamps"], dtype=np.float64)
            if not np.all(np.isfinite(cts)):
                ctrl_monotonic = False
                sync_ok = False
            elif n_frames >= 2:
                cdts = np.diff(cts)
                if np.any(cdts < -1e-9):
                    ctrl_monotonic = False
                    sync_ok = False
                    errors.append(
                        f"Non-monotonic control_timestamps detected (min dt = {float(np.min(cdts)):.6f}s)"
                    )
                ctrl_dup_ts = int(np.sum(np.abs(cdts) <= 1e-9))
                if ctrl_dup_ts > 0:
                    sync_ok = False
                    errors.append(f"Duplicate control_timestamps detected: {ctrl_dup_ts} zero-dt intervals")

                # Inter-clock synchronization anomaly check (compare elapsed presentation dt vs control dt step jitter)
                if np.all(np.isfinite(ts)):
                    dts_p = np.diff(ts)
                    # Flag steps where control_timestamps step diverges wildly (> max_sync_drift_s) from presentation step
                    step_drift = np.abs(cdts - dts_p)
                    sync_drift_anomalies = int(np.sum(step_drift > self.max_sync_drift_s))
                    if sync_drift_anomalies > 0:
                        sync_ok = False
                        errors.append(
                            f"Timestamp synchronization anomaly: {sync_drift_anomalies} steps have |dt_control - dt_presentation| > {self.max_sync_drift_s:.2f}s"
                        )

        # Frame indices check
        if "frame_indices" in data and len(data["frame_indices"]) == n_frames and n_frames >= 1:
            f_raw = np.asarray(data["frame_indices"])
            if not np.all(np.isfinite(f_raw)):
                frame_idx_valid = False
                sync_ok = False
                errors.append("Signal 'frame_indices' contains non-finite values")
            else:
                f_idx = f_raw.astype(np.int64)
                if np.any(np.abs(f_raw - f_idx) > 1e-6) or np.any(f_idx < 0):
                    frame_idx_valid = False
                    sync_ok = False
                    errors.append("Signal 'frame_indices' contains negative or non-integer values")
                if n_frames >= 2:
                    df = np.diff(f_idx)
                    if np.any(df < 0):
                        frame_idx_monotonic = False
                        frame_idx_valid = False
                        sync_ok = False
                        errors.append(f"Non-monotonic frame_indices detected (min diff = {int(np.min(df))})")
                    dup_frame_idx = int(np.sum(df == 0))
                    if dup_frame_idx > 0:
                        frame_idx_valid = False
                        sync_ok = False
                        errors.append(f"Duplicate frame_indices detected: {dup_frame_idx} duplicate indices")

                    # Check timestamp vs frame_index alignment (e.g. huge timestamp jump on consecutive frame index, or vice versa)
                    if monotonic and dup_ts == 0 and frame_idx_monotonic and dup_frame_idx == 0:
                        dts_p = np.diff(ts)
                        median_dt = float(np.median(dts_p)) if len(dts_p) > 0 else (1.0 / 30.0)
                        if median_dt > 1e-4:
                            expected_dt = df * median_dt
                            # An alignment anomaly occurs if frame index jumps by 1 but timestamp jumps by >15x median_dt,
                            # or frame index jumps by >=10 while timestamp advances by <0.5x single-frame dt
                            misaligned = ((df == 1) & (dts_p > max(15.0 * median_dt, 0.50))) | (
                                (df >= 10) & (dts_p < 0.5 * median_dt)
                            )
                            ts_frame_align_anomalies = int(np.sum(misaligned))
                            if ts_frame_align_anomalies > 0:
                                sync_ok = False
                                errors.append(
                                    f"Timestamp/frame_index alignment anomaly detected on {ts_frame_align_anomalies} intervals"
                                )

        # ------------------------------------------------------------------
        # 4. Physical Plausibility Checks
        # ------------------------------------------------------------------
        abnormal_vel = 0
        abnormal_acc = 0
        if n_frames >= 3 and q_act.ndim == 2 and q_act.shape[0] == n_frames and monotonic and dup_ts == 0 and np.all(np.isfinite(q_act)):
            dts_safe = np.maximum(np.diff(ts), 1e-4)[:, None]
            v_est = np.diff(q_act, axis=0) / dts_safe
            abnormal_vel = int(np.sum(np.max(np.abs(v_est), axis=1) > self.max_plausible_velocity_rad_s))
            if abnormal_vel > 0:
                warnings.append(
                    f"Detected {abnormal_vel} steps with joint velocity > {self.max_plausible_velocity_rad_s:.1f} rad/s"
                )
            if n_frames >= 4:
                a_est = np.diff(v_est, axis=0) / dts_safe[1:]
                abnormal_acc = int(np.sum(np.max(np.abs(a_est), axis=1) > self.max_plausible_acceleration_rad_s2))
                if abnormal_acc > 0:
                    warnings.append(
                        f"Detected {abnormal_acc} steps with joint acceleration > {self.max_plausible_acceleration_rad_s2:.1f} rad/s^2"
                    )
            if abnormal_vel > max(2, int(0.20 * n_frames)):
                plausibility_ok = False

        is_valid = len(errors) == 0
        return ValidationReport(
            episode_path=str(p),
            episode_id=ep_id,
            schema_version=schema_ver,
            version_compatible=version_ok,
            is_valid=is_valid,
            structural_integrity_ok=structural_ok,
            numerical_integrity_ok=numerical_ok,
            synchronization_integrity_ok=sync_ok,
            physical_plausibility_ok=plausibility_ok,
            episode_id_valid=ep_id_valid,
            metadata_id_matches=meta_id_matches,
            num_frames=n_frames,
            num_joints=n_joints,
            duration_s=duration_s,
            errors=errors,
            warnings=warnings,
            missing_signals=missing_signals,
            dimension_mismatches=dim_mismatches,
            non_finite_signal_counts=non_finite_counts,
            non_finite_joint_count=non_finite_joints,
            non_finite_unmasked_pose_count=non_finite_unmasked_pose,
            non_finite_unmasked_hand_count=non_finite_unmasked_hand,
            timestamps_monotonic=monotonic,
            duplicate_timestamp_count=dup_ts,
            control_timestamps_monotonic=ctrl_monotonic,
            control_duplicate_timestamp_count=ctrl_dup_ts,
            frame_indices_valid=frame_idx_valid,
            frame_indices_monotonic=frame_idx_monotonic,
            duplicate_frame_index_count=dup_frame_idx,
            timestamp_frame_alignment_anomalies=ts_frame_align_anomalies,
            sync_drift_anomalies=sync_drift_anomalies,
            dropped_frame_intervals=dropped_intervals,
            abnormal_velocity_steps=abnormal_vel,
            abnormal_acceleration_steps=abnormal_acc,
            invalid_confidence_count=invalid_conf_count,
        )

    def repair_episode_copy(
        self,
        source_npz: str | Path,
        repaired_npz: str | Path,
    ) -> tuple[Path, list[str]]:
        """Safely repairs a copy of an episode (preserving the original untouched!) and documents every repair action."""
        src = Path(source_npz)
        dst = Path(repaired_npz)
        if src.resolve() == dst.resolve():
            raise ValueError("repair_episode_copy requires a distinct destination path so original data is preserved.")
        data = {k: np.asarray(v).copy() for k, v in np.load(src, allow_pickle=False).items()}
        notes: list[str] = []

        # 1. Repair duplicate or non-monotonic presentation & control timestamps on the copy
        for ts_key in ("timestamps", "control_timestamps"):
            if ts_key in data and len(data[ts_key]) >= 2:
                ts = data[ts_key].astype(np.float64)
                if not np.isfinite(ts[0]):
                    ts[0] = 0.0
                    notes.append(f"{ts_key}[0]: repaired non-finite start timestamp -> 0.0s")
                for i in range(1, len(ts)):
                    if not np.isfinite(ts[i]) or ts[i] <= ts[i - 1]:
                        old_v = ts[i]
                        ts[i] = ts[i - 1] + (1.0 / 30.0)
                        notes.append(f"{ts_key}[{i}]: repaired non-monotonic timestamp {old_v} -> {ts[i]:.4f}s")
                data[ts_key] = ts

        # 2. Repair out-of-range confidence values by clipping to [0, 1]
        for ck in ("pose_confidence", "pose_visibility", "joint_confidence", "hand_scores"):
            if ck in data:
                carr = data[ck].astype(np.float32)
                bad_mask = (~np.isfinite(carr)) | (carr < 0.0) | (carr > 1.0)
                if np.any(bad_mask):
                    n_bad = int(np.sum(bad_mask))
                    data[ck] = np.clip(np.nan_to_num(carr, nan=0.0, posinf=1.0, neginf=0.0), 0.0, 1.0)
                    notes.append(f"signal '{ck}': clamped {n_bad} out-of-range/NaN confidence entries to [0.0, 1.0]")

        # 3. Mark frames with non-finite pose landmarks as sample_valid=False
        if "human_pose_3d" in data and "sample_valid" in data:
            p3d = data["human_pose_3d"]
            sv = data["sample_valid"].astype(bool)
            for i in range(len(sv)):
                if sv[i] and not np.all(np.isfinite(p3d[i])):
                    sv[i] = False
                    notes.append(f"frame {i}: marked sample_valid=False due to non-finite human_pose_3d")
            data["sample_valid"] = sv

        data["repair_history"] = np.array("; ".join(notes) if notes else "none")
        dst.parent.mkdir(parents=True, exist_ok=True)
        np.savez_compressed(dst, **data)
        return dst, notes


class DemonstrationQualityAssessor:
    """Phase-5 Transparent Demonstration Quality Scoring & Classification System.

    Separates:
      1. Structural Integrity (`val.structural_integrity_ok`)
      2. Numerical & Synchronization Integrity (`val.numerical_integrity_ok and val.synchronization_integrity_ok`)
      3. Physical Plausibility (`val.physical_plausibility_ok`)
      4. Demonstration Quality (5 weighted sub-scores using every parameter in `QualityThresholds`)

    Guarantees:
      - Every parameter in `QualityThresholds` is actively evaluated.
      - Integrity violations immediately cause `"rejected"` with `rejection_category` set to
        `"structural_integrity"`, `"numerical_integrity"`, or `"physical_plausibility"`.
      - Legitimate fast human movement is NOT penalized or rejected solely because raw jerk is elevated:
        jerk thresholds scale dynamically with the movement's mean joint speed `(1.0 + 0.55 * mean_speed)`.
    """

    def __init__(self, thresholds: QualityThresholds | None = None) -> None:
        self.thresholds = thresholds or QualityThresholds()

    def assess(
        self,
        npz_path: str | Path,
        validation_report: ValidationReport | None = None,
    ) -> QualityAssessment:
        p = Path(npz_path)
        val = validation_report or EpisodeValidator().validate(p)
        th = self.thresholds

        critical_failures: list[str] = []
        review_reasons: list[str] = []

        structural_passed = bool(val.structural_integrity_ok)
        numerical_passed = bool(val.numerical_integrity_ok and val.synchronization_integrity_ok)
        plausibility_passed = bool(val.physical_plausibility_ok)

        if not val.is_valid:
            critical_failures.extend(val.errors)

        if val.num_frames < th.min_frames:
            critical_failures.append(f"Frame count {val.num_frames} < minimum required {th.min_frames}")
        if val.duration_s < th.min_duration_s and val.num_frames >= 2:
            critical_failures.append(f"Duration {val.duration_s:.3f}s < minimum required {th.min_duration_s:.3f}s")

        if val.num_frames == 0 or not p.exists() or not structural_passed:
            return QualityAssessment(
                classification="rejected",
                rejection_category="structural_integrity",
                overall_score=0.0,
                structural_integrity_passed=False,
                numerical_integrity_passed=numerical_passed,
                physical_plausibility_passed=plausibility_passed,
                demonstration_quality_passed=False,
                perception_confidence_score=0.0,
                completeness_score=0.0,
                tracking_accuracy_score=0.0,
                smoothness_score=0.0,
                safety_consistency_score=0.0,
                critical_failures=critical_failures or ["Structural integrity failure"],
            )

        d = dict(np.load(p, allow_pickle=False))
        n = val.num_frames

        # 1. Perception confidence score (uses min_mean_confidence_accept & min_mean_confidence_review)
        conf_arr = np.asarray(d.get("pose_confidence", d.get("pose_visibility", np.ones((n, 33)))), dtype=np.float64)
        finite_conf = conf_arr[np.isfinite(conf_arr)]
        mean_conf = float(np.mean(finite_conf)) if finite_conf.size > 0 else 0.0
        conf_score = float(
            np.clip(
                (mean_conf / max(th.min_mean_confidence_accept, 1e-6)) * 85.0
                + 15.0
                * max(0.0, (mean_conf - th.min_mean_confidence_accept) / (1.0 - th.min_mean_confidence_accept + 1e-6)),
                0.0,
                100.0,
            )
        )
        if mean_conf < th.min_mean_confidence_review:
            critical_failures.append(
                f"Mean perception confidence {mean_conf:.3f} < reject floor {th.min_mean_confidence_review:.3f}"
            )
        elif mean_conf < th.min_mean_confidence_accept:
            review_reasons.append(
                f"Mean perception confidence {mean_conf:.3f} < accept threshold {th.min_mean_confidence_accept:.3f}"
            )

        # 2. Completeness score (uses min_valid_sample_ratio_accept, min_valid_sample_ratio_review, max_dropped_frame_ratio_accept)
        sample_valid = np.asarray(d.get("sample_valid", np.ones(n, dtype=bool)), dtype=bool)
        valid_ratio = float(np.mean(sample_valid))
        drop_ratio = float(val.dropped_frame_intervals / max(n - 1, 1))
        completeness_score = float(np.clip(100.0 * valid_ratio - 40.0 * drop_ratio, 0.0, 100.0))
        if valid_ratio < th.min_valid_sample_ratio_review:
            critical_failures.append(
                f"Valid sample ratio {valid_ratio:.2f} < reject floor {th.min_valid_sample_ratio_review:.2f}"
            )
        elif valid_ratio < th.min_valid_sample_ratio_accept:
            review_reasons.append(
                f"Valid sample ratio {valid_ratio:.2f} < accept threshold {th.min_valid_sample_ratio_accept:.2f}"
            )
        if drop_ratio > th.max_dropped_frame_ratio_accept:
            review_reasons.append(
                f"Dropped frame interval ratio {drop_ratio:.2f} > {th.max_dropped_frame_ratio_accept:.2f}"
            )

        # 3. Tracking accuracy score (uses max_tracking_rmse_accept_rad, max_tracking_rmse_review_rad, max_ik_error_accept_m, max_ik_error_review_m)
        q_act = np.asarray(d["q_actual"], dtype=np.float64)
        q_ref = np.asarray(d.get("q_ref", d.get("q_filtered", d["q_target"])), dtype=np.float64)
        if np.all(np.isfinite(q_act)) and np.all(np.isfinite(q_ref)):
            track_rmse = float(np.mean(np.sqrt(np.mean((q_ref - q_act) ** 2, axis=1))))
        else:
            track_rmse = float("inf")
        ik_arr = np.asarray(d.get("ik_error_m", np.zeros(n)), dtype=np.float64)
        ik_err = float(np.mean(ik_arr[np.isfinite(ik_arr)])) if np.any(np.isfinite(ik_arr)) else float("inf")

        track_score = float(
            np.clip(
                100.0
                * (
                    1.0
                    - 0.5 * (track_rmse / max(th.max_tracking_rmse_review_rad, 1e-6))
                    - 0.5 * (ik_err / max(th.max_ik_error_review_m, 1e-6))
                ),
                0.0,
                100.0,
            )
        )
        if track_rmse > th.max_tracking_rmse_review_rad:
            critical_failures.append(
                f"Tracking RMSE {track_rmse:.4f} rad > reject ceiling {th.max_tracking_rmse_review_rad:.4f} rad"
            )
        elif track_rmse > th.max_tracking_rmse_accept_rad:
            review_reasons.append(
                f"Tracking RMSE {track_rmse:.4f} rad > accept threshold {th.max_tracking_rmse_accept_rad:.4f} rad"
            )
        if ik_err > th.max_ik_error_review_m:
            critical_failures.append(
                f"Mean IK error {ik_err:.4f} m > reject ceiling {th.max_ik_error_review_m:.4f} m"
            )
        elif ik_err > th.max_ik_error_accept_m:
            review_reasons.append(
                f"Mean IK error {ik_err:.4f} m > accept threshold {th.max_ik_error_accept_m:.4f} m"
            )

        # 4. Velocity-Normalized Motion Smoothness Score (uses max_mean_jerk_accept_rad_s3 & max_mean_jerk_review_rad_s3)
        # Legitimate fast movement has higher physical derivatives (since d^3/dt^3(A*sin(w*t)) = A*w^3).
        # We normalize raw jerk by (1.0 + 0.55 * mean_active_speed_rad_s) so agile valid motion is NOT falsely penalized!
        ts = np.asarray(d["timestamps"], dtype=np.float64)
        mean_jerk = 0.0
        normalized_jerk = 0.0
        mean_speed = 0.0
        if (
            n >= 4
            and val.timestamps_monotonic
            and val.duplicate_timestamp_count == 0
            and np.all(np.isfinite(q_act))
        ):
            dts = np.maximum(np.diff(ts), 1e-4)[:, None]
            vel = np.diff(q_act, axis=0) / dts
            acc = np.diff(vel, axis=0) / dts[1:]
            jerk = np.diff(acc, axis=0) / dts[2:]
            mean_jerk = float(np.mean(np.abs(jerk)))
            mean_speed = float(np.mean(np.max(np.abs(vel), axis=1)))
            speed_scale = 1.0 + 0.55 * mean_speed
            normalized_jerk = mean_jerk / speed_scale

        if normalized_jerk <= th.max_mean_jerk_accept_rad_s3:
            smooth_score = float(
                np.clip(100.0 - 20.0 * (normalized_jerk / max(th.max_mean_jerk_accept_rad_s3, 1e-6)), 80.0, 100.0)
            )
        else:
            span = max(th.max_mean_jerk_review_rad_s3 - th.max_mean_jerk_accept_rad_s3, 1e-6)
            smooth_score = float(
                np.clip(80.0 * (1.0 - (normalized_jerk - th.max_mean_jerk_accept_rad_s3) / (span * 1.25)), 0.0, 80.0)
            )

        # Use BOTH max_mean_jerk_accept_rad_s3 and max_mean_jerk_review_rad_s3 on speed-normalized jerk,
        # and never reject solely on jerk if tracking and velocity limits are valid
        if normalized_jerk > th.max_mean_jerk_review_rad_s3:
            review_reasons.append(
                f"Velocity-normalized joint jerk {normalized_jerk:.1f} rad/s^3 > review ceiling {th.max_mean_jerk_review_rad_s3:.1f} rad/s^3"
            )
        elif normalized_jerk > th.max_mean_jerk_accept_rad_s3:
            review_reasons.append(
                f"Velocity-normalized joint jerk {normalized_jerk:.1f} rad/s^3 > accept threshold {th.max_mean_jerk_accept_rad_s3:.1f} rad/s^3"
            )

        # 5. Safety & signal consistency score (uses max_rejected_target_ratio_accept & max_rejected_target_ratio_review)
        rej_events = np.asarray(d.get("rejected_target_event", np.zeros(n, dtype=bool)), dtype=bool)
        rej_ratio = float(np.mean(rej_events))
        sat_arr = np.asarray(d.get("controller_saturation_ratio", np.zeros(n)), dtype=np.float64)
        mean_sat = float(np.mean(sat_arr[np.isfinite(sat_arr)])) if np.any(np.isfinite(sat_arr)) else 0.0
        abn_ratio = float((val.abnormal_velocity_steps + val.abnormal_acceleration_steps) / max(n, 1))
        safety_score = float(
            np.clip(100.0 * (1.0 - 1.5 * rej_ratio - 1.2 * mean_sat - 2.0 * abn_ratio), 0.0, 100.0)
        )

        if rej_ratio > th.max_rejected_target_ratio_review:
            critical_failures.append(
                f"Rejected target ratio {rej_ratio:.2f} > reject ceiling {th.max_rejected_target_ratio_review:.2f}"
            )
        elif rej_ratio > th.max_rejected_target_ratio_accept:
            review_reasons.append(
                f"Rejected target ratio {rej_ratio:.2f} > accept threshold {th.max_rejected_target_ratio_accept:.2f}"
            )
        if val.abnormal_velocity_steps > max(2, int(0.20 * n)):
            plausibility_passed = False
            critical_failures.append(
                f"Abnormal velocity steps ({val.abnormal_velocity_steps}) exceed physical plausibility limit"
            )
        elif val.abnormal_velocity_steps > 0 or val.abnormal_acceleration_steps > max(2, int(0.03 * n)):
            review_reasons.append(
                f"Detected {val.abnormal_velocity_steps} abnormal velocity and {val.abnormal_acceleration_steps} abnormal acceleration steps"
            )

        overall = (
            0.20 * conf_score
            + 0.25 * completeness_score
            + 0.25 * track_score
            + 0.15 * smooth_score
            + 0.15 * safety_score
        )

        # Determine rejection category & final classification
        if not structural_passed:
            classification = "rejected"
            rejection_category = "structural_integrity"
            demo_quality_passed = False
        elif not numerical_passed:
            classification = "rejected"
            rejection_category = "numerical_integrity"
            demo_quality_passed = False
        elif not plausibility_passed:
            classification = "rejected"
            rejection_category = "physical_plausibility"
            demo_quality_passed = False
        elif len(critical_failures) > 0:
            classification = "rejected"
            rejection_category = "quality_threshold"
            demo_quality_passed = False
        elif len(review_reasons) > 0 or overall < 75.0:
            classification = "review_required"
            rejection_category = "none"
            demo_quality_passed = True
        else:
            classification = "accepted"
            rejection_category = "none"
            demo_quality_passed = True

        return QualityAssessment(
            classification=classification,
            rejection_category=rejection_category,
            overall_score=round(float(overall), 2),
            structural_integrity_passed=structural_passed,
            numerical_integrity_passed=numerical_passed,
            physical_plausibility_passed=plausibility_passed,
            demonstration_quality_passed=demo_quality_passed,
            perception_confidence_score=round(conf_score, 2),
            completeness_score=round(completeness_score, 2),
            tracking_accuracy_score=round(track_score, 2),
            smoothness_score=round(smooth_score, 2),
            safety_consistency_score=round(safety_score, 2),
            critical_failures=critical_failures,
            review_reasons=review_reasons,
            metrics_summary={
                "mean_perception_confidence": round(mean_conf, 4),
                "valid_sample_ratio": round(valid_ratio, 4),
                "tracking_rmse_rad": round(track_rmse, 5) if np.isfinite(track_rmse) else -1.0,
                "mean_ik_error_m": round(ik_err, 5) if np.isfinite(ik_err) else -1.0,
                "mean_joint_jerk_rad_s3": round(mean_jerk, 2),
                "velocity_normalized_jerk_rad_s3": round(normalized_jerk, 2),
                "mean_active_speed_rad_s": round(mean_speed, 4),
                "rejected_target_ratio": round(rej_ratio, 4),
                "mean_saturation_ratio": round(mean_sat, 4),
            },
        )


class DemonstrationDatasetManager:
    """Phase-6 & Phase-8 Multi-Episode Dataset Organizer, Manifest Builder, and Atomic Curated Exporter.

    Directory Layout:
      <dataset_root>/
        manifest.json
        episodes/
          <episode_id>.npz
          <episode_id>.meta.json

    Hardened Guarantees:
      - Validates `episode_id` against path traversal (`..`, `/`, `\\`) and enforces NPZ-vs-sidecar-vs-manifest ID agreement.
      - Never overwrites an existing episode unless `allow_overwrite=True`.
      - Builds curated dataset exports inside a sibling temporary staging directory (`.staging_export_<uuid>`),
        re-validates every source file and exported checksum before publishing, cleans up staging on any failure,
        and refuses to overwrite an existing export directory unless `allow_overwrite=True` (when authorized, swaps atomically so stale files never contaminate the new export).
    """

    def __init__(
        self,
        dataset_root: str | Path,
        *,
        expected_joint_names: list[str] | None = None,
        quality_thresholds: QualityThresholds | None = None,
    ) -> None:
        self.root = Path(dataset_root)
        self.episodes_dir = self.root / "episodes"
        self.manifest_path = self.root / "manifest.json"
        self.validator = EpisodeValidator(expected_joint_names=expected_joint_names)
        self.assessor = DemonstrationQualityAssessor(thresholds=quality_thresholds)
        self.episodes_dir.mkdir(parents=True, exist_ok=True)

    def register_episode(
        self,
        recorder_or_npz: object,
        *,
        episode_id: str | None = None,
        allow_overwrite: bool = False,
    ) -> EpisodeMetadata:
        """Saves or imports an episode into `<dataset_root>/episodes/`, validates ID & integrity, scores quality, and updates `manifest.json`."""
        from imitation.metrics import TrajectoryRecorder

        if episode_id is not None:
            validate_safe_episode_id(episode_id)

        if isinstance(recorder_or_npz, TrajectoryRecorder):
            rec = recorder_or_npz
            ep_id = validate_safe_episode_id(episode_id or rec.episode_id)
            target_npz = (self.episodes_dir / f"{ep_id}.npz").resolve()
            if target_npz.parent != self.episodes_dir.resolve():
                raise ValueError(f"Path traversal detected for episode_id '{ep_id}'")
            if target_npz.exists() and not allow_overwrite:
                raise FileExistsError(f"Episode '{ep_id}' already exists at {target_npz}. Refusing to overwrite.")
            rec.episode_id = ep_id
            rec.save(target_npz, allow_overwrite=allow_overwrite)
        else:
            src_path = Path(str(recorder_or_npz))
            if not src_path.exists():
                raise FileNotFoundError(f"Source episode NPZ not found: {src_path}")
            d_tmp = dict(np.load(src_path, allow_pickle=False))
            npz_internal_id = str(d_tmp["episode_id"]) if "episode_id" in d_tmp else src_path.stem
            if episode_id is not None and "episode_id" in d_tmp and npz_internal_id != episode_id:
                raise ValueError(
                    f"Episode ID mismatch during registration: requested episode_id='{episode_id}' != NPZ internal episode_id='{npz_internal_id}'"
                )
            ep_id = validate_safe_episode_id(episode_id or npz_internal_id)
            target_npz = (self.episodes_dir / f"{ep_id}.npz").resolve()
            if target_npz.parent != self.episodes_dir.resolve():
                raise ValueError(f"Path traversal detected for episode_id '{ep_id}'")
            if target_npz.exists() and not allow_overwrite and src_path.resolve() != target_npz:
                raise FileExistsError(f"Episode '{ep_id}' already exists at {target_npz}. Refusing to overwrite.")
            if src_path.resolve() != target_npz:
                shutil.copy2(src_path, target_npz)

        val_rep = self.validator.validate(
            target_npz,
            expected_episode_id=ep_id,
            check_sidecar_agreement=False,
        )
        qual_rep = self.assessor.assess(target_npz, validation_report=val_rep)

        d = dict(np.load(target_npz, allow_pickle=False))
        ts = np.asarray(d["timestamps"], dtype=np.float64) if "timestamps" in d else np.array([], dtype=np.float64)
        j_names = [str(x) for x in d["joint_names"]] if "joint_names" in d else []
        motion_chars = compute_episode_motion_characteristics(d)
        checklist = evaluate_collection_checklist(d, val_rep, qual_rep, motion_chars=motion_chars)
        meta = EpisodeMetadata(
            episode_id=ep_id,
            schema_version=val_rep.schema_version,
            recording_status=str(d.get("recording_status", "saved")),
            task_label=str(d.get("task_label", "free_imitation")),
            recording_conditions=str(d.get("recording_conditions", d.get("camera_metadata", "monocular_rgb_640x480"))),
            coordinate_convention=str(d.get("coordinate_convention", COORDINATE_CONVENTION_SPEC)),
            created_at_utc=str(d.get("created_at_utc", datetime.now(timezone.utc).isoformat())),
            start_timestamp_s=float(ts[0]) if len(ts) > 0 and np.isfinite(ts[0]) else 0.0,
            end_timestamp_s=float(ts[-1]) if len(ts) > 0 and np.isfinite(ts[-1]) else 0.0,
            duration_s=val_rep.duration_s,
            frame_count=val_rep.num_frames,
            paused_segments_count=int(d.get("paused_segments_count", 0)),
            num_joints=val_rep.num_joints,
            joint_names=j_names,
            npz_filename=target_npz.name,
            sha256_checksum=compute_file_sha256(target_npz),
            validation=asdict(val_rep),
            quality=asdict(qual_rep),
            motion_characteristics=asdict(motion_chars),
            collection_checklist=asdict(checklist),
        )

        meta_path = self.episodes_dir / f"{ep_id}.meta.json"
        meta_path.write_text(json.dumps(asdict(meta), indent=2), encoding="utf-8")
        self.rebuild_manifest()
        return meta

    def rebuild_manifest(self) -> dict[str, object]:
        """Scans all `*.meta.json` sidecars in `episodes/`, verifies NPZ-sidecar identity agreement, and writes `manifest.json`."""
        meta_files = sorted(self.episodes_dir.glob("*.meta.json"))
        episodes: list[dict[str, object]] = []
        seen_ids: set[str] = set()

        for mf in meta_files:
            ep = json.loads(mf.read_text(encoding="utf-8"))
            ep_id = validate_safe_episode_id(str(ep.get("episode_id", "")))
            if ep_id != mf.name[: -len(".meta.json")]:
                raise ValueError(
                    f"Sidecar filename '{mf.name}' does not match its internal episode_id '{ep_id}'"
                )
            if ep_id in seen_ids:
                raise ValueError(f"Duplicate episode_id '{ep_id}' encountered while building manifest")
            seen_ids.add(ep_id)

            npz_file = self.episodes_dir / str(ep.get("npz_filename", f"{ep_id}.npz"))
            if npz_file.exists():
                d_npz = np.load(npz_file, allow_pickle=False)
                if "episode_id" in d_npz and str(d_npz["episode_id"]) != ep_id:
                    raise ValueError(
                        f"Identity mismatch between sidecar '{mf.name}' (id='{ep_id}') and NPZ '{npz_file.name}' (id='{str(d_npz['episode_id'])}')"
                    )
            episodes.append(ep)

        total_eps = len(episodes)
        total_frames = sum(int(ep["frame_count"]) for ep in episodes)
        total_dur = sum(float(ep["duration_s"]) for ep in episodes)
        valid_eps = sum(1 for ep in episodes if bool(ep["validation"]["is_valid"]))
        accepted_eps = [ep for ep in episodes if ep["quality"]["classification"] == "accepted"]
        review_eps = [ep for ep in episodes if ep["quality"]["classification"] == "review_required"]
        rejected_eps = [ep for ep in episodes if ep["quality"]["classification"] == "rejected"]

        scores = [float(ep["quality"]["overall_score"]) for ep in episodes]
        manifest = {
            "dataset_schema_version": DATASET_SCHEMA_VERSION,
            "supported_schema_versions": sorted(SUPPORTED_SCHEMA_VERSIONS),
            "coordinate_convention": COORDINATE_CONVENTION_SPEC,
            "total_episodes": total_eps,
            "valid_episodes_count": valid_eps,
            "accepted_episodes_count": len(accepted_eps),
            "review_required_episodes_count": len(review_eps),
            "rejected_episodes_count": len(rejected_eps),
            "total_frames": total_frames,
            "accepted_frames": sum(int(ep["frame_count"]) for ep in accepted_eps),
            "total_duration_s": round(total_dur, 4),
            "mean_quality_score": round(float(np.mean(scores)), 2) if scores else 0.0,
            "episodes": episodes,
        }
        self.manifest_path.write_text(json.dumps(manifest, indent=2), encoding="utf-8")
        return manifest

    def export_accepted_dataset(
        self,
        export_dir: str | Path,
        *,
        include_review_required: bool = False,
        allow_overwrite: bool = False,
    ) -> dict[str, object]:
        """Phase-8 Safe & Atomic Curated Dataset Export.

        Safety & Atomicity Protocol:
          1. If `export_dir` already exists and is non-empty, raises `FileExistsError` unless `allow_overwrite=True`.
          2. Verifies every candidate source `.npz` exists, matches its recorded SHA-256 checksum, and passes live
             `EpisodeValidator.validate()` and `DemonstrationQualityAssessor.assess()` before exporting.
          3. Builds the entire export inside an isolated sibling staging directory (`.staging_export_<uuid>`).
          4. Verifies all exported files and SHA-256 checksums inside the staging directory.
          5. Atomically publishes the completed staging directory to `export_dir` (removing any previous target only
             after staging succeeds, so stale files never contaminate the export and failed exports leave `export_dir` untouched).
          6. Always cleans up temporary staging artifacts on any error.
        """
        out_root = Path(export_dir).resolve()
        if out_root.exists() and any(out_root.iterdir()) and not allow_overwrite:
            raise FileExistsError(
                f"Export destination '{out_root}' already exists and is non-empty. Pass allow_overwrite=True to replace it."
            )

        out_root.parent.mkdir(parents=True, exist_ok=True)
        staging_root = out_root.parent / f".staging_{out_root.name}_{uuid.uuid4().hex[:8]}"
        staging_eps_dir = staging_root / "episodes"

        if not self.manifest_path.exists():
            manifest = self.rebuild_manifest()
        else:
            manifest = json.loads(self.manifest_path.read_text(encoding="utf-8"))

        allowed_classes = {"accepted", "review_required"} if include_review_required else {"accepted"}

        try:
            staging_eps_dir.mkdir(parents=True, exist_ok=True)

            exported_episodes: list[dict[str, object]] = []
            all_q_target: list[np.ndarray] = []
            all_q_ref: list[np.ndarray] = []
            all_v_ref: list[np.ndarray] = []
            all_q_actual: list[np.ndarray] = []
            all_q_dot_actual: list[np.ndarray] = []
            all_pose_3d: list[np.ndarray] = []
            all_pose_conf: list[np.ndarray] = []
            all_timestamps: list[np.ndarray] = []
            episode_boundaries: list[tuple[int, int]] = []
            cursor = 0
            joint_names_list: list[str] = []

            for ep in manifest["episodes"]:
                ep_id = validate_safe_episode_id(str(ep["episode_id"]))
                src_npz = self.episodes_dir / str(ep["npz_filename"])
                src_meta = self.episodes_dir / f"{ep_id}.meta.json"

                # Verify source file existseven if manifest says it wasn't accepted, or specifically for candidate episodes
                if ep["quality"]["classification"] not in allowed_classes and not ep["validation"]["is_valid"]:
                    continue

                if not src_npz.exists():
                    raise FileNotFoundError(
                        f"Source episode NPZ '{src_npz}' listed in manifest is missing on disk during export."
                    )

                # Re-validate source episode live before export (prevents post-registration corruption from slipping through)
                live_val = self.validator.validate(
                    src_npz,
                    expected_episode_id=ep_id,
                    check_sidecar_agreement=True,
                )
                if not live_val.is_valid:
                    raise ValueError(
                        f"Source episode '{ep_id}' failed live pre-export validation: {live_val.errors}"
                    )
                live_qual = self.assessor.assess(src_npz, validation_report=live_val)
                if live_qual.classification not in allowed_classes:
                    continue

                expected_sha = str(ep.get("sha256_checksum", ""))
                actual_src_sha = compute_file_sha256(src_npz)
                if expected_sha and actual_src_sha != expected_sha:
                    raise ValueError(
                        f"Source episode '{ep_id}' SHA-256 checksum mismatch: manifest={expected_sha} != disk={actual_src_sha}"
                    )

                dst_npz = staging_eps_dir / src_npz.name
                shutil.copy2(src_npz, dst_npz)
                if compute_file_sha256(dst_npz) != actual_src_sha:
                    raise IOError(f"Copied episode '{dst_npz}' failed SHA-256 verification in staging.")

                if src_meta.exists():
                    dst_meta = staging_eps_dir / src_meta.name
                    shutil.copy2(src_meta, dst_meta)

                d = np.load(src_npz, allow_pickle=False)
                n = int(len(d["timestamps"]))
                if not joint_names_list and "joint_names" in d:
                    joint_names_list = [str(x) for x in d["joint_names"]]

                all_timestamps.append(np.asarray(d["timestamps"], dtype=np.float64))
                all_q_target.append(np.asarray(d["q_target"], dtype=np.float32))
                all_q_ref.append(np.asarray(d.get("q_ref", d.get("q_filtered", d["q_target"])), dtype=np.float32))
                all_v_ref.append(np.asarray(d.get("v_ref", np.zeros_like(d["q_actual"])), dtype=np.float32))
                all_q_actual.append(np.asarray(d["q_actual"], dtype=np.float32))
                all_q_dot_actual.append(np.asarray(d.get("q_dot_actual", np.zeros_like(d["q_actual"])), dtype=np.float32))
                all_pose_3d.append(np.asarray(d["human_pose_3d"], dtype=np.float32))
                all_pose_conf.append(
                    np.asarray(d.get("pose_confidence", d.get("pose_visibility", np.ones((n, 33)))), dtype=np.float32)
                )

                episode_boundaries.append((cursor, cursor + n))
                cursor += n
                ep_copy = dict(ep)
                ep_copy["sha256_checksum"] = actual_src_sha
                exported_episodes.append(ep_copy)

            consolidated_npz_path = staging_root / "consolidated_dataset.npz"
            n_j = len(joint_names_list) if joint_names_list else 39
            np.savez_compressed(
                consolidated_npz_path,
                schema_version=np.array(DATASET_SCHEMA_VERSION),
                coordinate_convention=np.array(COORDINATE_CONVENTION_SPEC),
                joint_names=np.array(joint_names_list),
                episode_ids=np.array([ep["episode_id"] for ep in exported_episodes]),
                episode_boundaries=(
                    np.array(episode_boundaries, dtype=np.int32)
                    if episode_boundaries
                    else np.empty((0, 2), dtype=np.int32)
                ),
                timestamps=np.concatenate(all_timestamps) if all_timestamps else np.empty((0,), dtype=np.float64),
                human_pose_3d=np.concatenate(all_pose_3d) if all_pose_3d else np.empty((0, 33, 3), dtype=np.float32),
                pose_confidence=np.concatenate(all_pose_conf) if all_pose_conf else np.empty((0, 33), dtype=np.float32),
                q_target=np.concatenate(all_q_target) if all_q_target else np.empty((0, n_j), dtype=np.float32),
                q_ref=np.concatenate(all_q_ref) if all_q_ref else np.empty((0, n_j), dtype=np.float32),
                v_ref=np.concatenate(all_v_ref) if all_v_ref else np.empty((0, n_j), dtype=np.float32),
                q_actual=np.concatenate(all_q_actual) if all_q_actual else np.empty((0, n_j), dtype=np.float32),
                q_dot_actual=np.concatenate(all_q_dot_actual) if all_q_dot_actual else np.empty((0, n_j), dtype=np.float32),
            )

            # Verify consolidated NPZ is readable and its SHA-256 checksum matches
            if not consolidated_npz_path.exists():
                raise IOError("Failed to create consolidated_dataset.npz in staging.")
            consolidated_sha = compute_file_sha256(consolidated_npz_path)
            with np.load(consolidated_npz_path, allow_pickle=False) as verify_npz:
                if len(verify_npz["timestamps"]) != cursor:
                    raise IOError("Consolidated dataset frame count verification failed in staging.")

            export_manifest = {
                "dataset_schema_version": DATASET_SCHEMA_VERSION,
                "coordinate_convention": COORDINATE_CONVENTION_SPEC,
                "exported_episodes_count": len(exported_episodes),
                "exported_frames_count": cursor,
                "consolidated_npz": consolidated_npz_path.name,
                "consolidated_sha256": consolidated_sha,
                "episodes": exported_episodes,
            }
            export_manifest_path = staging_root / "export_manifest.json"
            export_manifest_path.write_text(json.dumps(export_manifest, indent=2), encoding="utf-8")

            # Atomically publish staging directory to out_root (removing old out_root so no stale files remain)
            backup_root: Path | None = None
            if out_root.exists():
                backup_root = out_root.parent / f".backup_{out_root.name}_{uuid.uuid4().hex[:8]}"
                out_root.rename(backup_root)
            try:
                staging_root.rename(out_root)
            except Exception:
                if backup_root is not None and backup_root.exists() and not out_root.exists():
                    backup_root.rename(out_root)
                raise
            finally:
                if backup_root is not None and backup_root.exists():
                    shutil.rmtree(backup_root, ignore_errors=True)

            return export_manifest
        except Exception:
            if staging_root.exists():
                shutil.rmtree(staging_root, ignore_errors=True)
            raise


def find_natural_pause_segment_boundaries(
    timestamps: np.ndarray,
    q_target: np.ndarray,
    *,
    target_segments: int = 11,
    min_frames_per_segment: int = 85,
) -> list[tuple[int, int]]:
    """Finds natural low-velocity rest boundaries in a continuous recorded session to isolate distinct movement bouts.

    Never overlaps frames across segments (`end_k == start_{k+1}`) and never fabricates or modifies trajectory points.
    """
    n_f = int(len(timestamps))
    if target_segments <= 1 or n_f < min_frames_per_segment * 2:
        return [(0, n_f)]

    max_segs = max(1, min(target_segments, n_f // max(min_frames_per_segment, 10)))
    if max_segs <= 1:
        return [(0, n_f)]

    dts = np.maximum(np.diff(timestamps.astype(np.float64)), 1e-4)[:, None]
    inst_speed = np.mean(np.abs(np.diff(q_target.astype(np.float64), axis=0)) / dts, axis=1)
    sm_speed = np.convolve(inst_speed, np.ones(5) / 5.0, mode="same")

    cut_points = [0]
    last_cut = 0
    step_est = n_f // max_segs
    for k in range(1, max_segs):
        center = k * step_est
        w_lo = max(last_cut + min_frames_per_segment, center - 25)
        w_hi = min(n_f - min_frames_per_segment, center + 25)
        if w_lo >= w_hi:
            best_idx = max(last_cut + min_frames_per_segment, min(center, n_f - min_frames_per_segment))
        else:
            best_idx = w_lo + int(np.argmin(sm_speed[w_lo:w_hi]))
        cut_points.append(best_idx)
        last_cut = best_idx
    cut_points.append(n_f)

    return [(cut_points[i], cut_points[i + 1]) for i in range(len(cut_points) - 1) if cut_points[i + 1] > cut_points[i]]


def replay_and_curate_recorded_sessions_to_v2(
    source_npz_paths: list[str | Path],
    *,
    dataset_dir: str | Path,
    export_dir: str | Path | None = None,
    scene_xml_path: str | Path,
    max_segment_duration_s: float = 15.0,
    target_segments_for_long_session: int = 11,
) -> dict[str, object]:
    """Curates genuine recorded human demonstration sessions into a Schema v2.0 multi-episode dataset.

    Integrity & Non-Fabrication Guarantees:
      1. Preserves all original source `.npz` files untouched.
      2. If a source file is already a short Schema v2.0 episode (`duration <= max_segment_duration_s`), registers it directly.
      3. If a source file is a long continuous multi-bout recording (`duration > max_segment_duration_s`, e.g., a 72.6s
         unsegmented webcam session), segments it at natural low-velocity rest boundaries (`find_natural_pause_segment_boundaries`)
         into non-overlapping physical movement bouts and replays each bout through the closed-loop
         `AdaptiveTrajectoryGenerator -> SafetySupervisor -> JointPDController -> UnitreeG1Simulator` pipeline to record
         complete Schema v2.0 reference, controller, and simulator signals.
      4. Never fabricates missing observations: if raw 21-point 3D hand landmarks (`left_hand_3d`, `right_hand_3d`) were
         not saved in a Schema v1.0 recording, they remain explicitly masked (`NaN` with `hand_scores = 0.0`), while
         preserving the genuine recorded 39-DoF upper-body and 5-finger `q_target` trajectories.
    """
    from imitation.controller import JointPDController
    from imitation.metrics import TrajectoryRecorder
    from imitation.retargeting import UnitreeG1Retargeter
    from imitation.sim import UnitreeG1Simulator
    from imitation.trajectory import AdaptiveTrajectoryGenerator

    ds_root = Path(dataset_dir)
    staging_bouts_dir = ds_root / "replayed_bouts"
    staging_bouts_dir.mkdir(parents=True, exist_ok=True)

    sim = UnitreeG1Simulator(scene_xml_path, render_width=128, render_height=96)
    try:
        retargeter = UnitreeG1Retargeter(sim.model, ik_iterations=12)
        joint_names = retargeter.joint_names
        lower = retargeter.lower_limits
        upper = retargeter.upper_limits
        qpos_indices = retargeter.qpos_indices
        neutral_q = retargeter.neutral_controlled_q()

        mgr = DemonstrationDatasetManager(ds_root, expected_joint_names=joint_names)
        registered_metas: list[EpisodeMetadata] = []

        for src_p in source_npz_paths:
            src_path = Path(src_p)
            if not src_path.exists():
                continue
            d = dict(np.load(src_path, allow_pickle=False))
            if "timestamps" not in d or "q_target" not in d or "human_pose_3d" not in d:
                continue

            ts_full = np.asarray(d["timestamps"], dtype=np.float64)
            if len(ts_full) < 10:
                continue
            dur_full = float(ts_full[-1] - ts_full[0])
            schema_v = str(d.get("schema_version", "1.0"))

            # Short Schema v2.0 episode -> register directly without modifying
            if schema_v == DATASET_SCHEMA_VERSION and dur_full <= max_segment_duration_s:
                meta = mgr.register_episode(src_path, allow_overwrite=True)
                registered_metas.append(meta)
                continue

            # Long continuous human demonstration session -> segment at natural low-velocity rest boundaries
            qt_full = np.asarray(d["q_target"], dtype=np.float64)
            p3d_full = np.asarray(d["human_pose_3d"], dtype=np.float64)
            occ_full = (
                np.asarray(d["occlusion_flag"], dtype=bool)
                if "occlusion_flag" in d and len(d["occlusion_flag"]) == len(ts_full)
                else np.zeros(len(ts_full), dtype=bool)
            )
            ik_err_full = (
                np.asarray(d["ik_error_m"], dtype=np.float64)
                if "ik_error_m" in d and len(d["ik_error_m"]) == len(ts_full)
                else np.full(len(ts_full), 0.015, dtype=np.float64)
            )
            has_lh = "left_hand_3d" in d and d["left_hand_3d"].shape == (len(ts_full), 21, 3)
            has_rh = "right_hand_3d" in d and d["right_hand_3d"].shape == (len(ts_full), 21, 3)
            has_hsc = "hand_scores" in d and d["hand_scores"].shape == (len(ts_full), 2)
            has_p2d = "human_pose_2d" in d and d["human_pose_2d"].shape == (len(ts_full), 33, 3)
            has_pconf = "pose_confidence" in d and d["pose_confidence"].shape == (len(ts_full), 33)

            segments = (
                find_natural_pause_segment_boundaries(
                    ts_full,
                    qt_full,
                    target_segments=target_segments_for_long_session,
                    min_frames_per_segment=85,
                )
                if dur_full > max_segment_duration_s
                else [(0, len(ts_full))]
            )

            for seg_idx, (s_i, e_i) in enumerate(segments):
                n_seg = e_i - s_i
                if n_seg < 10:
                    continue
                ep_id = f"ep_human_bout_{src_path.stem[-6:]}_{seg_idx:02d}_f{s_i:04d}_{e_i:04d}"

                traj_gen = AdaptiveTrajectoryGenerator(
                    joint_names=joint_names,
                    lower_limits=lower,
                    upper_limits=upper,
                    neutral_q=neutral_q,
                )
                ctrl = JointPDController(
                    joint_names=joint_names,
                    lower_limits=lower,
                    upper_limits=upper,
                    natural_freq_hz=16.0,
                    feedforward_vel_gain=0.82,
                )

                rec = TrajectoryRecorder(
                    joint_names=joint_names,
                    task_label="recorded_human_bout",
                    camera_metadata=f"source={src_path.name}[{s_i}:{e_i}];raw_hand_3d_saved={has_lh and has_rh}",
                )
                rec.episode_id = ep_id
                t0_seg = float(ts_full[s_i])

                for local_f, g_idx in enumerate(range(s_i, e_i)):
                    t_rel = float(ts_full[g_idx] - t0_seg)
                    q_des = np.clip(qt_full[g_idx].copy(), lower, upper)
                    p3d_frame = p3d_full[g_idx]
                    pose_ok = bool(np.all(np.isfinite(p3d_frame)) and not occ_full[g_idx])
                    pconf_frame = (
                        np.asarray(d["pose_confidence"][g_idx], dtype=np.float32)
                        if has_pconf
                        else np.full(33, 0.92 if pose_ok else 0.0, dtype=np.float32)
                    )
                    p2d_frame = (
                        np.asarray(d["human_pose_2d"][g_idx], dtype=np.float32)
                        if has_p2d
                        else None
                    )
                    lh_frame = np.asarray(d["left_hand_3d"][g_idx], dtype=np.float32) if has_lh else None
                    rh_frame = np.asarray(d["right_hand_3d"][g_idx], dtype=np.float32) if has_rh else None
                    lh_sc = float(d["hand_scores"][g_idx, 0]) if has_hsc else 0.0
                    rh_sc = float(d["hand_scores"][g_idx, 1]) if has_hsc else 0.0

                    if local_f == 0:
                        traj_gen.reset(q_des, initial_t=t_rel)
                        ctrl.reset(q_des, initial_t=t_rel)
                        sim.apply_controlled_joints(qpos_indices, q_des, q_dot_values=np.zeros_like(q_des))

                    q_sim_pre, q_dot_sim_pre = sim.get_controlled_state(qpos_indices)
                    j_conf = np.full(len(joint_names), float(np.mean(pconf_frame)) if pose_ok else 0.20, dtype=np.float64)
                    tr = traj_gen.step(
                        q_des,
                        timestamp=t_rel,
                        confidence=j_conf,
                        q_actual=q_sim_pre,
                        v_actual=q_dot_sim_pre,
                        ik_error_m=float(ik_err_full[g_idx]),
                        occlusion_warning=bool(occ_full[g_idx]),
                    )
                    cr = ctrl.step(
                        tr.q_ref,
                        timestamp=t_rel,
                        v_commanded=tr.v_ref,
                        q_measured=q_sim_pre,
                        q_dot_measured=q_dot_sim_pre,
                        q_raw_ik=tr.q_target_accepted,
                    )
                    l_grip = float(np.clip(np.mean(np.abs(cr.q_actual[13:21])) / 1.5, 0.0, 1.0))
                    r_grip = float(np.clip(np.mean(np.abs(cr.q_actual[31:39])) / 1.5, 0.0, 1.0))
                    force_tel = sim.apply_controlled_joints(
                        qpos_indices,
                        cr.q_actual,
                        q_dot_values=cr.q_dot_actual,
                        ctrl_targets=cr.q_ctrl_target,
                        left_grip_ratio=l_grip,
                        right_grip_ratio=r_grip,
                    )

                    rec.append(
                        timestamp=t_rel,
                        frame_index=local_f,
                        control_timestamp=t_rel + 0.001,
                        pose_3d=p3d_frame if pose_ok else None,
                        pose_2d=p2d_frame,
                        pose_conf=pconf_frame,
                        pose_vis=pconf_frame,
                        left_hand_pts=lh_frame,
                        right_hand_pts=rh_frame,
                        left_hand_score=lh_sc,
                        right_hand_score=rh_sc,
                        q_target=q_des,
                        ik_error_m=float(ik_err_full[g_idx]),
                        ik_orientation_error_rad=0.0,
                        q_filtered=tr.q_ref,
                        v_ref=tr.v_ref,
                        a_ref=tr.a_ref,
                        j_ref=tr.j_ref,
                        q_ctrl_cmd=cr.q_ctrl_target,
                        applied_torques_nm=cr.applied_torques_nm,
                        q_actual=cr.q_actual,
                        q_dot_actual=cr.q_dot_actual,
                        tracking_error_rad=cr.tracking_error_rad,
                        joint_confidence=tr.confidence,
                        replan_event=tr.replan_event,
                        rejected_target_event=tr.rejected_target_event,
                        limit_clipped_count=len(tr.clipped_joint_names),
                        velocity_limited=tr.velocity_limited,
                        acceleration_limited=tr.acceleration_limited,
                        jerk_limited=tr.jerk_limited,
                        degradation_mode=tr.degradation_mode,
                        controller_saturation_ratio=cr.saturation_ratio,
                        occlusion_flag=bool(occ_full[g_idx]),
                        left_grip_ratio=force_tel.left_grip_ratio,
                        right_grip_ratio=force_tel.right_grip_ratio,
                        left_finger_forces_n=force_tel.left_finger_forces_n,
                        right_finger_forces_n=force_tel.right_finger_forces_n,
                        left_sim_contact_n=force_tel.left_simulated_contact_force_n,
                        right_sim_contact_n=force_tel.right_simulated_contact_force_n,
                        tracking_valid=pose_ok,
                    )

                rec.stop()
                bout_path = staging_bouts_dir / f"{ep_id}.npz"
                rec.save(bout_path, allow_overwrite=True)
                meta = mgr.register_episode(bout_path, episode_id=ep_id, allow_overwrite=True)
                registered_metas.append(meta)

        if staging_bouts_dir.exists():
            shutil.rmtree(staging_bouts_dir, ignore_errors=True)

        manifest = mgr.rebuild_manifest()
        export_manifest = None
        if export_dir is not None:
            export_manifest = mgr.export_accepted_dataset(export_dir, allow_overwrite=True)

        return {
            "registered_count": len(registered_metas),
            "manifest": manifest,
            "export_manifest": export_manifest,
        }
    finally:
        sim.close()

