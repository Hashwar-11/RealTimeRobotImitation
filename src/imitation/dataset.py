"""Structured Demonstration Dataset Pipeline: Schema v2.0, Validation, Explainable Quality Scoring, Manifest & Export.

Provides a reproducible demonstration data collection, validation, quality assessment, dataset curation,
and export system for `RealTimeRobotImitation` without silent repair or data fabrication.

Explicitly distinguishes:
  1. Human-derived observations (`human_pose_3d`, `human_pose_2d`, `left_hand_3d`, `right_hand_3d`, `pose_confidence`, `pose_visibility`)
  2. Retargeted / IK-generated joint targets (`q_target`, `ik_error_m`, `ik_orientation_error_rad`)
  3. Trajectory generator references (`q_ref`, `v_ref`, `a_ref`, `j_ref`)
  4. Controller commands (`q_ctrl_cmd`, `applied_torques_nm`, `controller_saturation_ratio`)
  5. Actual MuJoCo simulator measurements (`q_actual`, `q_dot_actual`, `simulated_contact_forces_n`)
"""

from __future__ import annotations

from dataclasses import asdict, dataclass, field
from datetime import datetime, timezone
import hashlib
import json
from pathlib import Path
import shutil
import numpy as np


DATASET_SCHEMA_VERSION = "2.0"
SUPPORTED_SCHEMA_VERSIONS = {"1.0", "2.0"}
COORDINATE_CONVENTION_SPEC = (
    "human_pose_3d: MediaPipe hip-centered metric world coordinates (m); "
    "robot joints: Unitree G1 + Revo 5-Finger radians in MuJoCo body frame; "
    "timestamps: monotonic presentation seconds (s)"
)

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


@dataclass
class ValidationReport:
    """Explicit result of Phase-4 episode validation (never silently alters or deletes corrupted data)."""

    episode_path: str
    episode_id: str
    schema_version: str
    version_compatible: bool
    is_valid: bool
    num_frames: int
    num_joints: int
    duration_s: float
    errors: list[str] = field(default_factory=list)
    warnings: list[str] = field(default_factory=list)
    missing_signals: list[str] = field(default_factory=list)
    dimension_mismatches: list[str] = field(default_factory=list)
    non_finite_joint_count: int = 0
    non_finite_unmasked_pose_count: int = 0
    timestamps_monotonic: bool = True
    duplicate_timestamp_count: int = 0
    dropped_frame_intervals: int = 0
    abnormal_velocity_steps: int = 0
    abnormal_acceleration_steps: int = 0
    invalid_confidence_count: int = 0
    repair_notes: list[str] = field(default_factory=list)


@dataclass
class QualityThresholds:
    """Configurable, transparent thresholds for Phase-5 demonstration quality assessment."""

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
    overall_score: float  # [0.0, 100.0]
    perception_confidence_score: float
    completeness_score: float
    tracking_accuracy_score: float
    smoothness_score: float
    safety_consistency_score: float
    critical_failures: list[str] = field(default_factory=list)
    review_reasons: list[str] = field(default_factory=list)
    metrics_summary: dict[str, float] = field(default_factory=dict)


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


def compute_file_sha256(path: str | Path) -> str:
    h = hashlib.sha256()
    with Path(path).open("rb") as f:
        while chunk := f.read(65536):
            h.update(chunk)
    return h.hexdigest()


class EpisodeValidator:
    """Phase-4 Demonstration Episode Validator.

    Checks schema version compatibility, missing signals, tensor dimensions, non-finite values,
    timestamp monotonicity, duplicate timestamps, dropped frames, joint ordering consistency,
    coordinate convention metadata, abnormal joint velocities/accelerations, and confidence bounds.
    """

    def __init__(
        self,
        expected_joint_names: list[str] | None = None,
        max_plausible_velocity_rad_s: float = 14.0,
        max_plausible_acceleration_rad_s2: float = 160.0,
        dropped_frame_dt_threshold_s: float = 0.085,
    ) -> None:
        self.expected_joint_names = None if expected_joint_names is None else list(expected_joint_names)
        self.max_plausible_velocity_rad_s = float(max_plausible_velocity_rad_s)
        self.max_plausible_acceleration_rad_s2 = float(max_plausible_acceleration_rad_s2)
        self.dropped_frame_dt_threshold_s = float(dropped_frame_dt_threshold_s)

    def validate(self, npz_path: str | Path) -> ValidationReport:
        p = Path(npz_path)
        if not p.exists():
            return ValidationReport(
                episode_path=str(p),
                episode_id="missing",
                schema_version="unknown",
                version_compatible=False,
                is_valid=False,
                num_frames=0,
                num_joints=0,
                duration_s=0.0,
                errors=[f"Episode file does not exist: {p}"],
            )

        data = dict(np.load(p, allow_pickle=False))
        schema_ver = str(data["schema_version"]) if "schema_version" in data else "1.0"
        ep_id = str(data["episode_id"]) if "episode_id" in data else p.stem

        errors: list[str] = []
        warnings: list[str] = []
        missing_signals: list[str] = []
        dim_mismatches: list[str] = []

        version_ok = schema_ver in SUPPORTED_SCHEMA_VERSIONS
        if not version_ok:
            errors.append(
                f"Incompatible schema_version '{schema_ver}'. Supported versions: {sorted(SUPPORTED_SCHEMA_VERSIONS)}"
            )

        if "timestamps" not in data or "q_actual" not in data or "joint_names" not in data:
            for req in ("timestamps", "q_actual", "joint_names"):
                if req not in data:
                    missing_signals.append(req)
            errors.append(f"Missing core arrays: {missing_signals}")
            return ValidationReport(
                episode_path=str(p),
                episode_id=ep_id,
                schema_version=schema_ver,
                version_compatible=version_ok,
                is_valid=False,
                num_frames=0,
                num_joints=0,
                duration_s=0.0,
                errors=errors,
                missing_signals=missing_signals,
            )

        ts = np.asarray(data["timestamps"], dtype=np.float64)
        q_act = np.asarray(data["q_actual"], dtype=np.float64)
        j_names = [str(x) for x in data["joint_names"]]
        n_frames = int(len(ts))
        n_joints = int(len(j_names))

        if n_frames == 0:
            errors.append("Incomplete episode: num_frames == 0")

        # Check joint ordering consistency
        if self.expected_joint_names is not None and j_names != self.expected_joint_names:
            errors.append(
                f"Inconsistent joint ordering: got {len(j_names)} joints, expected {len(self.expected_joint_names)} matching canonical order"
            )

        # Coordinate convention check
        if schema_ver == "2.0":
            coord_conv = str(data.get("coordinate_convention", ""))
            if "MediaPipe" not in coord_conv or "MuJoCo" not in coord_conv:
                errors.append(f"Invalid or missing coordinate_convention metadata: '{coord_conv}'")

        # Check required signals & dimensions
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
            errors.append(f"Missing required schema v{schema_ver} signals: {missing_signals}")
        if dim_mismatches:
            errors.append(f"Signal dimension mismatches: {dim_mismatches}")

        # Timestamp monotonicity, duplicates, and dropped frame intervals
        monotonic = True
        dup_ts = 0
        dropped_intervals = 0
        duration_s = 0.0
        if n_frames >= 2:
            if not np.all(np.isfinite(ts)):
                errors.append("Timestamps contain non-finite (NaN/Inf) values")
                monotonic = False
            else:
                dts = np.diff(ts)
                duration_s = float(max(0.0, ts[-1] - ts[0]))
                if np.any(dts < -1e-9):
                    monotonic = False
                    errors.append(f"Non-monotonic timestamps detected (min dt = {float(np.min(dts)):.6f}s)")
                dup_ts = int(np.sum(np.abs(dts) <= 1e-9))
                if dup_ts > 0:
                    errors.append(f"Duplicate timestamps detected: {dup_ts} zero-dt intervals")
                dropped_intervals = int(np.sum(dts > self.dropped_frame_dt_threshold_s))
                if dropped_intervals > 0:
                    warnings.append(
                        f"Detected {dropped_intervals} frame intervals > {self.dropped_frame_dt_threshold_s * 1000.0:.0f}ms"
                    )

        # Non-finite checks on robot joint & control arrays (must ALWAYS be finite)
        joint_check_keys = [
            k for k in ("q_target", "q_ref", "q_filtered", "v_ref", "a_ref", "q_ctrl_cmd", "q_actual", "q_dot_actual")
            if k in data
        ]
        non_finite_joints = 0
        for k in joint_check_keys:
            arr = np.asarray(data[k], dtype=np.float64)
            bad = int(np.sum(~np.isfinite(arr)))
            if bad > 0:
                non_finite_joints += bad
                errors.append(f"Signal '{k}' contains {bad} non-finite (NaN/Inf) entries")

        # Non-finite check on human_pose_3d during frames marked sample_valid=True and occlusion_flag=False
        non_finite_unmasked_pose = 0
        if "human_pose_3d" in data and n_frames > 0 and data["human_pose_3d"].shape[0] == n_frames:
            p3d = np.asarray(data["human_pose_3d"], dtype=np.float64)
            occ = np.asarray(data.get("occlusion_flag", np.zeros(n_frames, dtype=bool)), dtype=bool)
            s_val = np.asarray(data.get("sample_valid", np.ones(n_frames, dtype=bool)), dtype=bool)
            for i in range(n_frames):
                if (s_val[i] and not occ[i]) and not np.all(np.isfinite(p3d[i])):
                    non_finite_unmasked_pose += 1
            if non_finite_unmasked_pose > 0:
                errors.append(
                    f"human_pose_3d contains non-finite landmarks on {non_finite_unmasked_pose} frames marked valid/unoccluded"
                )

        # Confidence bounds check [0.0, 1.0]
        invalid_conf_count = 0
        for ck in ("pose_confidence", "pose_visibility", "joint_confidence", "hand_scores"):
            if ck in data:
                carr = np.asarray(data[ck], dtype=np.float64)
                bad_c = int(np.sum((~np.isfinite(carr)) | (carr < -1e-5) | (carr > 1.0 + 1e-5)))
                if bad_c > 0:
                    invalid_conf_count += bad_c
                    errors.append(f"Confidence signal '{ck}' has {bad_c} values outside [0.0, 1.0]")

        # Abnormal velocity & acceleration check
        abnormal_vel = 0
        abnormal_acc = 0
        if n_frames >= 3 and q_act.ndim == 2 and q_act.shape[0] == n_frames and monotonic and dup_ts == 0:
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

        return ValidationReport(
            episode_path=str(p),
            episode_id=ep_id,
            schema_version=schema_ver,
            version_compatible=version_ok,
            is_valid=len(errors) == 0,
            num_frames=n_frames,
            num_joints=n_joints,
            duration_s=duration_s,
            errors=errors,
            warnings=warnings,
            missing_signals=missing_signals,
            dimension_mismatches=dim_mismatches,
            non_finite_joint_count=non_finite_joints,
            non_finite_unmasked_pose_count=non_finite_unmasked_pose,
            timestamps_monotonic=monotonic,
            duplicate_timestamp_count=dup_ts,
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

        # 1. Repair duplicate or non-monotonic timestamps on the copy
        if "timestamps" in data and len(data["timestamps"]) >= 2:
            ts = data["timestamps"].astype(np.float64)
            for i in range(1, len(ts)):
                if not np.isfinite(ts[i]) or ts[i] <= ts[i - 1]:
                    old_v = ts[i]
                    ts[i] = ts[i - 1] + (1.0 / 30.0)
                    notes.append(f"frame {i}: repaired non-monotonic timestamp {old_v} -> {ts[i]:.4f}s")
            data["timestamps"] = ts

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

    Computes 5 explainable sub-scores in [0, 100]:
      1. `perception_confidence_score` (weight 0.20)
      2. `completeness_score` (weight 0.25)
      3. `tracking_accuracy_score` (weight 0.25)
      4. `smoothness_score` (weight 0.15)
      5. `safety_consistency_score` (weight 0.15)

    Critical failures (validation error, < min_frames, valid_sample_ratio < review threshold,
    non-finite joint values, or abnormal velocity spike > 20% of episode) immediately classify the
    episode as `"rejected"`, ensuring the composite score NEVER hides a critical failure.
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

        if not val.is_valid:
            critical_failures.extend(val.errors)

        if val.num_frames < th.min_frames:
            critical_failures.append(f"Frame count {val.num_frames} < minimum required {th.min_frames}")
        if val.duration_s < th.min_duration_s and val.num_frames >= 2:
            critical_failures.append(f"Duration {val.duration_s:.3f}s < minimum required {th.min_duration_s:.3f}s")

        if val.num_frames == 0 or not p.exists():
            return QualityAssessment(
                classification="rejected",
                overall_score=0.0,
                perception_confidence_score=0.0,
                completeness_score=0.0,
                tracking_accuracy_score=0.0,
                smoothness_score=0.0,
                safety_consistency_score=0.0,
                critical_failures=critical_failures or ["Empty or missing episode"],
            )

        d = dict(np.load(p, allow_pickle=False))
        n = val.num_frames

        # 1. Perception confidence score
        conf_arr = np.asarray(d.get("pose_confidence", d.get("pose_visibility", np.ones((n, 33)))), dtype=np.float64)
        mean_conf = float(np.nanmean(conf_arr)) if conf_arr.size > 0 else 0.0
        conf_score = float(np.clip((mean_conf / max(th.min_mean_confidence_accept, 1e-6)) * 85.0 + 15.0 * max(0.0, (mean_conf - th.min_mean_confidence_accept) / (1.0 - th.min_mean_confidence_accept + 1e-6)), 0.0, 100.0))
        if mean_conf < th.min_mean_confidence_review:
            critical_failures.append(f"Mean perception confidence {mean_conf:.3f} < reject floor {th.min_mean_confidence_review:.3f}")
        elif mean_conf < th.min_mean_confidence_accept:
            review_reasons.append(f"Mean perception confidence {mean_conf:.3f} < accept threshold {th.min_mean_confidence_accept:.3f}")

        # 2. Completeness score (valid samples & dropped frames)
        sample_valid = np.asarray(d.get("sample_valid", np.ones(n, dtype=bool)), dtype=bool)
        valid_ratio = float(np.mean(sample_valid))
        drop_ratio = float(val.dropped_frame_intervals / max(n - 1, 1))
        completeness_score = float(np.clip(100.0 * valid_ratio - 40.0 * drop_ratio, 0.0, 100.0))
        if valid_ratio < th.min_valid_sample_ratio_review:
            critical_failures.append(f"Valid sample ratio {valid_ratio:.2f} < reject floor {th.min_valid_sample_ratio_review:.2f}")
        elif valid_ratio < th.min_valid_sample_ratio_accept:
            review_reasons.append(f"Valid sample ratio {valid_ratio:.2f} < accept threshold {th.min_valid_sample_ratio_accept:.2f}")
        if drop_ratio > th.max_dropped_frame_ratio_accept:
            review_reasons.append(f"Dropped frame interval ratio {drop_ratio:.2f} > {th.max_dropped_frame_ratio_accept:.2f}")

        # 3. Tracking accuracy score (Frame-wise mean Ref->Actual RMSE & IK position error)
        q_act = np.asarray(d["q_actual"], dtype=np.float64)
        q_ref = np.asarray(d.get("q_ref", d.get("q_filtered", d["q_target"])), dtype=np.float64)
        track_rmse = float(np.mean(np.sqrt(np.mean((q_ref - q_act) ** 2, axis=1))))
        ik_err = float(np.mean(np.asarray(d.get("ik_error_m", np.zeros(n)), dtype=np.float64)))
        track_score = float(np.clip(100.0 * (1.0 - 0.5 * (track_rmse / th.max_tracking_rmse_review_rad) - 0.5 * (ik_err / th.max_ik_error_review_m)), 0.0, 100.0))
        if track_rmse > th.max_tracking_rmse_review_rad:
            critical_failures.append(f"Tracking RMSE {track_rmse:.4f} rad > reject ceiling {th.max_tracking_rmse_review_rad:.4f} rad")
        elif track_rmse > th.max_tracking_rmse_accept_rad:
            review_reasons.append(f"Tracking RMSE {track_rmse:.4f} rad > accept threshold {th.max_tracking_rmse_accept_rad:.4f} rad")
        if ik_err > th.max_ik_error_review_m:
            critical_failures.append(f"Mean IK error {ik_err:.4f} m > reject ceiling {th.max_ik_error_review_m:.4f} m")
        elif ik_err > th.max_ik_error_accept_m:
            review_reasons.append(f"Mean IK error {ik_err:.4f} m > accept threshold {th.max_ik_error_accept_m:.4f} m")

        # 4. Motion smoothness score (joint jerk)
        ts = np.asarray(d["timestamps"], dtype=np.float64)
        mean_jerk = 0.0
        if n >= 4 and val.timestamps_monotonic and val.duplicate_timestamp_count == 0:
            dts = np.maximum(np.diff(ts), 1e-4)[:, None]
            vel = np.diff(q_act, axis=0) / dts
            acc = np.diff(vel, axis=0) / dts[1:]
            jerk = np.diff(acc, axis=0) / dts[2:]
            mean_jerk = float(np.mean(np.abs(jerk)))
        smooth_score = float(np.clip(100.0 * (1.0 - mean_jerk / (th.max_mean_jerk_review_rad_s3 * 1.25)), 0.0, 100.0))
        if mean_jerk > th.max_mean_jerk_review_rad_s3:
            review_reasons.append(f"Mean joint jerk {mean_jerk:.1f} rad/s^3 > {th.max_mean_jerk_review_rad_s3:.1f} rad/s^3")

        # 5. Safety & signal consistency score (rejected targets, saturation, abnormal vel/acc)
        rej_events = np.asarray(d.get("rejected_target_event", np.zeros(n, dtype=bool)), dtype=bool)
        rej_ratio = float(np.mean(rej_events))
        sat_arr = np.asarray(d.get("controller_saturation_ratio", np.zeros(n)), dtype=np.float64)
        mean_sat = float(np.mean(sat_arr))
        abn_ratio = float((val.abnormal_velocity_steps + val.abnormal_acceleration_steps) / max(n, 1))
        safety_score = float(np.clip(100.0 * (1.0 - 1.5 * rej_ratio - 1.2 * mean_sat - 2.0 * abn_ratio), 0.0, 100.0))

        if rej_ratio > th.max_rejected_target_ratio_review:
            critical_failures.append(f"Rejected target ratio {rej_ratio:.2f} > reject ceiling {th.max_rejected_target_ratio_review:.2f}")
        elif rej_ratio > th.max_rejected_target_ratio_accept:
            review_reasons.append(f"Rejected target ratio {rej_ratio:.2f} > accept threshold {th.max_rejected_target_ratio_accept:.2f}")
        if val.abnormal_velocity_steps > max(2, int(0.20 * n)):
            critical_failures.append(f"Abnormal velocity steps ({val.abnormal_velocity_steps}) exceed safety limit")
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

        if len(critical_failures) > 0:
            classification = "rejected"
        elif len(review_reasons) > 0 or overall < 75.0:
            classification = "review_required"
        else:
            classification = "accepted"

        return QualityAssessment(
            classification=classification,
            overall_score=round(float(overall), 2),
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
                "tracking_rmse_rad": round(track_rmse, 5),
                "mean_ik_error_m": round(ik_err, 5),
                "mean_joint_jerk_rad_s3": round(mean_jerk, 2),
                "rejected_target_ratio": round(rej_ratio, 4),
                "mean_saturation_ratio": round(mean_sat, 4),
            },
        )


class DemonstrationDatasetManager:
    """Phase-6 & Phase-8 Multi-Episode Dataset Organizer, Manifest Builder, and Curated Exporter.

    Directory Layout:
      <dataset_root>/
        manifest.json
        episodes/
          <episode_id>.npz
          <episode_id>.meta.json

    Guarantees:
      - Never accidentally overwrites an existing episode unless `allow_overwrite=True`.
      - Validates and quality-scores every registered episode.
      - Maintains an atomic, deterministic `manifest.json` with aggregate dataset statistics.
      - Exports only validated, `"accepted"` episodes into a clean, reproducible export bundle (`export_accepted_dataset`).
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
        """Saves or imports an episode into `<dataset_root>/episodes/`, validates it, scores quality, and updates `manifest.json`."""
        from imitation.metrics import TrajectoryRecorder

        if isinstance(recorder_or_npz, TrajectoryRecorder):
            rec = recorder_or_npz
            ep_id = episode_id or rec.episode_id
            target_npz = self.episodes_dir / f"{ep_id}.npz"
            if target_npz.exists() and not allow_overwrite:
                raise FileExistsError(f"Episode '{ep_id}' already exists at {target_npz}. Refusing to overwrite.")
            rec.episode_id = ep_id
            rec.save(target_npz, allow_overwrite=allow_overwrite)
        else:
            src_path = Path(str(recorder_or_npz))
            if not src_path.exists():
                raise FileNotFoundError(f"Source episode NPZ not found: {src_path}")
            d_tmp = np.load(src_path, allow_pickle=False)
            ep_id = episode_id or (str(d_tmp["episode_id"]) if "episode_id" in d_tmp else src_path.stem)
            target_npz = self.episodes_dir / f"{ep_id}.npz"
            if target_npz.exists() and not allow_overwrite and src_path.resolve() != target_npz.resolve():
                raise FileExistsError(f"Episode '{ep_id}' already exists at {target_npz}. Refusing to overwrite.")
            if src_path.resolve() != target_npz.resolve():
                shutil.copy2(src_path, target_npz)

        val_rep = self.validator.validate(target_npz)
        qual_rep = self.assessor.assess(target_npz, validation_report=val_rep)

        d = np.load(target_npz, allow_pickle=False)
        ts = np.asarray(d["timestamps"], dtype=np.float64) if "timestamps" in d else np.array([], dtype=np.float64)
        j_names = [str(x) for x in d["joint_names"]] if "joint_names" in d else []
        meta = EpisodeMetadata(
            episode_id=ep_id,
            schema_version=val_rep.schema_version,
            recording_status=str(d.get("recording_status", "saved")),
            task_label=str(d.get("task_label", "free_imitation")),
            recording_conditions=str(d.get("recording_conditions", d.get("camera_metadata", "monocular_rgb_640x480"))),
            coordinate_convention=str(d.get("coordinate_convention", COORDINATE_CONVENTION_SPEC)),
            created_at_utc=str(d.get("created_at_utc", datetime.now(timezone.utc).isoformat())),
            start_timestamp_s=float(ts[0]) if len(ts) > 0 else 0.0,
            end_timestamp_s=float(ts[-1]) if len(ts) > 0 else 0.0,
            duration_s=val_rep.duration_s,
            frame_count=val_rep.num_frames,
            paused_segments_count=int(d.get("paused_segments_count", 0)),
            num_joints=val_rep.num_joints,
            joint_names=j_names,
            npz_filename=target_npz.name,
            sha256_checksum=compute_file_sha256(target_npz),
            validation=asdict(val_rep),
            quality=asdict(qual_rep),
        )

        meta_path = self.episodes_dir / f"{ep_id}.meta.json"
        meta_path.write_text(json.dumps(asdict(meta), indent=2), encoding="utf-8")
        self.rebuild_manifest()
        return meta

    def rebuild_manifest(self) -> dict[str, object]:
        """Scans all `*.meta.json` sidecars in `episodes/`, computes dataset statistics, and writes `manifest.json`."""
        meta_files = sorted(self.episodes_dir.glob("*.meta.json"))
        episodes: list[dict[str, object]] = []
        for mf in meta_files:
            episodes.append(json.loads(mf.read_text(encoding="utf-8")))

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
    ) -> dict[str, object]:
        """Phase-8 Reproducible Export of Curated Episodes to a clean directory + consolidated ML-ready NPZ & JSON manifest."""
        out_root = Path(export_dir)
        out_eps_dir = out_root / "episodes"
        out_eps_dir.mkdir(parents=True, exist_ok=True)

        manifest = self.rebuild_manifest()
        allowed_classes = {"accepted", "review_required"} if include_review_required else {"accepted"}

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
            if not ep["validation"]["is_valid"]:
                continue
            if ep["quality"]["classification"] not in allowed_classes:
                continue

            src_npz = self.episodes_dir / ep["npz_filename"]
            dst_npz = out_eps_dir / ep["npz_filename"]
            shutil.copy2(src_npz, dst_npz)

            src_meta = self.episodes_dir / f"{ep['episode_id']}.meta.json"
            if src_meta.exists():
                shutil.copy2(src_meta, out_eps_dir / src_meta.name)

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
            all_pose_conf.append(np.asarray(d.get("pose_confidence", d.get("pose_visibility", np.ones((n, 33)))), dtype=np.float32))

            episode_boundaries.append((cursor, cursor + n))
            cursor += n
            exported_episodes.append(ep)

        consolidated_npz_path = out_root / "consolidated_dataset.npz"
        n_j = len(joint_names_list) if joint_names_list else 39
        np.savez_compressed(
            consolidated_npz_path,
            schema_version=np.array(DATASET_SCHEMA_VERSION),
            coordinate_convention=np.array(COORDINATE_CONVENTION_SPEC),
            joint_names=np.array(joint_names_list),
            episode_ids=np.array([ep["episode_id"] for ep in exported_episodes]),
            episode_boundaries=np.array(episode_boundaries, dtype=np.int32) if episode_boundaries else np.empty((0, 2), dtype=np.int32),
            timestamps=np.concatenate(all_timestamps) if all_timestamps else np.empty((0,), dtype=np.float64),
            human_pose_3d=np.concatenate(all_pose_3d) if all_pose_3d else np.empty((0, 33, 3), dtype=np.float32),
            pose_confidence=np.concatenate(all_pose_conf) if all_pose_conf else np.empty((0, 33), dtype=np.float32),
            q_target=np.concatenate(all_q_target) if all_q_target else np.empty((0, n_j), dtype=np.float32),
            q_ref=np.concatenate(all_q_ref) if all_q_ref else np.empty((0, n_j), dtype=np.float32),
            v_ref=np.concatenate(all_v_ref) if all_v_ref else np.empty((0, n_j), dtype=np.float32),
            q_actual=np.concatenate(all_q_actual) if all_q_actual else np.empty((0, n_j), dtype=np.float32),
            q_dot_actual=np.concatenate(all_q_dot_actual) if all_q_dot_actual else np.empty((0, n_j), dtype=np.float32),
        )

        export_manifest = {
            "dataset_schema_version": DATASET_SCHEMA_VERSION,
            "coordinate_convention": COORDINATE_CONVENTION_SPEC,
            "exported_episodes_count": len(exported_episodes),
            "exported_frames_count": cursor,
            "consolidated_npz": consolidated_npz_path.name,
            "consolidated_sha256": compute_file_sha256(consolidated_npz_path),
            "episodes": exported_episodes,
        }
        export_manifest_path = out_root / "export_manifest.json"
        export_manifest_path.write_text(json.dumps(export_manifest, indent=2), encoding="utf-8")
        return export_manifest
