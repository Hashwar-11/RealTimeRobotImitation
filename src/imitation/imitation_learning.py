"""Behavior Cloning v1 — First Learned Humanoid Imitation Policy Pipeline.

Provides a minimal, scientifically honest, reproducible supervised Behavior Cloning (BC v1)
pipeline that integrates directly with Schema v2.0 datasets, `AdaptiveTrajectoryGenerator`,
`SafetySupervisor`, `JointPDController`, and `UnitreeG1Simulator`:

1. Learning Problem Formulation (Zero Target Leakage):
   - Observation vector `x_t` (84 dims, strictly human-perception-only):
       * Shoulder-centered, torso-scale-normalized 3D upper-body landmarks (13 * 3 = 39 dims)
       * Upper-body landmark confidence scores in [0, 1] (13 dims)
       * Left & right hand 5-finger tip-to-wrist vectors in palm scale (5 * 3 * 2 = 30 dims, masked to 0 when absent)
       * Explicit binary hand-presence mask `[left_present, right_present]` (2 dims)
     NOTE: `prev_q` is intentionally excluded from `x_t` so the policy cannot collapse into an
     autoregressive identity map (`q_hat_t ~= q_{t-1}`) and is free of closed-loop autoregressive drift.
   - Prediction target `y_t` (39 dims):
       * Smooth, kinematically feasible reference joint positions `q_ref[t]` (or `q_filtered[t]`) in radians,
         matching canonical 39-DoF Unitree G1 + Revo 5-Finger joint ordering.
   - Temporal alignment:
       * Contemporaneous frame-level mapping `x_t -> y_t` on valid frames (`sample_valid[t] == True`),
         feeding `q_hat_t` at runtime into `AdaptiveTrajectoryGenerator.step()` -> `JointPDController.step()`
         -> `UnitreeG1Simulator.apply_controlled_joints()` so all safety constraints remain enforced.

2. Model & Training (`BCTrainingConfig`, `BehavioralCloningPolicy`, `train_bc_v1_model`):
   - Configurable multi-layer ReLU MLP (default `hidden_dims=(128, 64)`) + linear skip connection,
     trained with mini-batch Adam + L2 weight decay on train-split z-score normalized inputs and targets.
   - Episode-level train/val/test splitting via `generate_leakage_free_splits` (zero frame-level leakage).
   - Validation-loss checkpoint selection and patience-based early stopping.
   - Saves checkpoint `.npz` (weights + train-split normalization stats + joint limits), config JSON, and history JSON.

3. Offline Held-Out Evaluation & Closed-Loop MuJoCo Simulation Rollout:
   - Offline metrics: MAE, RMSE, median error, P50/P90/P95/P99 percentiles, per-joint MAE/RMSE, per-episode
     breakdown, and stationary vs. active motion segment evaluation.
   - Closed-loop MuJoCo simulation rollout: executes predicted targets through `AdaptiveTrajectoryGenerator`,
     `SafetySupervisor`, `JointPDController`, and `UnitreeG1Simulator`, measuring actual simulated tracking
     RMSE (`q_sim` vs `q_ref_demo` and `q_sim` vs `q_actual_demo`), joint-limit/velocity/acceleration violations,
     actuator saturation, and `NaN/Inf` output fallbacks.
"""

from __future__ import annotations

from dataclasses import asdict, dataclass, field
from datetime import datetime, timezone
import json
import math
from pathlib import Path
import cv2
import numpy as np

from imitation.analytics import (
    EpisodeSummaryRecord,
    ReadinessThresholds,
    _compute_trajectory_content_sha256,
    _detect_duplicates_and_near_duplicates,
    _discover_episode_files,
    generate_leakage_free_splits,
)
from imitation.controller import JointPDController
from imitation.dataset import (
    DemonstrationQualityAssessor,
    EpisodeValidator,
    compute_file_sha256,
)
from imitation.retargeting import UnitreeG1Retargeter
from imitation.sim import UnitreeG1Simulator
from imitation.trajectory import AdaptiveTrajectoryGenerator


UPPER_BODY_INDICES: tuple[int, ...] = (0, 11, 12, 13, 14, 15, 16, 17, 18, 19, 20, 23, 24)
FINGER_TIP_INDICES: tuple[int, ...] = (4, 8, 12, 16, 20)
BC_OBSERVATION_DIM: int = 84


def build_bc_observation_vector(
    pose_3d: np.ndarray,
    pose_conf: np.ndarray | None = None,
    left_hand_3d: np.ndarray | None = None,
    right_hand_3d: np.ndarray | None = None,
    hand_scores: np.ndarray | None = None,
) -> np.ndarray:
    """Constructs an 84-D human-perception-only observation vector `x_t` with explicit mask-aware missing-data handling.

    Components (84 dims total):
      - `[0:39]`  : 13 upper-body 3D landmarks centered at shoulder midpoint and scaled by torso length.
                    Landmarks with confidence < 0.05 or non-finite values are masked to 0.0.
      - `[39:52]` : 13 upper-body confidence scores in `[0.0, 1.0]`.
      - `[52:67]` : Left-hand 5 fingertip-to-wrist 3D vectors scaled by palm size `0.15 m` (0.0 when left hand absent).
      - `[67:82]` : Right-hand 5 fingertip-to-wrist 3D vectors scaled by palm size `0.15 m` (0.0 when right hand absent).
      - `[82:84]` : Binary hand validity mask `[left_hand_valid, right_hand_valid]` in `{0.0, 1.0}`.
    """
    p_raw = np.asarray(pose_3d, dtype=np.float64)
    if p_raw.shape != (33, 3):
        p_raw = np.zeros((33, 3), dtype=np.float64)

    if pose_conf is not None and len(pose_conf) >= 25:
        c_raw = np.asarray(pose_conf, dtype=np.float64)
        c_raw = np.where(np.isfinite(c_raw), np.clip(c_raw, 0.0, 1.0), 0.0)
        vis_feat = c_raw[list(UPPER_BODY_INDICES)]
    else:
        vis_feat = np.ones(len(UPPER_BODY_INDICES), dtype=np.float64)

    p_clean = np.where(np.isfinite(p_raw), p_raw, 0.0)
    sh_center = 0.5 * (p_clean[11] + p_clean[12])
    hip_center = 0.5 * (p_clean[23] + p_clean[24])
    scale = max(float(np.linalg.norm(sh_center - hip_center)), 0.22)

    ub_pts = (p_clean[list(UPPER_BODY_INDICES)] - sh_center) / scale
    # Mask low-confidence or unmeasured landmarks to zero so missing observations do not inject garbage
    for idx_k in range(len(UPPER_BODY_INDICES)):
        pt_finite = bool(np.all(np.isfinite(p_raw[UPPER_BODY_INDICES[idx_k]])))
        if not pt_finite or vis_feat[idx_k] < 0.05:
            ub_pts[idx_k] = 0.0
            vis_feat[idx_k] = 0.0
    body_rel = ub_pts.reshape(-1)

    lh_score_ok = True if hand_scores is None else bool(np.isfinite(hand_scores[0]) and hand_scores[0] > 0.10)
    rh_score_ok = True if hand_scores is None else bool(np.isfinite(hand_scores[1]) and hand_scores[1] > 0.10)

    if (
        lh_score_ok
        and left_hand_3d is not None
        and left_hand_3d.shape == (21, 3)
        and np.all(np.isfinite(left_hand_3d))
    ):
        lh_tips = ((left_hand_3d[list(FINGER_TIP_INDICES)] - left_hand_3d[0]) / 0.15).reshape(-1).astype(np.float64)
        lh_valid = 1.0
    else:
        lh_tips = np.zeros(15, dtype=np.float64)
        lh_valid = 0.0

    if (
        rh_score_ok
        and right_hand_3d is not None
        and right_hand_3d.shape == (21, 3)
        and np.all(np.isfinite(right_hand_3d))
    ):
        rh_tips = ((right_hand_3d[list(FINGER_TIP_INDICES)] - right_hand_3d[0]) / 0.15).reshape(-1).astype(np.float64)
        rh_valid = 1.0
    else:
        rh_tips = np.zeros(15, dtype=np.float64)
        rh_valid = 0.0

    hand_mask = np.array([lh_valid, rh_valid], dtype=np.float64)
    obs = np.concatenate([body_rel, vis_feat, lh_tips, rh_tips, hand_mask])
    return np.nan_to_num(obs, nan=0.0, posinf=0.0, neginf=0.0)


def build_bc_state_vector(
    pose_3d: np.ndarray,
    pose_vis: np.ndarray | None = None,
    left_hand_3d: np.ndarray | None = None,
    right_hand_3d: np.ndarray | None = None,
    prev_q: np.ndarray | None = None,
) -> np.ndarray:
    """Backward-compatible wrapper returning the 84-D leakage-free human observation vector."""
    _ = prev_q  # Intentionally unused to prevent autoregressive target leakage
    return build_bc_observation_vector(pose_3d, pose_vis, left_hand_3d, right_hand_3d)


@dataclass
class BCTrainingConfig:
    """Hyperparameters and configuration for Behavior Cloning v1."""

    hidden_dims: tuple[int, ...] = (128, 64)
    learning_rate: float = 3e-3
    weight_decay: float = 1e-3
    batch_size: int = 32
    max_epochs: int = 120
    patience: int = 25
    l2_ridge_init: float = 0.25
    seed: int = 42
    train_ratio: float = 0.70
    val_ratio: float = 0.15
    test_ratio: float = 0.15
    include_review_required: bool = True
    target_signal: str = "q_ref"


@dataclass
class BCTrainingHistory:
    """Logged per-epoch training and validation loss curves and best-checkpoint metadata."""

    epochs_completed: int
    best_epoch: int
    best_val_loss_norm_mse: float
    best_val_rmse_rad: float
    stopped_early: bool
    split_mode: str  # "episode_level_3way" or "single_episode_train_only_no_holdout"
    train_losses_norm_mse: list[float] = field(default_factory=list)
    val_losses_norm_mse: list[float] = field(default_factory=list)
    train_rmses_rad: list[float] = field(default_factory=list)
    val_rmses_rad: list[float] = field(default_factory=list)


@dataclass
class BCOfflineMetrics:
    """Phase-4 Offline Held-Out Regression Metrics in Radians."""

    partition_name: str  # "test", "val", or "train" (explicitly labeled!)
    is_held_out: bool
    num_episodes: int
    num_samples: int
    mae_rad: float
    rmse_rad: float
    mean_error_rad: float
    median_ae_rad: float
    p50_ae_rad: float
    p90_ae_rad: float
    p95_ae_rad: float
    p99_ae_rad: float
    max_ae_rad: float
    stationary_segment_rmse_rad: float
    active_motion_segment_rmse_rad: float
    per_joint_mae_rad: dict[str, float] = field(default_factory=dict)
    per_joint_rmse_rad: dict[str, float] = field(default_factory=dict)
    per_episode_rmse_rad: dict[str, float] = field(default_factory=dict)
    per_episode_mae_rad: dict[str, float] = field(default_factory=dict)


@dataclass
class BCSimulationRolloutMetrics:
    """Phase-5 Closed-Loop MuJoCo Simulation Rollout Evaluation Metrics."""

    episode_id: str
    partition_name: str
    is_held_out: bool
    num_frames: int
    offline_pred_vs_ref_rmse_rad: float
    sim_actual_vs_demo_ref_rmse_rad: float
    sim_actual_vs_demo_actual_rmse_rad: float
    sim_actual_vs_policy_pred_rmse_rad: float
    sim_peak_error_rad: float
    sim_mean_jerk_rad_s3: float
    position_limit_violations: int
    velocity_limit_violations: int
    acceleration_limit_violations: int
    actuator_saturation_ratio: float
    policy_nan_fallback_count: int
    replan_count: int
    rejected_target_count: int
    rollout_succeeded: bool


@dataclass
class BCExperimentReport:
    """Phase-6 Complete Behavior Cloning v1 Experiment Report."""

    generated_at_utc: str
    dataset_source: str
    config: BCTrainingConfig
    split_mode: str
    train_episode_ids: list[str]
    val_episode_ids: list[str]
    test_episode_ids: list[str]
    train_samples: int
    val_samples: int
    test_samples: int
    training_history: BCTrainingHistory
    train_metrics: BCOfflineMetrics
    val_metrics: BCOfflineMetrics | None
    test_metrics: BCOfflineMetrics | None
    simulation_rollouts: list[BCSimulationRolloutMetrics]
    warnings_and_limitations: list[str] = field(default_factory=list)


@dataclass
class BehavioralCloningPolicy:
    """Configurable Multi-Layer ReLU MLP + Linear Skip Behavior Cloning Policy with Input & Output Normalization."""

    weights: list[np.ndarray]  # [W_0, W_1, ..., W_L]
    biases: list[np.ndarray]  # [b_0, b_1, ..., b_L]
    W_lin: np.ndarray  # (D_in, D_out) linear residual skip weights in normalized space
    x_mean: np.ndarray  # (D_in,)
    x_std: np.ndarray  # (D_in,)
    y_mean: np.ndarray  # (D_out,)
    y_std: np.ndarray  # (D_out,)
    lower_limits: np.ndarray  # (D_out,)
    upper_limits: np.ndarray  # (D_out,)
    joint_names: list[str] = field(default_factory=list)

    def normalize_x(self, x: np.ndarray) -> np.ndarray:
        x_arr = np.asarray(x, dtype=np.float64)
        return np.clip((x_arr - self.x_mean) / np.maximum(self.x_std, 1e-5), -10.0, 10.0)

    def normalize_y(self, y: np.ndarray) -> np.ndarray:
        y_arr = np.asarray(y, dtype=np.float64)
        return (y_arr - self.y_mean) / np.maximum(self.y_std, 1e-5)

    def denormalize_y(self, y_norm: np.ndarray) -> np.ndarray:
        y_arr = np.asarray(y_norm, dtype=np.float64)
        return y_arr * np.maximum(self.y_std, 1e-5) + self.y_mean

    def forward_normalized(self, x_norm: np.ndarray) -> np.ndarray:
        """Forward pass in normalized target space: `y_norm_hat = x_norm @ W_lin + MLP(x_norm)`."""
        h = x_norm
        n_layers = len(self.weights)
        for i in range(n_layers - 1):
            h = np.maximum(0.0, h @ self.weights[i] + self.biases[i])
        mlp_out = h @ self.weights[-1] + self.biases[-1]
        return (x_norm @ self.W_lin) + mlp_out

    def predict_from_vector(
        self,
        x: np.ndarray,
        *,
        fallback_q: np.ndarray | None = None,
    ) -> tuple[np.ndarray, bool]:
        """Predicts joint targets in radians from an 84-D observation vector (or batch `(N, 84)`).

        Returns `(q_pred_clipped, had_nan_fallback)`.
        """
        x_arr = np.asarray(x, dtype=np.float64)
        single = x_arr.ndim == 1
        if single:
            x_arr = x_arr[None, :]

        had_fallback = False
        if not np.all(np.isfinite(x_arr)):
            x_arr = np.nan_to_num(x_arr, nan=0.0, posinf=0.0, neginf=0.0)

        x_norm = self.normalize_x(x_arr)
        y_norm = self.forward_normalized(x_norm)
        y_pred = self.denormalize_y(y_norm)

        if not np.all(np.isfinite(y_pred)):
            had_fallback = True
            fb = 0.5 * (self.lower_limits + self.upper_limits) if fallback_q is None else np.asarray(fallback_q, dtype=np.float64)
            y_pred = np.where(np.isfinite(y_pred), y_pred, fb)

        y_clipped = np.clip(y_pred, self.lower_limits, self.upper_limits)
        return (y_clipped[0] if single else y_clipped), had_fallback

    def predict(
        self,
        pose_3d: np.ndarray,
        pose_vis: np.ndarray | None = None,
        left_hand_3d: np.ndarray | None = None,
        right_hand_3d: np.ndarray | None = None,
        prev_q: np.ndarray | None = None,
    ) -> np.ndarray:
        """Predicts clipped 39-DoF target joint angles in radians from live or recorded perception landmarks."""
        obs = build_bc_observation_vector(pose_3d, pose_vis, left_hand_3d, right_hand_3d)
        q_pred, _ = self.predict_from_vector(obs, fallback_q=prev_q)
        return q_pred

    def save(self, path: str | Path) -> Path:
        out = Path(path)
        out.parent.mkdir(parents=True, exist_ok=True)
        payload: dict[str, np.ndarray] = {
            "num_layers": np.array(len(self.weights), dtype=np.int32),
            "W_lin": self.W_lin.astype(np.float32),
            "x_mean": self.x_mean.astype(np.float32),
            "x_std": self.x_std.astype(np.float32),
            "y_mean": self.y_mean.astype(np.float32),
            "y_std": self.y_std.astype(np.float32),
            "lower_limits": self.lower_limits.astype(np.float32),
            "upper_limits": self.upper_limits.astype(np.float32),
            "joint_names": np.array(self.joint_names),
        }
        for i, (w_mat, b_vec) in enumerate(zip(self.weights, self.biases)):
            payload[f"W_{i}"] = w_mat.astype(np.float32)
            payload[f"b_{i}"] = b_vec.astype(np.float32)
        np.savez_compressed(out, **payload)
        return out

    @classmethod
    def load(cls, path: str | Path) -> BehavioralCloningPolicy:
        d = np.load(Path(path), allow_pickle=False)
        if "num_layers" in d:
            n_layers = int(d["num_layers"])
            weights = [d[f"W_{i}"].astype(np.float64) for i in range(n_layers)]
            biases = [d[f"b_{i}"].astype(np.float64) for i in range(n_layers)]
            x_mean = d["x_mean"].astype(np.float64)
            x_std = d["x_std"].astype(np.float64)
            y_mean = d["y_mean"].astype(np.float64)
            y_std = d["y_std"].astype(np.float64)
            j_names = [str(x) for x in d["joint_names"]] if "joint_names" in d else []
        else:
            # Backward compatibility with legacy 2-layer checkpoint format
            weights = [d["W1"].astype(np.float64), d["W2"].astype(np.float64)]
            biases = [d["b1"].astype(np.float64), np.zeros(d["W2"].shape[1], dtype=np.float64)]
            x_mean = d["state_mean"].astype(np.float64)
            x_std = d["state_std"].astype(np.float64)
            y_mean = d["b_out"].astype(np.float64)
            y_std = np.ones_like(y_mean)
            j_names = []
        return cls(
            weights=weights,
            biases=biases,
            W_lin=d["W_lin"].astype(np.float64),
            x_mean=x_mean,
            x_std=x_std,
            y_mean=y_mean,
            y_std=y_std,
            lower_limits=d["lower_limits"].astype(np.float64),
            upper_limits=d["upper_limits"].astype(np.float64),
            joint_names=j_names,
        )


def extract_episode_xy(
    npz_path: str | Path,
    *,
    target_signal: str = "q_ref",
) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    """Extracts `(X, Y, timestamps)` from a single `.npz` episode restricted to `sample_valid == True` frames."""
    d = np.load(Path(npz_path), allow_pickle=False)
    poses = np.asarray(d["human_pose_3d"], dtype=np.float64)
    n_f = len(poses)

    if target_signal in d:
        y_all = np.asarray(d[target_signal], dtype=np.float64)
    elif "q_filtered" in d:
        y_all = np.asarray(d["q_filtered"], dtype=np.float64)
    else:
        y_all = np.asarray(d["q_actual"], dtype=np.float64)

    ts_all = np.asarray(d["timestamps"], dtype=np.float64)
    conf_all = (
        np.asarray(d["pose_confidence"], dtype=np.float64)
        if "pose_confidence" in d
        else (
            np.asarray(d["pose_visibility"], dtype=np.float64)
            if "pose_visibility" in d
            else np.ones((n_f, 33), dtype=np.float64)
        )
    )
    lh_all = (
        np.asarray(d["left_hand_3d"], dtype=np.float64)
        if "left_hand_3d" in d
        else np.full((n_f, 21, 3), np.nan, dtype=np.float64)
    )
    rh_all = (
        np.asarray(d["right_hand_3d"], dtype=np.float64)
        if "right_hand_3d" in d
        else np.full((n_f, 21, 3), np.nan, dtype=np.float64)
    )
    h_scores = (
        np.asarray(d["hand_scores"], dtype=np.float64)
        if "hand_scores" in d and d["hand_scores"].shape == (n_f, 2)
        else None
    )
    valid_mask = (
        np.asarray(d["sample_valid"], dtype=bool)
        if "sample_valid" in d
        else np.ones(n_f, dtype=bool)
    )

    x_rows: list[np.ndarray] = []
    y_rows: list[np.ndarray] = []
    t_rows: list[float] = []

    for t_idx in range(n_f):
        if not bool(valid_mask[t_idx]):
            continue
        if not np.all(np.isfinite(y_all[t_idx])):
            continue
        hs = None if h_scores is None else h_scores[t_idx]
        obs = build_bc_observation_vector(
            poses[t_idx],
            conf_all[t_idx],
            lh_all[t_idx],
            rh_all[t_idx],
            hs,
        )
        x_rows.append(obs)
        y_rows.append(y_all[t_idx])
        t_rows.append(float(ts_all[t_idx]))

    if not x_rows:
        return (
            np.empty((0, BC_OBSERVATION_DIM), dtype=np.float64),
            np.empty((0, y_all.shape[1] if y_all.ndim == 2 else 39), dtype=np.float64),
            np.empty((0,), dtype=np.float64),
        )
    return (
        np.stack(x_rows, axis=0),
        np.stack(y_rows, axis=0),
        np.array(t_rows, dtype=np.float64),
    )


def train_bc_v1_model(
    X_train: np.ndarray,
    Y_train: np.ndarray,
    *,
    X_val: np.ndarray | None = None,
    Y_val: np.ndarray | None = None,
    lower_limits: np.ndarray,
    upper_limits: np.ndarray,
    joint_names: list[str],
    config: BCTrainingConfig | None = None,
    split_mode: str = "episode_level_3way",
) -> tuple[BehavioralCloningPolicy, BCTrainingHistory]:
    """Trains a multi-layer ReLU MLP + Linear Skip Behavior Cloning model with Adam, validation checkpointing & early stopping."""
    cfg = config or BCTrainingConfig()
    if len(X_train) == 0 or len(Y_train) == 0:
        raise ValueError("Cannot train BehavioralCloningPolicy on empty X_train / Y_train.")

    n_train, d_in = X_train.shape
    d_out = Y_train.shape[1]
    lo = np.asarray(lower_limits, dtype=np.float64)
    hi = np.asarray(upper_limits, dtype=np.float64)

    # Compute normalization statistics strictly on the training split (zero test/val leakage!)
    x_mean = np.mean(X_train, axis=0)
    x_std = np.maximum(np.std(X_train, axis=0), 1e-3)
    y_mean = np.mean(Y_train, axis=0)
    y_std = np.maximum(np.std(Y_train, axis=0), 1e-2)

    Xn_tr = np.clip((X_train - x_mean) / x_std, -10.0, 10.0)
    Yn_tr = (Y_train - y_mean) / y_std

    has_val = X_val is not None and Y_val is not None and len(X_val) > 0
    if has_val:
        assert X_val is not None and Y_val is not None
        Xn_va = np.clip((X_val - x_mean) / x_std, -10.0, 10.0)
        Yn_va = (Y_val - y_mean) / y_std
    else:
        Xn_va = Xn_tr
        Yn_va = Yn_tr

    # 1. Closed-form L2 Ridge initialization for the linear skip connection W_lin
    a_lin = Xn_tr.T @ Xn_tr + cfg.l2_ridge_init * n_train * np.eye(d_in)
    w_lin = np.linalg.solve(a_lin, Xn_tr.T @ Yn_tr)

    # 2. Initialize multi-layer ReLU MLP weights with He initialization
    rng = np.random.default_rng(cfg.seed)
    layer_dims = [d_in, *[int(h) for h in cfg.hidden_dims], d_out]
    n_layers = len(layer_dims) - 1
    weights: list[np.ndarray] = []
    biases: list[np.ndarray] = []
    for i in range(n_layers):
        fan_in, fan_out = layer_dims[i], layer_dims[i + 1]
        # Start output layer near zero so model begins from the stable ridge solution
        scale = (0.01 / math.sqrt(fan_in)) if i == (n_layers - 1) else math.sqrt(2.0 / fan_in)
        weights.append(rng.normal(0.0, scale, size=(fan_in, fan_out)))
        biases.append(np.zeros(fan_out, dtype=np.float64))

    # Adam optimizer state for MLP weights/biases and W_lin
    m_w = [np.zeros_like(w) for w in weights]
    v_w = [np.zeros_like(w) for w in weights]
    m_b = [np.zeros_like(b) for b in biases]
    v_b = [np.zeros_like(b) for b in biases]
    m_wlin = np.zeros_like(w_lin)
    v_wlin = np.zeros_like(w_lin)
    beta1, beta2, eps = 0.9, 0.999, 1e-8
    step_count = 0

    best_epoch = 0
    best_val_loss = float("inf")
    best_val_rmse_rad = float("inf")
    best_weights = [w.copy() for w in weights]
    best_biases = [b.copy() for b in biases]
    best_w_lin = w_lin.copy()
    epochs_without_improvement = 0
    stopped_early = False

    train_losses: list[float] = []
    val_losses: list[float] = []
    train_rmses: list[float] = []
    val_rmses: list[float] = []

    batch_size = max(1, min(int(cfg.batch_size), n_train))

    def eval_split(xn: np.ndarray, yn: np.ndarray, y_true_rad: np.ndarray) -> tuple[float, float]:
        h = xn
        for li in range(n_layers - 1):
            h = np.maximum(0.0, h @ weights[li] + biases[li])
        yn_hat = (xn @ w_lin) + (h @ weights[-1] + biases[-1])
        loss_mse = float(np.mean((yn_hat - yn) ** 2))
        y_hat_rad = np.clip(yn_hat * y_std + y_mean, lo, hi)
        rmse_rad = float(np.sqrt(np.mean((y_hat_rad - y_true_rad) ** 2)))
        return loss_mse, rmse_rad

    for epoch in range(1, int(cfg.max_epochs) + 1):
        perm = rng.permutation(n_train)
        for b_start in range(0, n_train, batch_size):
            idx = perm[b_start : b_start + batch_size]
            xb = Xn_tr[idx]
            yb = Yn_tr[idx]
            bs = float(len(idx))
            step_count += 1

            # Forward pass with saved activations for backpropagation
            acts: list[np.ndarray] = [xb]
            pre_acts: list[np.ndarray] = []
            h = xb
            for li in range(n_layers - 1):
                z = h @ weights[li] + biases[li]
                pre_acts.append(z)
                h = np.maximum(0.0, z)
                acts.append(h)
            z_out = h @ weights[-1] + biases[-1]
            pre_acts.append(z_out)
            y_hat = (xb @ w_lin) + z_out

            # MSE gradient: dL/dy_hat = 2 * (y_hat - yb) / (bs * d_out)
            grad_out = (2.0 / (bs * d_out)) * (y_hat - yb)
            grad_w_lin = (xb.T @ grad_out) + cfg.weight_decay * w_lin

            grad_w_list: list[np.ndarray] = [np.zeros_like(w) for w in weights]
            grad_b_list: list[np.ndarray] = [np.zeros_like(b) for b in biases]

            delta = grad_out
            for li in range(n_layers - 1, -1, -1):
                a_prev = acts[li]
                grad_w_list[li] = (a_prev.T @ delta) + cfg.weight_decay * weights[li]
                grad_b_list[li] = np.sum(delta, axis=0)
                if li > 0:
                    delta = (delta @ weights[li].T) * (pre_acts[li - 1] > 0.0)

            # Adam parameter update
            b1_corr = 1.0 - (beta1 ** step_count)
            b2_corr = 1.0 - (beta2 ** step_count)
            lr_t = cfg.learning_rate * math.sqrt(b2_corr) / b1_corr

            m_wlin = beta1 * m_wlin + (1.0 - beta1) * grad_w_lin
            v_wlin = beta2 * v_wlin + (1.0 - beta2) * (grad_w_lin ** 2)
            w_lin -= lr_t * m_wlin / (np.sqrt(v_wlin) + eps)

            for li in range(n_layers):
                m_w[li] = beta1 * m_w[li] + (1.0 - beta1) * grad_w_list[li]
                v_w[li] = beta2 * v_w[li] + (1.0 - beta2) * (grad_w_list[li] ** 2)
                weights[li] -= lr_t * m_w[li] / (np.sqrt(v_w[li]) + eps)

                m_b[li] = beta1 * m_b[li] + (1.0 - beta1) * grad_b_list[li]
                v_b[li] = beta2 * v_b[li] + (1.0 - beta2) * (grad_b_list[li] ** 2)
                biases[li] -= lr_t * m_b[li] / (np.sqrt(v_b[li]) + eps)

        tr_loss, tr_rmse = eval_split(Xn_tr, Yn_tr, Y_train)
        va_loss, va_rmse = eval_split(Xn_va, Yn_va, Y_val if has_val and Y_val is not None else Y_train)

        train_losses.append(round(tr_loss, 6))
        val_losses.append(round(va_loss, 6))
        train_rmses.append(round(tr_rmse, 6))
        val_rmses.append(round(va_rmse, 6))

        if va_loss < best_val_loss - 1e-6:
            best_val_loss = va_loss
            best_val_rmse_rad = va_rmse
            best_epoch = epoch
            best_weights = [w.copy() for w in weights]
            best_biases = [b.copy() for b in biases]
            best_w_lin = w_lin.copy()
            epochs_without_improvement = 0
        else:
            epochs_without_improvement += 1
            if epochs_without_improvement >= int(cfg.patience):
                stopped_early = True
                break

    best_policy = BehavioralCloningPolicy(
        weights=best_weights,
        biases=best_biases,
        W_lin=best_w_lin,
        x_mean=x_mean,
        x_std=x_std,
        y_mean=y_mean,
        y_std=y_std,
        lower_limits=lo,
        upper_limits=hi,
        joint_names=list(joint_names),
    )

    history = BCTrainingHistory(
        epochs_completed=len(train_losses),
        best_epoch=best_epoch,
        best_val_loss_norm_mse=round(best_val_loss, 6),
        best_val_rmse_rad=round(best_val_rmse_rad, 6),
        stopped_early=stopped_early,
        split_mode=split_mode,
        train_losses_norm_mse=train_losses,
        val_losses_norm_mse=val_losses,
        train_rmses_rad=train_rmses,
        val_rmses_rad=val_rmses,
    )
    return best_policy, history


def evaluate_policy_offline(
    policy: BehavioralCloningPolicy,
    episode_paths: list[tuple[str, Path]],
    *,
    partition_name: str,
    is_held_out: bool,
    target_signal: str = "q_ref",
) -> BCOfflineMetrics:
    """Phase-4 Offline Regression Evaluation (MAE, RMSE, Percentiles, Per-Joint, Per-Episode, Motion Segments)."""
    all_errs: list[np.ndarray] = []
    stat_errs: list[np.ndarray] = []
    act_errs: list[np.ndarray] = []
    per_ep_rmse: dict[str, float] = {}
    per_ep_mae: dict[str, float] = {}

    for ep_id, ep_path in episode_paths:
        x_ep, y_ep, ts_ep = extract_episode_xy(ep_path, target_signal=target_signal)
        if len(x_ep) == 0:
            continue
        y_hat, _ = policy.predict_from_vector(x_ep)
        err = y_hat - y_ep
        abs_err = np.abs(err)
        all_errs.append(err)
        per_ep_rmse[ep_id] = round(float(np.sqrt(np.mean(err ** 2))), 5)
        per_ep_mae[ep_id] = round(float(np.mean(abs_err)), 5)

        if len(y_ep) >= 2 and len(ts_ep) == len(y_ep):
            dts = np.maximum(np.diff(ts_ep), 1e-4)[:, None]
            speeds = np.mean(np.abs(np.diff(y_ep, axis=0) / dts), axis=1)
            speeds_padded = np.concatenate([[speeds[0]], speeds])
            stat_mask = speeds_padded < 0.06
            if np.any(stat_mask):
                stat_errs.append(err[stat_mask])
            if np.any(~stat_mask):
                act_errs.append(err[~stat_mask])
        else:
            act_errs.append(err)

    if not all_errs:
        return BCOfflineMetrics(
            partition_name=partition_name,
            is_held_out=is_held_out,
            num_episodes=len(episode_paths),
            num_samples=0,
            mae_rad=0.0,
            rmse_rad=0.0,
            mean_error_rad=0.0,
            median_ae_rad=0.0,
            p50_ae_rad=0.0,
            p90_ae_rad=0.0,
            p95_ae_rad=0.0,
            p99_ae_rad=0.0,
            max_ae_rad=0.0,
            stationary_segment_rmse_rad=0.0,
            active_motion_segment_rmse_rad=0.0,
        )

    cat_err = np.concatenate(all_errs, axis=0)
    cat_abs = np.abs(cat_err)
    pcts = np.percentile(cat_abs, [50, 90, 95, 99])

    stat_rmse = float(np.sqrt(np.mean(np.concatenate(stat_errs, axis=0) ** 2))) if stat_errs else 0.0
    act_rmse = float(np.sqrt(np.mean(np.concatenate(act_errs, axis=0) ** 2))) if act_errs else 0.0

    j_names = policy.joint_names or [f"joint_{i}" for i in range(cat_err.shape[1])]
    per_j_mae: dict[str, float] = {}
    per_j_rmse: dict[str, float] = {}
    for j_idx, j_name in enumerate(j_names):
        if j_idx < cat_err.shape[1]:
            per_j_mae[j_name] = round(float(np.mean(cat_abs[:, j_idx])), 5)
            per_j_rmse[j_name] = round(float(np.sqrt(np.mean(cat_err[:, j_idx] ** 2))), 5)

    return BCOfflineMetrics(
        partition_name=partition_name,
        is_held_out=is_held_out,
        num_episodes=len(per_ep_rmse),
        num_samples=int(len(cat_err)),
        mae_rad=round(float(np.mean(cat_abs)), 5),
        rmse_rad=round(float(np.sqrt(np.mean(cat_err ** 2))), 5),
        mean_error_rad=round(float(np.mean(cat_err)), 5),
        median_ae_rad=round(float(pcts[0]), 5),
        p50_ae_rad=round(float(pcts[0]), 5),
        p90_ae_rad=round(float(pcts[1]), 5),
        p95_ae_rad=round(float(pcts[2]), 5),
        p99_ae_rad=round(float(pcts[3]), 5),
        max_ae_rad=round(float(np.max(cat_abs)), 5),
        stationary_segment_rmse_rad=round(stat_rmse, 5),
        active_motion_segment_rmse_rad=round(act_rmse, 5),
        per_joint_mae_rad=per_j_mae,
        per_joint_rmse_rad=per_j_rmse,
        per_episode_rmse_rad=per_ep_rmse,
        per_episode_mae_rad=per_ep_mae,
    )


def evaluate_policy_in_mujoco(
    policy: BehavioralCloningPolicy,
    episode_id: str,
    npz_path: str | Path,
    *,
    sim: UnitreeG1Simulator,
    retargeter: UnitreeG1Retargeter,
    partition_name: str,
    is_held_out: bool,
) -> BCSimulationRolloutMetrics:
    """Phase-5 Closed-Loop MuJoCo Simulation Rollout through `AdaptiveTrajectoryGenerator` + `JointPDController`."""
    d = np.load(Path(npz_path), allow_pickle=False)
    ts = np.asarray(d["timestamps"], dtype=np.float64)
    poses = np.asarray(d["human_pose_3d"], dtype=np.float64)
    n_f = len(ts)

    q_demo_ref = np.asarray(d.get("q_ref", d.get("q_filtered", d["q_target"])), dtype=np.float64)
    q_demo_act = np.asarray(d["q_actual"], dtype=np.float64)
    conf_all = (
        np.asarray(d["pose_confidence"], dtype=np.float64)
        if "pose_confidence" in d
        else (
            np.asarray(d["pose_visibility"], dtype=np.float64)
            if "pose_visibility" in d
            else np.ones((n_f, 33), dtype=np.float64)
        )
    )
    lh_all = (
        np.asarray(d["left_hand_3d"], dtype=np.float64)
        if "left_hand_3d" in d
        else np.full((n_f, 21, 3), np.nan, dtype=np.float64)
    )
    rh_all = (
        np.asarray(d["right_hand_3d"], dtype=np.float64)
        if "right_hand_3d" in d
        else np.full((n_f, 21, 3), np.nan, dtype=np.float64)
    )
    h_scores = (
        np.asarray(d["hand_scores"], dtype=np.float64)
        if "hand_scores" in d and d["hand_scores"].shape == (n_f, 2)
        else None
    )
    occ_all = (
        np.asarray(d["occlusion_flag"], dtype=bool)
        if "occlusion_flag" in d
        else np.zeros(n_f, dtype=bool)
    )
    j_conf_all = (
        np.asarray(d["joint_confidence"], dtype=np.float64)
        if "joint_confidence" in d and d["joint_confidence"].shape == q_demo_act.shape
        else np.ones_like(q_demo_act)
    )

    names = retargeter.joint_names
    lower = retargeter.lower_limits
    upper = retargeter.upper_limits
    qpos_indices = retargeter.qpos_indices

    traj_gen = AdaptiveTrajectoryGenerator(
        joint_names=names,
        lower_limits=lower,
        upper_limits=upper,
        neutral_q=retargeter.neutral_controlled_q(),
    )
    ctrl = JointPDController(
        joint_names=names,
        lower_limits=lower,
        upper_limits=upper,
        natural_freq_hz=16.0,
        feedforward_vel_gain=0.82,
    )

    v_max_limits = traj_gen.supervisor.max_velocities
    a_max_limits = traj_gen.supervisor.max_accelerations

    q_preds: list[np.ndarray] = []
    q_sims: list[np.ndarray] = []
    v_sims: list[np.ndarray] = []
    sat_ratios: list[float] = []
    nan_fallbacks = 0
    replans = 0
    rejects = 0
    pos_viol = 0
    vel_viol = 0
    acc_viol = 0

    prev_q = retargeter.neutral_controlled_q()

    for i in range(n_f):
        t = float(ts[i])
        hs = None if h_scores is None else h_scores[i]
        obs_vec = build_bc_observation_vector(poses[i], conf_all[i], lh_all[i], rh_all[i], hs)
        q_hat, had_fb = policy.predict_from_vector(obs_vec, fallback_q=prev_q)
        if had_fb:
            nan_fallbacks += 1

        if i == 0:
            traj_gen.reset(q_hat, initial_t=t)
            ctrl.reset(q_hat, initial_t=t)
            sim.apply_controlled_joints(qpos_indices, q_hat, q_dot_values=np.zeros_like(q_hat))

        q_sim_pre, q_dot_sim_pre = sim.get_controlled_state(qpos_indices)
        tr = traj_gen.step(
            q_hat,
            timestamp=t,
            confidence=j_conf_all[i],
            q_actual=q_sim_pre,
            v_actual=q_dot_sim_pre,
            ik_error_m=0.005,
            occlusion_warning=bool(occ_all[i]),
        )
        cr = ctrl.step(
            tr.q_ref,
            timestamp=t,
            v_commanded=tr.v_ref,
            q_measured=q_sim_pre,
            q_dot_measured=q_dot_sim_pre,
            q_raw_ik=q_hat,
        )
        sim.apply_controlled_joints(
            qpos_indices,
            cr.q_actual,
            q_dot_values=cr.q_dot_actual,
            ctrl_targets=cr.q_ctrl_target,
        )
        q_sim_post, q_dot_sim_post = sim.get_controlled_state(qpos_indices)

        if np.any(q_sim_post < lower - 1e-4) or np.any(q_sim_post > upper + 1e-4):
            pos_viol += 1
        if np.any(np.abs(tr.v_ref) > v_max_limits + 1e-3):
            vel_viol += 1
        if np.any(np.abs(tr.a_ref) > a_max_limits + 1e-2):
            acc_viol += 1

        if tr.replan_event:
            replans += 1
        if tr.rejected_target_event:
            rejects += 1

        prev_q = q_sim_post.copy()
        q_preds.append(q_hat)
        q_sims.append(q_sim_post)
        v_sims.append(q_dot_sim_post)
        sat_ratios.append(cr.saturation_ratio)

    q_pred_mat = np.stack(q_preds, axis=0)
    q_sim_mat = np.stack(q_sims, axis=0)
    v_sim_mat = np.stack(v_sims, axis=0)

    offline_rmse = float(np.sqrt(np.mean((q_pred_mat - q_demo_ref) ** 2)))
    sim_vs_ref_rmse = float(np.sqrt(np.mean((q_sim_mat - q_demo_ref) ** 2)))
    sim_vs_act_rmse = float(np.sqrt(np.mean((q_sim_mat - q_demo_act) ** 2)))
    sim_vs_pred_rmse = float(np.sqrt(np.mean((q_sim_mat - q_pred_mat) ** 2)))
    sim_peak_err = float(np.max(np.abs(q_sim_mat - q_demo_act)))

    if n_f >= 4:
        dts = np.maximum(np.diff(ts), 1e-4)[:, None]
        acc_mat = np.diff(v_sim_mat, axis=0) / dts
        jerk_mat = np.diff(acc_mat, axis=0) / dts[1:]
        mean_jerk = float(np.mean(np.abs(jerk_mat)))
    else:
        mean_jerk = 0.0

    return BCSimulationRolloutMetrics(
        episode_id=episode_id,
        partition_name=partition_name,
        is_held_out=is_held_out,
        num_frames=n_f,
        offline_pred_vs_ref_rmse_rad=round(offline_rmse, 5),
        sim_actual_vs_demo_ref_rmse_rad=round(sim_vs_ref_rmse, 5),
        sim_actual_vs_demo_actual_rmse_rad=round(sim_vs_act_rmse, 5),
        sim_actual_vs_policy_pred_rmse_rad=round(sim_vs_pred_rmse, 5),
        sim_peak_error_rad=round(sim_peak_err, 5),
        sim_mean_jerk_rad_s3=round(mean_jerk, 2),
        position_limit_violations=pos_viol,
        velocity_limit_violations=vel_viol,
        acceleration_limit_violations=acc_viol,
        actuator_saturation_ratio=round(float(np.mean(sat_ratios)), 4),
        policy_nan_fallback_count=nan_fallbacks,
        replan_count=replans,
        rejected_target_count=rejects,
        rollout_succeeded=bool(pos_viol == 0 and vel_viol == 0 and acc_viol == 0 and np.all(np.isfinite(q_sim_mat))),
    )


def run_bc_v1_experiment(
    dataset_sources: list[str | Path] | str | Path,
    *,
    scene_xml_path: str | Path,
    config: BCTrainingConfig | None = None,
    policy_out_path: str | Path | None = None,
    report_json_path: str | Path | None = None,
    report_md_path: str | Path | None = None,
    plot_png_path: str | Path | None = None,
) -> tuple[BehavioralCloningPolicy, BCExperimentReport]:
    """Executes the complete Phase 3–6 Behavior Cloning v1 Experiment Pipeline."""
    cfg = config or BCTrainingConfig()
    sim = UnitreeG1Simulator(scene_xml_path, render_width=160, render_height=120)
    try:
        retargeter = UnitreeG1Retargeter(sim.model)
        joint_names = retargeter.joint_names
        lower = retargeter.lower_limits
        upper = retargeter.upper_limits

        sources = [dataset_sources] if isinstance(dataset_sources, (str, Path)) else list(dataset_sources)
        discovered_files: list[tuple[Path, str]] = []
        seen_paths: set[Path] = set()
        for src in sources:
            _, found = _discover_episode_files(Path(src))
            for p_file, tier in found:
                rp = p_file.resolve()
                if rp not in seen_paths:
                    seen_paths.add(rp)
                    discovered_files.append((p_file, tier))

        if not discovered_files:
            raise ValueError(f"No episode .npz files discovered from {sources}")

        validator = EpisodeValidator(expected_joint_names=joint_names)
        assessor = DemonstrationQualityAssessor()
        records: list[EpisodeSummaryRecord] = []
        payloads: dict[str, dict[str, np.ndarray]] = {}
        path_by_id: dict[str, Path] = {}

        for p_file, tier in discovered_files:
            val_rep = validator.validate(p_file, check_sidecar_agreement=True)
            qual_rep = assessor.assess(p_file, validation_report=val_rep)
            d = dict(np.load(p_file, allow_pickle=False))
            base_id = val_rep.episode_id
            ep_key = base_id if base_id not in payloads else f"{base_id}__{p_file.stem}"
            payloads[ep_key] = d
            path_by_id[ep_key] = p_file

            s_val = np.asarray(d.get("sample_valid", np.ones(val_rep.num_frames, dtype=bool)), dtype=bool)
            records.append(
                EpisodeSummaryRecord(
                    episode_id=ep_key,
                    npz_path=str(p_file),
                    dataset_tier=tier,
                    schema_version=val_rep.schema_version,
                    is_valid=val_rep.is_valid,
                    quality_classification=qual_rep.classification,
                    quality_score=qual_rep.overall_score,
                    num_frames=val_rep.num_frames,
                    valid_frames=int(np.sum(s_val)) if val_rep.is_valid else 0,
                    duration_s=val_rep.duration_s,
                    storage_bytes=int(p_file.stat().st_size),
                    file_sha256=compute_file_sha256(p_file),
                    trajectory_content_sha256=_compute_trajectory_content_sha256(d),
                )
            )

        dup_rep = _detect_duplicates_and_near_duplicates(records, payloads, ReadinessThresholds())
        # Deduplicate exact trajectory duplicates before splitting so identical files are not trained twice
        unique_records = [r for r in records if not r.is_exact_duplicate]
        split_man = generate_leakage_free_splits(
            unique_records,
            dup_rep,
            seed=cfg.seed,
            train_ratio=cfg.train_ratio,
            val_ratio=cfg.val_ratio,
            test_ratio=cfg.test_ratio,
            include_review_required=cfg.include_review_required,
        )

        warnings_list = list(split_man.warnings)
        train_ids = list(split_man.train_episode_ids)
        val_ids = list(split_man.val_episode_ids)
        test_ids = list(split_man.test_episode_ids)

        if split_man.split_feasible and len(val_ids) > 0 and len(test_ids) > 0:
            split_mode = "episode_level_3way"
        else:
            split_mode = "single_episode_train_only_no_holdout"
            warnings_list.append(
                "HONEST EVALUATION WARNING: Fewer than 3 unique valid episodes exist in the dataset, so a held-out "
                "test partition cannot be formed without frame-level leakage. Offline and simulation metrics are "
                "reported on the available training/in-sample episode(s) ONLY and must NOT be interpreted as "
                "held-out generalization performance."
            )

        def gather_xy(ep_ids: list[str]) -> tuple[np.ndarray, np.ndarray]:
            xs: list[np.ndarray] = []
            ys: list[np.ndarray] = []
            for eid in ep_ids:
                x_e, y_e, _ = extract_episode_xy(path_by_id[eid], target_signal=cfg.target_signal)
                if len(x_e) > 0:
                    xs.append(x_e)
                    ys.append(y_e)
            if not xs:
                return (
                    np.empty((0, BC_OBSERVATION_DIM), dtype=np.float64),
                    np.empty((0, len(joint_names)), dtype=np.float64),
                )
            return np.concatenate(xs, axis=0), np.concatenate(ys, axis=0)

        X_tr, Y_tr = gather_xy(train_ids)
        X_va, Y_va = gather_xy(val_ids)
        X_te, Y_te = gather_xy(test_ids)

        policy, history = train_bc_v1_model(
            X_tr,
            Y_tr,
            X_val=X_va if len(X_va) > 0 else None,
            Y_val=Y_va if len(Y_va) > 0 else None,
            lower_limits=lower,
            upper_limits=upper,
            joint_names=joint_names,
            config=cfg,
            split_mode=split_mode,
        )

        train_metrics = evaluate_policy_offline(
            policy,
            [(eid, path_by_id[eid]) for eid in train_ids],
            partition_name="train (in-sample)",
            is_held_out=False,
            target_signal=cfg.target_signal,
        )
        val_metrics = (
            evaluate_policy_offline(
                policy,
                [(eid, path_by_id[eid]) for eid in val_ids],
                partition_name="validation (held-out)",
                is_held_out=True,
                target_signal=cfg.target_signal,
            )
            if len(val_ids) > 0
            else None
        )
        test_metrics = (
            evaluate_policy_offline(
                policy,
                [(eid, path_by_id[eid]) for eid in test_ids],
                partition_name="test (held-out)",
                is_held_out=True,
                target_signal=cfg.target_signal,
            )
            if len(test_ids) > 0
            else None
        )

        # Phase 5: Execute closed-loop MuJoCo simulation rollouts on held-out test episodes (or train if no test split exists)
        rollout_targets: list[tuple[str, str, bool]] = []
        if len(test_ids) > 0:
            for eid in test_ids:
                rollout_targets.append((eid, "test (held-out)", True))
        if len(val_ids) > 0:
            for eid in val_ids:
                rollout_targets.append((eid, "validation (held-out)", True))
        if not rollout_targets:
            for eid in train_ids:
                rollout_targets.append((eid, "train (in-sample, no holdout available)", False))

        rollouts: list[BCSimulationRolloutMetrics] = []
        for eid, part_label, is_ho in rollout_targets:
            ro = evaluate_policy_in_mujoco(
                policy,
                eid,
                path_by_id[eid],
                sim=sim,
                retargeter=retargeter,
                partition_name=part_label,
                is_held_out=is_ho,
            )
            rollouts.append(ro)

        exp_report = BCExperimentReport(
            generated_at_utc=datetime.now(timezone.utc).isoformat(),
            dataset_source=", ".join(str(s) for s in sources),
            config=cfg,
            split_mode=split_mode,
            train_episode_ids=train_ids,
            val_episode_ids=val_ids,
            test_episode_ids=test_ids,
            train_samples=int(len(X_tr)),
            val_samples=int(len(X_va)),
            test_samples=int(len(X_te)),
            training_history=history,
            train_metrics=train_metrics,
            val_metrics=val_metrics,
            test_metrics=test_metrics,
            simulation_rollouts=rollouts,
            warnings_and_limitations=warnings_list,
        )

        if policy_out_path is not None:
            saved_p = policy.save(policy_out_path)
            # Save sidecar config & history JSON next to checkpoint
            saved_p.with_suffix(".config.json").write_text(json.dumps(asdict(cfg), indent=2), encoding="utf-8")
            saved_p.with_suffix(".history.json").write_text(json.dumps(asdict(history), indent=2), encoding="utf-8")
        if report_json_path is not None:
            out_rj = Path(report_json_path)
            out_rj.parent.mkdir(parents=True, exist_ok=True)
            out_rj.write_text(json.dumps(asdict(exp_report), indent=2), encoding="utf-8")
        if report_md_path is not None:
            out_rm = Path(report_md_path)
            out_rm.parent.mkdir(parents=True, exist_ok=True)
            out_rm.write_text(format_bc_experiment_report_markdown(exp_report), encoding="utf-8")
        if plot_png_path is not None:
            eval_ep_id = test_ids[0] if test_ids else (val_ids[0] if val_ids else train_ids[0])
            save_bc_evaluation_plot(policy, exp_report, path_by_id[eval_ep_id], plot_png_path)

        return policy, exp_report
    finally:
        sim.close()


def format_bc_experiment_report_markdown(report: BCExperimentReport) -> str:
    """Formats the Phase-6 Behavior Cloning v1 Experiment Report in Markdown."""
    cfg = report.config
    hist = report.training_history
    lines: list[str] = []
    lines.append("# Behavior Cloning v1 — Humanoid Imitation Experiment Report")
    lines.append("")
    lines.append(f"- **Dataset Source:** `{report.dataset_source}`")
    lines.append(f"- **Split Mode:** **`{report.split_mode}`** (Seed: `{cfg.seed}`)")
    lines.append(
        f"- **Architecture:** `84-D Perception Input -> ReLU MLP {list(cfg.hidden_dims)} + Linear Skip -> 39-D Joint Reference Output (rad)`"
    )
    lines.append(
        f"- **Training Config:** `lr={cfg.learning_rate}`, `weight_decay={cfg.weight_decay}`, "
        f"`batch_size={cfg.batch_size}`, `max_epochs={cfg.max_epochs}`, `patience={cfg.patience}`"
    )
    lines.append(
        f"- **Training Summary:** Completed `{hist.epochs_completed}` epochs (Best epoch: `{hist.best_epoch}`, "
        f"Best val/monitor RMSE: `{hist.best_val_rmse_rad:.4f} rad`, Early stopped: `{hist.stopped_early}`)"
    )
    lines.append("")

    if report.warnings_and_limitations:
        lines.append("## 1. Scientific Honesty & Split Warnings")
        lines.append("")
        for w in report.warnings_and_limitations:
            lines.append(f"- **WARNING:** {w}")
        lines.append("")

    lines.append("## 2. Dataset Partition Sizes")
    lines.append("")
    lines.append("| Partition | Held-Out? | Episode Count | Valid Frames | Episode IDs |")
    lines.append("|---|---|---|---|---|")
    lines.append(f"| **Train** | `False (In-Sample)` | `{len(report.train_episode_ids)}` | `{report.train_samples}` | `{report.train_episode_ids}` |")
    lines.append(f"| **Validation** | `True (Held-Out)` | `{len(report.val_episode_ids)}` | `{report.val_samples}` | `{report.val_episode_ids}` |")
    lines.append(f"| **Test** | `True (Held-Out)` | `{len(report.test_episode_ids)}` | `{report.test_samples}` | `{report.test_episode_ids}` |")
    lines.append("")

    lines.append("## 3. Offline Regression Performance (Clearly Separated by Partition)")
    lines.append("")
    lines.append("| Partition | Held-Out? | Samples | MAE (rad) | RMSE (rad) | Median AE (rad) | P90 AE (rad) | P95 AE (rad) | P99 AE (rad) | Max AE (rad) | Stationary RMSE | Active Motion RMSE |")
    lines.append("|---|---|---|---|---|---|---|---|---|---|---|---|")
    for m in (report.train_metrics, report.val_metrics, report.test_metrics):
        if m is None:
            continue
        lines.append(
            f"| **{m.partition_name}** | `{m.is_held_out}` | `{m.num_samples}` | "
            f"`{m.mae_rad:.4f}` | **`{m.rmse_rad:.4f}`** | `{m.median_ae_rad:.4f}` | "
            f"`{m.p90_ae_rad:.4f}` | `{m.p95_ae_rad:.4f}` | `{m.p99_ae_rad:.4f}` | "
            f"`{m.max_ae_rad:.4f}` | `{m.stationary_segment_rmse_rad:.4f}` | `{m.active_motion_segment_rmse_rad:.4f}` |"
        )
    lines.append("")

    lines.append("## 4. Closed-Loop MuJoCo Simulation Rollout Performance (`Policy -> AdaptiveTraj -> SafetySupervisor -> PD -> MuJoCo`)")
    lines.append("")
    lines.append("| Episode ID | Partition | Held-Out? | Frames | Offline Pred->Ref RMSE | Sim Actual->Demo Ref RMSE | Sim Actual->Demo Actual RMSE | Peak Err (rad) | Violations (Pos/Vel/Acc) | Saturation % | NaN Fallbacks | Status |")
    lines.append("|---|---|---|---|---|---|---|---|---|---|---|---|")
    for ro in report.simulation_rollouts:
        v_str = f"{ro.position_limit_violations}/{ro.velocity_limit_violations}/{ro.acceleration_limit_violations}"
        st_str = "PASS" if ro.rollout_succeeded else "FAIL"
        lines.append(
            f"| `{ro.episode_id}` | `{ro.partition_name}` | `{ro.is_held_out}` | `{ro.num_frames}` | "
            f"`{ro.offline_pred_vs_ref_rmse_rad:.4f} rad` | **`{ro.sim_actual_vs_demo_ref_rmse_rad:.4f} rad`** | "
            f"`{ro.sim_actual_vs_demo_actual_rmse_rad:.4f} rad` | `{ro.sim_peak_error_rad:.4f} rad` | "
            f"`{v_str}` | `{ro.actuator_saturation_ratio * 100.0:.1f}%` | `{ro.policy_nan_fallback_count}` | **{st_str}** |"
        )
    lines.append("")

    # Per-joint breakdown on the primary evaluation partition (Test if available, else Val, else Train)
    primary_m = report.test_metrics or report.val_metrics or report.train_metrics
    lines.append(f"## 5. Per-Joint Error Breakdown (Partition: `{primary_m.partition_name}`)")
    lines.append("")
    lines.append("| Joint Name | MAE (rad) | RMSE (rad) |")
    lines.append("|---|---|---|")
    for j_name in primary_m.per_joint_rmse_rad:
        lines.append(
            f"| `{j_name}` | `{primary_m.per_joint_mae_rad[j_name]:.4f}` | `{primary_m.per_joint_rmse_rad[j_name]:.4f}` |"
        )
    lines.append("")
    return "\n".join(lines)


def save_bc_evaluation_plot(
    policy: BehavioralCloningPolicy,
    report: BCExperimentReport,
    eval_npz_path: str | Path,
    output_png: str | Path,
) -> Path:
    """Renders a 4-panel Behavior Cloning v1 Visual Evaluation Dashboard:
    Panel 1: Training & Validation Loss Curves (Normalized MSE & Radian RMSE over Epochs)
    Panel 2: Per-Joint Error Distribution (MAE & RMSE across all 39 Controlled Joints)
    Panel 3: Prediction vs. Target Trajectory on Shoulder & Elbow Joints (`q_pred` vs `q_ref`)
    Panel 4: Prediction vs. Target Trajectory on Wrist & Finger Joints (`q_pred` vs `q_ref`)
    """
    w, h = 1240, 860
    canvas = np.full((h, w, 3), (22, 24, 30), dtype=np.uint8)
    hist = report.training_history
    primary_m = report.test_metrics or report.val_metrics or report.train_metrics

    cv2.putText(
        canvas,
        f"BEHAVIOR CLONING v1 EVALUATION  |  SPLIT: {report.split_mode.upper()}  |  {primary_m.partition_name.upper()} RMSE: {primary_m.rmse_rad:.4f} rad",
        (24, 34),
        cv2.FONT_HERSHEY_SIMPLEX,
        0.56,
        (235, 240, 250),
        2,
        cv2.LINE_AA,
    )
    cv2.putText(
        canvas,
        f"Arch: 84 -> {list(report.config.hidden_dims)} -> 39 | Best Epoch: {hist.best_epoch}/{hist.epochs_completed} | MAE: {primary_m.mae_rad:.4f} rad | P95: {primary_m.p95_ae_rad:.4f} rad",
        (24, 56),
        cv2.FONT_HERSHEY_SIMPLEX,
        0.43,
        (195, 205, 220),
        1,
        cv2.LINE_AA,
    )

    def draw_box(x0: int, y0: int, x1: int, y1: int, title: str) -> None:
        cv2.rectangle(canvas, (x0, y0), (x1, y1), (34, 38, 46), -1)
        cv2.rectangle(canvas, (x0, y0), (x1, y1), (68, 74, 88), 1)
        cv2.putText(canvas, title, (x0 + 10, y0 + 20), cv2.FONT_HERSHEY_SIMPLEX, 0.44, (225, 232, 245), 1, cv2.LINE_AA)

    # Panel 1: Training & Validation RMSE Curves
    draw_box(24, 74, 604, 434, f"1. Training (green) & Val/Monitor (cyan) RMSE Curve (Best={hist.best_val_rmse_rad:.4f} rad)")
    tr_curve = np.array(hist.train_rmses_rad, dtype=np.float64)
    va_curve = np.array(hist.val_rmses_rad, dtype=np.float64)
    if len(tr_curve) >= 2:
        c_max = max(float(np.max(tr_curve)), float(np.max(va_curve)), 0.05) * 1.10
        xs = np.linspace(40, 588, len(tr_curve)).astype(np.int32)
        ys_tr = (414 - np.clip(tr_curve / c_max, 0.0, 1.0) * 300).astype(np.int32)
        ys_va = (414 - np.clip(va_curve / c_max, 0.0, 1.0) * 300).astype(np.int32)
        cv2.polylines(canvas, [np.column_stack([xs, ys_tr]).reshape(-1, 1, 2)], False, (90, 235, 130), 2, cv2.LINE_AA)
        cv2.polylines(canvas, [np.column_stack([xs, ys_va]).reshape(-1, 1, 2)], False, (255, 200, 70), 2, cv2.LINE_AA)

    # Panel 2: Per-Joint RMSE Bar Chart across all 39 Joints
    draw_box(632, 74, 1216, 434, f"2. Per-Joint RMSE (orange) & MAE (green) across 39 Joints ({primary_m.partition_name})")
    j_rmses = list(primary_m.per_joint_rmse_rad.values())
    j_maes = list(primary_m.per_joint_mae_rad.values())
    if j_rmses:
        j_max = max(max(j_rmses), 0.05) * 1.15
        jbw = max(8, 540 // max(len(j_rmses), 1) - 3)
        for i, (r_val, m_val) in enumerate(zip(j_rmses, j_maes)):
            bx0 = 648 + i * (jbw + 3)
            bhr = int(np.clip(r_val / j_max, 0.02, 1.0) * 300)
            bhm = int(np.clip(m_val / j_max, 0.01, 1.0) * 300)
            cv2.rectangle(canvas, (bx0, 414 - bhr), (bx0 + jbw, 414), (80, 155, 255), -1)
            cv2.rectangle(canvas, (bx0, 414 - bhm), (bx0 + jbw, 414), (90, 235, 130), -1)

    # Extract trajectory on eval_npz_path for Panels 3 & 4
    x_ep, y_ep, _ = extract_episode_xy(eval_npz_path, target_signal=report.config.target_signal)
    y_hat, _ = policy.predict_from_vector(x_ep) if len(x_ep) > 0 else (y_ep, False)
    j_names = policy.joint_names

    def plot_joint_overlay(x0: int, y0: int, x1: int, y1: int, title: str, joint_name: str) -> None:
        draw_box(x0, y0, x1, y1, title)
        if len(y_ep) >= 2 and joint_name in j_names:
            j_idx = j_names.index(joint_name)
            targ_s = y_ep[:, j_idx]
            pred_s = y_hat[:, j_idx]
            vmin = min(float(np.min(targ_s)), float(np.min(pred_s))) - 0.06
            vmax = max(float(np.max(targ_s)), float(np.max(pred_s))) + 0.06
            if abs(vmax - vmin) < 1e-4:
                vmax = vmin + 0.2
            xs = np.linspace(x0 + 16, x1 - 16, len(y_ep)).astype(np.int32)
            ys_t = (y1 - 16 - ((targ_s - vmin) / (vmax - vmin)) * (y1 - y0 - 52)).astype(np.int32)
            ys_p = (y1 - 16 - ((pred_s - vmin) / (vmax - vmin)) * (y1 - y0 - 52)).astype(np.int32)
            cv2.polylines(canvas, [np.column_stack([xs, ys_t]).reshape(-1, 1, 2)], False, (255, 200, 60), 2, cv2.LINE_AA)
            cv2.polylines(canvas, [np.column_stack([xs, ys_p]).reshape(-1, 1, 2)], False, (90, 240, 130), 2, cv2.LINE_AA)

    plot_joint_overlay(
        24,
        458,
        604,
        832,
        "3. Prediction (green) vs Target Ref (cyan): left_elbow_joint",
        "left_elbow_joint",
    )
    plot_joint_overlay(
        632,
        458,
        1216,
        832,
        "4. Prediction (green) vs Target Ref (cyan): left_hand_index_0_joint",
        "left_hand_index_0_joint",
    )

    out_p = Path(output_png)
    out_p.parent.mkdir(parents=True, exist_ok=True)
    cv2.imwrite(str(out_p), canvas)
    return out_p


def train_and_evaluate_bc_from_episodes(
    npz_paths: list[str | Path],
    *,
    lower_limits: np.ndarray | None = None,
    upper_limits: np.ndarray | None = None,
    hidden_dim: int = 64,
    l2_reg: float = 0.25,
    seed: int = 42,
) -> tuple[BehavioralCloningPolicy, dict[str, float]]:
    """Trains a BC v1 policy from a list of `.npz` episode files and returns `(policy, summary_dict)`."""
    x_list: list[np.ndarray] = []
    y_ref_list: list[np.ndarray] = []
    y_ik_list: list[np.ndarray] = []
    j_names: list[str] = []

    for p in npz_paths:
        d = np.load(Path(p), allow_pickle=False)
        if not j_names and "joint_names" in d:
            j_names = [str(x) for x in d["joint_names"]]
        x_ep, y_ep, _ = extract_episode_xy(p, target_signal="q_ref")
        _, y_ik_ep, _ = extract_episode_xy(p, target_signal="q_target")
        if len(x_ep) > 0:
            x_list.append(x_ep)
            y_ref_list.append(y_ep)
            y_ik_list.append(y_ik_ep)

    if not x_list:
        raise ValueError("No valid demonstration frames found across the provided episodes.")

    X = np.concatenate(x_list, axis=0)
    Y = np.concatenate(y_ref_list, axis=0)
    Y_ik = np.concatenate(y_ik_list, axis=0)
    d_out = Y.shape[1]

    lo = np.full(d_out, -3.14) if lower_limits is None else np.asarray(lower_limits, dtype=np.float64)
    hi = np.full(d_out, 3.14) if upper_limits is None else np.asarray(upper_limits, dtype=np.float64)
    if not j_names:
        j_names = [f"joint_{i}" for i in range(d_out)]

    cfg = BCTrainingConfig(
        hidden_dims=(hidden_dim, max(32, hidden_dim // 2)),
        l2_ridge_init=l2_reg,
        seed=seed,
    )
    policy, _ = train_bc_v1_model(
        X,
        Y,
        lower_limits=lo,
        upper_limits=hi,
        joint_names=j_names,
        config=cfg,
    )

    # Compare full MLP policy vs linear-only skip baseline
    y_hat_mlp, _ = policy.predict_from_vector(X)
    x_norm = policy.normalize_x(X)
    y_hat_lin = np.clip(policy.denormalize_y(x_norm @ policy.W_lin), lo, hi)

    lin_rmse = float(np.sqrt(np.mean((y_hat_lin - Y) ** 2)))
    mlp_rmse = float(np.sqrt(np.mean((y_hat_mlp - Y) ** 2)))
    det_ik_vs_ref_rmse = float(np.sqrt(np.mean((Y_ik - Y) ** 2)))

    return policy, {
        "valid_samples": float(len(X)),
        "linear_bc_rmse_rad": lin_rmse,
        "mlp_bc_rmse_rad": mlp_rmse,
        "deterministic_ik_vs_filtered_rmse_rad": det_ik_vs_ref_rmse,
    }
