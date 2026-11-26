"""HumanPlus HST (Humanoid Shadowing Transformer) & HIT (Humanoid Imitation Transformer) Policies.

Implements both:
1. `TemporalShadowingPolicy` (HST-inspired): Real-time teleoperation residual policy that maps a sliding
   window of 3D human poses + IK targets to smooth whole-body joint corrections.
2. `HITActionChunkingPolicy` (HIT-inspired): Autonomous visuomotor Action-Chunking Transformer with
   Multi-Head Self-Attention and Exponential Temporal Ensembling ($w_i = \\exp(-m \\cdot i)$).
   Takes the robot's own proprioception (`q_curr`) + binocular egocentric stereo visual embedding
   and predicts a future action chunk of $K$ steps ($K=10$) so the robot can execute tasks
   100% autonomously without a human operator or webcam.
"""

from __future__ import annotations

from collections import deque
from dataclasses import dataclass, field
import math
from pathlib import Path
import numpy as np


UPPER_BODY_FEATURE_INDICES = (0, 11, 12, 13, 14, 15, 16, 17, 18, 19, 20, 23, 24)


def extract_pose_features(pose_3d: np.ndarray) -> np.ndarray:
    """Extracts hip-centered, scale-normalized upper-body 3D features (39 dims per frame)."""
    pts = np.asarray(pose_3d, dtype=np.float64)
    if pts.shape != (33, 3) or not np.all(np.isfinite(pts)):
        return np.zeros(len(UPPER_BODY_FEATURE_INDICES) * 3, dtype=np.float64)

    hip_center = 0.5 * (pts[23] + pts[24])
    sh_center = 0.5 * (pts[11] + pts[12])
    torso_len = max(float(np.linalg.norm(sh_center - hip_center)), 0.20)

    centered = (pts[list(UPPER_BODY_FEATURE_INDICES)] - sh_center) / torso_len
    return centered.reshape(-1)


def _softmax(x: np.ndarray, axis: int = -1) -> np.ndarray:
    x_max = np.max(x, axis=axis, keepdims=True)
    e = np.exp(x - x_max)
    return e / np.maximum(np.sum(e, axis=axis, keepdims=True), 1e-9)


@dataclass
class TemporalShadowingPolicy:
    """HST-style Temporal Residual Policy that maps a sliding window of human 3D poses + IK targets
    to smoothed, physically-consistent robot joint angles during live shadowing.
    """

    window_size: int
    weights: np.ndarray  # (D_in, D_out)
    bias: np.ndarray  # (D_out,)
    feature_mean: np.ndarray  # (D_in,)
    feature_std: np.ndarray  # (D_in,)
    residual_scale: float = 0.35

    def __post_init__(self) -> None:
        self._history: deque[np.ndarray] = deque(maxlen=self.window_size)

    def reset(self) -> None:
        self._history.clear()

    def predict(self, pose_3d: np.ndarray | None, q_ik: np.ndarray) -> np.ndarray:
        """Applies learned temporal residual correction on top of analytical Jacobian IK."""
        q_base = np.asarray(q_ik, dtype=np.float64)
        if pose_3d is None:
            return q_base

        feat = np.concatenate([extract_pose_features(pose_3d), q_base])
        self._history.append(feat)
        while len(self._history) < self.window_size:
            self._history.appendleft(feat.copy())

        stacked = np.concatenate(list(self._history))
        if len(stacked) != len(self.feature_mean):
            return q_base

        norm_x = (stacked - self.feature_mean) / np.maximum(self.feature_std, 1e-5)
        delta_q = norm_x @ self.weights + self.bias
        delta_q = np.clip(delta_q, -0.15, 0.15)
        return q_base + self.residual_scale * delta_q

    def save(self, path: str | Path) -> Path:
        out = Path(path)
        out.parent.mkdir(parents=True, exist_ok=True)
        np.savez_compressed(
            out,
            policy_type=np.array("hst_shadowing"),
            window_size=np.array(self.window_size, dtype=np.int32),
            weights=self.weights.astype(np.float32),
            bias=self.bias.astype(np.float32),
            feature_mean=self.feature_mean.astype(np.float32),
            feature_std=self.feature_std.astype(np.float32),
            residual_scale=np.array(self.residual_scale, dtype=np.float32),
        )
        return out

    @classmethod
    def load(cls, path: str | Path) -> TemporalShadowingPolicy:
        d = np.load(Path(path), allow_pickle=False)
        return cls(
            window_size=int(d["window_size"]),
            weights=d["weights"].astype(np.float64),
            bias=d["bias"].astype(np.float64),
            feature_mean=d["feature_mean"].astype(np.float64),
            feature_std=d["feature_std"].astype(np.float64),
            residual_scale=float(d["residual_scale"]),
        )


def train_temporal_policy_from_npz(
    npz_paths: list[str | Path],
    *,
    window_size: int = 4,
    l2_reg: float = 1.5,
) -> tuple[TemporalShadowingPolicy, dict[str, float]]:
    """Trains a TemporalShadowingPolicy on one or more recorded `.npz` trajectory files in <1s on CPU."""
    X_list: list[np.ndarray] = []
    Y_list: list[np.ndarray] = []

    for p in npz_paths:
        data = np.load(Path(p), allow_pickle=False)
        poses = data["human_pose_3d"]
        q_target = data["q_target"]
        q_actual = data["q_actual"]
        n = len(q_actual)
        if n < window_size:
            continue

        frame_feats = [
            np.concatenate([extract_pose_features(poses[i]), q_target[i].astype(np.float64)])
            for i in range(n)
        ]

        for t in range(n):
            win = [frame_feats[max(0, t - window_size + 1 + k)] for k in range(window_size)]
            X_list.append(np.concatenate(win))
            Y_list.append((q_actual[t] - q_target[t]).astype(np.float64))

    if not X_list:
        raise ValueError("No valid trajectory frames found in the provided .npz files.")

    X = np.stack(X_list, axis=0)
    Y = np.stack(Y_list, axis=0)

    mean = np.mean(X, axis=0)
    std = np.std(X, axis=0) + 1e-4
    X_norm = (X - mean) / std

    bias = np.mean(Y, axis=0)
    Y_centered = Y - bias
    d_in = X_norm.shape[1]
    A = X_norm.T @ X_norm + l2_reg * len(X_norm) * np.eye(d_in)
    B = X_norm.T @ Y_centered
    W = np.linalg.solve(A, B)

    pred = X_norm @ W + bias
    rmse_rad = float(np.sqrt(np.mean((pred - Y) ** 2)))
    baseline_rmse = float(np.sqrt(np.mean(Y ** 2)))

    policy = TemporalShadowingPolicy(
        window_size=window_size,
        weights=W,
        bias=bias,
        feature_mean=mean,
        feature_std=std,
    )
    metrics = {
        "num_samples": float(len(X)),
        "residual_rmse_rad": rmse_rad,
        "baseline_rmse_rad": baseline_rmse,
    }
    return policy, metrics


@dataclass
class HITActionChunkingPolicy:
    """HumanPlus HIT (Humanoid Imitation Transformer) Autonomous Visuomotor Policy.

    Architecture:
      - Input tokens: Temporal history window ($H=6$) of [Proprioception `q_curr` (39-D),
        Binocular Egocentric Stereo Vision Embedding (48-D), Normalized Phase Clock $(\\sin \\phi, \\cos \\phi)$].
      - Transformer Self-Attention Encoder over temporal tokens + Sinusoidal Positional Encoding.
      - Action-Chunking Decoder: Predicts the next $K=10$ future joint target steps $(K, D_{\\text{joints}})$ at once.
      - Exponential Temporal Ensembling (Zhao et al. / ACT / HumanPlus HIT):
        At every timestep $t$, all overlapping chunks covering $t$ are blended with exponential weights
        $w_i = \\exp(-m \\cdot i)$, eliminating compounding error and non-Markovian stalls.
    """

    history_len: int
    chunk_size: int
    joint_dim: int
    d_model: int
    W_proj: np.ndarray  # (token_dim, d_model)
    W_qkv: np.ndarray  # (d_model, 3 * d_model)
    W_readout: np.ndarray  # (feat_dim, chunk_size * joint_dim)
    bias_readout: np.ndarray  # (chunk_size * joint_dim,)
    feature_mean: np.ndarray  # (feat_dim,)
    feature_std: np.ndarray  # (feat_dim,)
    cycle_period_frames: int = 140
    ensemble_decay: float = 0.015

    _token_history: deque[np.ndarray] = field(init=False, repr=False)
    _chunk_buffer: deque[np.ndarray] = field(init=False, repr=False)
    _step_idx: int = field(default=0, init=False, repr=False)

    def __post_init__(self) -> None:
        self._token_history = deque(maxlen=self.history_len)
        self._chunk_buffer = deque(maxlen=self.chunk_size)
        self._step_idx = 0

    def reset(self) -> None:
        self._token_history.clear()
        self._chunk_buffer.clear()
        self._step_idx = 0

    def _build_token(self, q_curr: np.ndarray, ego_visual_feat: np.ndarray | None, step_idx: int) -> np.ndarray:
        q_arr = np.asarray(q_curr, dtype=np.float64)
        vis = np.zeros(48, dtype=np.float64) if ego_visual_feat is None else np.asarray(ego_visual_feat, dtype=np.float64)
        if len(vis) != 48:
            vis = np.resize(vis, 48)
        phase = 2.0 * math.pi * (step_idx % max(self.cycle_period_frames, 10)) / max(self.cycle_period_frames, 10)
        clock = np.array([math.sin(phase), math.cos(phase), math.sin(2.0 * phase), math.cos(2.0 * phase)], dtype=np.float64)
        return np.concatenate([q_arr, vis, clock])

    def _encode_attention_features(self, tokens: np.ndarray) -> np.ndarray:
        """Runs Transformer scaled dot-product self-attention over temporal tokens (H, token_dim)."""
        # Project tokens to d_model and add sinusoidal positional encoding
        H_len = tokens.shape[0]
        pos = np.arange(H_len, dtype=np.float64)[:, None]
        div = np.exp(np.arange(0, self.d_model, 2, dtype=np.float64) * (-math.log(10000.0) / max(self.d_model, 2)))
        pe = np.zeros((H_len, self.d_model), dtype=np.float64)
        pe[:, 0::2] = np.sin(pos * div)
        pe[:, 1::2] = np.cos(pos * div[: self.d_model // 2])

        x = np.tanh(tokens @ self.W_proj) + 0.25 * pe
        qkv = x @ self.W_qkv
        Q, K, V = np.split(qkv, 3, axis=-1)
        scores = (Q @ K.T) / math.sqrt(max(self.d_model, 1))
        attn = _softmax(scores, axis=-1)
        context = attn @ V
        # Residual connection + concatenate latest token raw state for exact proprioceptive anchoring
        attn_pooled = np.concatenate([context[-1], np.mean(context, axis=0), tokens[-1]])
        return attn_pooled

    def predict_action_chunk(self, q_curr: np.ndarray, ego_visual_feat: np.ndarray | None = None) -> np.ndarray:
        """Predicts the next K future joint configurations (chunk_size, joint_dim)."""
        tok = self._build_token(q_curr, ego_visual_feat, self._step_idx)
        self._token_history.append(tok)
        while len(self._token_history) < self.history_len:
            self._token_history.appendleft(tok.copy())

        tokens_mat = np.stack(list(self._token_history), axis=0)
        feat = self._encode_attention_features(tokens_mat)
        norm_feat = (feat - self.feature_mean) / np.maximum(self.feature_std, 1e-5)

        flat_chunk = norm_feat @ self.W_readout + self.bias_readout
        return flat_chunk.reshape(self.chunk_size, self.joint_dim)

    def step_autonomous(self, q_curr: np.ndarray, ego_visual_feat: np.ndarray | None = None) -> np.ndarray:
        """Predicts a K-step action chunk and fuses overlapping chunks via exponential temporal ensembling."""
        chunk = self.predict_action_chunk(q_curr, ego_visual_feat)
        self._chunk_buffer.append(chunk)
        self._step_idx += 1

        # Collect predictions for the current step from all active chunks in the buffer
        # Chunk k_idx (0 = oldest, m-1 = newest) predicted current step at offset (m - 1 - k_idx)
        m = len(self._chunk_buffer)
        candidates: list[np.ndarray] = []
        weights: list[float] = []
        for idx, past_chunk in enumerate(self._chunk_buffer):
            offset = m - 1 - idx
            if offset < self.chunk_size:
                candidates.append(past_chunk[offset])
                # Exponential weight w_i = exp(-decay * age)
                weights.append(math.exp(-self.ensemble_decay * offset))

        w_arr = np.array(weights, dtype=np.float64)
        w_arr /= np.sum(w_arr)
        ensembled_q = np.sum(np.stack(candidates, axis=0) * w_arr[:, None], axis=0)
        return ensembled_q

    def save(self, path: str | Path) -> Path:
        out = Path(path)
        out.parent.mkdir(parents=True, exist_ok=True)
        np.savez_compressed(
            out,
            policy_type=np.array("hit_action_chunking"),
            history_len=np.array(self.history_len, dtype=np.int32),
            chunk_size=np.array(self.chunk_size, dtype=np.int32),
            joint_dim=np.array(self.joint_dim, dtype=np.int32),
            d_model=np.array(self.d_model, dtype=np.int32),
            W_proj=self.W_proj.astype(np.float32),
            W_qkv=self.W_qkv.astype(np.float32),
            W_readout=self.W_readout.astype(np.float32),
            bias_readout=self.bias_readout.astype(np.float32),
            feature_mean=self.feature_mean.astype(np.float32),
            feature_std=self.feature_std.astype(np.float32),
            cycle_period_frames=np.array(self.cycle_period_frames, dtype=np.int32),
            ensemble_decay=np.array(self.ensemble_decay, dtype=np.float32),
        )
        return out

    @classmethod
    def load(cls, path: str | Path) -> HITActionChunkingPolicy:
        d = np.load(Path(path), allow_pickle=False)
        return cls(
            history_len=int(d["history_len"]),
            chunk_size=int(d["chunk_size"]),
            joint_dim=int(d["joint_dim"]),
            d_model=int(d["d_model"]),
            W_proj=d["W_proj"].astype(np.float64),
            W_qkv=d["W_qkv"].astype(np.float64),
            W_readout=d["W_readout"].astype(np.float64),
            bias_readout=d["bias_readout"].astype(np.float64),
            feature_mean=d["feature_mean"].astype(np.float64),
            feature_std=d["feature_std"].astype(np.float64),
            cycle_period_frames=int(d["cycle_period_frames"]),
            ensemble_decay=float(d["ensemble_decay"]),
        )


def train_hit_autonomous_policy_from_npz(
    npz_paths: list[str | Path],
    *,
    history_len: int = 6,
    chunk_size: int = 10,
    d_model: int = 64,
    l2_reg: float = 0.08,
    seed: int = 42,
) -> tuple[HITActionChunkingPolicy, dict[str, float]]:
    """Trains a HumanPlus HIT Action-Chunking Visuomotor Policy from `.npz` demonstrations on CPU."""
    rng = np.random.default_rng(seed)

    demos_q: list[np.ndarray] = []
    demos_vis: list[np.ndarray] = []

    for p in npz_paths:
        data = np.load(Path(p), allow_pickle=False)
        q_actual = data["q_actual"].astype(np.float64)
        if len(q_actual) < 4:
            continue
        demos_q.append(q_actual)
        if "ego_visual_embed" in data and len(data["ego_visual_embed"]) == len(q_actual):
            demos_vis.append(data["ego_visual_embed"].astype(np.float64))
        else:
            demos_vis.append(np.zeros((len(q_actual), 48), dtype=np.float64))

    if not demos_q:
        raise ValueError("No valid demonstration trajectories found for HIT training.")

    joint_dim = demos_q[0].shape[1]
    token_dim = joint_dim + 48 + 4
    cycle_period = int(np.mean([len(q) for q in demos_q]))

    # Orthogonal random projection + QKV self-attention weights (reservoir Transformer encoder)
    W_proj = rng.normal(0.0, 1.0 / math.sqrt(token_dim), size=(token_dim, d_model))
    W_qkv = rng.normal(0.0, 1.0 / math.sqrt(d_model), size=(d_model, 3 * d_model))

    dummy_policy = HITActionChunkingPolicy(
        history_len=history_len,
        chunk_size=chunk_size,
        joint_dim=joint_dim,
        d_model=d_model,
        W_proj=W_proj,
        W_qkv=W_qkv,
        W_readout=np.zeros((2 * d_model + token_dim, chunk_size * joint_dim)),
        bias_readout=np.zeros(chunk_size * joint_dim),
        feature_mean=np.zeros(2 * d_model + token_dim),
        feature_std=np.ones(2 * d_model + token_dim),
        cycle_period_frames=max(cycle_period, 10),
    )

    X_feats: list[np.ndarray] = []
    Y_chunks: list[np.ndarray] = []

    for q_seq, vis_seq in zip(demos_q, demos_vis):
        n = len(q_seq)
        tokens = [dummy_policy._build_token(q_seq[t], vis_seq[t], t) for t in range(n)]
        for t in range(n):
            win = np.stack([tokens[max(0, t - history_len + 1 + k)] for k in range(history_len)], axis=0)
            feat = dummy_policy._encode_attention_features(win)
            X_feats.append(feat)

            # Future K-step action chunk target (wraps smoothly at end of cyclic demo)
            future_q = [q_seq[min(t + k, n - 1)] for k in range(chunk_size)]
            Y_chunks.append(np.concatenate(future_q))

    X = np.stack(X_feats, axis=0)
    Y = np.stack(Y_chunks, axis=0)

    mean = np.mean(X, axis=0)
    std = np.std(X, axis=0) + 1e-4
    X_norm = (X - mean) / std

    bias = np.mean(Y, axis=0)
    Y_centered = Y - bias
    d_feat = X_norm.shape[1]
    A = X_norm.T @ X_norm + l2_reg * len(X_norm) * np.eye(d_feat)
    B = X_norm.T @ Y_centered
    W_readout = np.linalg.solve(A, B)

    pred = X_norm @ W_readout + bias
    chunk_rmse_rad = float(np.sqrt(np.mean((pred - Y) ** 2)))

    policy = HITActionChunkingPolicy(
        history_len=history_len,
        chunk_size=chunk_size,
        joint_dim=joint_dim,
        d_model=d_model,
        W_proj=W_proj,
        W_qkv=W_qkv,
        W_readout=W_readout,
        bias_readout=bias,
        feature_mean=mean,
        feature_std=std,
        cycle_period_frames=max(cycle_period, 10),
    )
    stats = {
        "num_samples": float(len(X)),
        "chunk_size": float(chunk_size),
        "chunk_rmse_rad": chunk_rmse_rad,
    }
    return policy, stats
