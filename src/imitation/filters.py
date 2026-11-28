"""Signal smoothing, soft-deadband trajectory generation, and kinematic safety filters."""

from __future__ import annotations

from dataclasses import dataclass
import math
import numpy as np


def _smoothing_factor(dt: float, cutoff: float) -> float:
    tau = 1.0 / (2.0 * math.pi * max(cutoff, 1e-6))
    return 1.0 / (1.0 + tau / max(dt, 1e-6))


class OneEuroFilter:
    """Vectorized One-Euro Filter (Casiez et al., 2012) with per-dimension adaptive cutoff support."""

    def __init__(
        self,
        min_cutoff: float = 0.9,
        beta: float = 0.35,
        d_cutoff: float = 1.0,
    ) -> None:
        self.min_cutoff = float(min_cutoff)
        self.beta = float(beta)
        self.d_cutoff = float(d_cutoff)
        self._x_prev: np.ndarray | None = None
        self._dx_prev: np.ndarray | None = None
        self._t_prev: float | None = None

    def reset(self) -> None:
        self._x_prev = None
        self._dx_prev = None
        self._t_prev = None

    def filter(
        self,
        x: np.ndarray,
        timestamp: float,
        confidence: np.ndarray | None = None,
    ) -> np.ndarray:
        x_arr = np.asarray(x, dtype=np.float64)
        if self._x_prev is None or self._t_prev is None:
            self._x_prev = x_arr.copy()
            self._dx_prev = np.zeros_like(x_arr)
            self._t_prev = float(timestamp)
            return x_arr.copy()

        dt = max(float(timestamp) - self._t_prev, 1e-4)
        self._t_prev = float(timestamp)

        dx = (x_arr - self._x_prev) / dt
        alpha_d = _smoothing_factor(dt, self.d_cutoff)
        dx_hat = alpha_d * dx + (1.0 - alpha_d) * self._dx_prev

        # Confidence-adaptive cutoff: lower cutoff when measurement confidence is weak
        conf_scale = 1.0
        if confidence is not None and confidence.shape == x_arr.shape:
            conf_scale = np.clip(0.35 + 0.65 * confidence, 0.35, 1.0)

        cutoff = (self.min_cutoff + self.beta * np.abs(dx_hat)) * conf_scale
        tau = 1.0 / (2.0 * math.pi * np.maximum(cutoff, 1e-6))
        alpha = 1.0 / (1.0 + tau / dt)

        x_hat = alpha * x_arr + (1.0 - alpha) * self._x_prev
        self._x_prev = x_hat.copy()
        self._dx_prev = dx_hat.copy()
        return x_hat


@dataclass
class SafetyReport:
    """Result of applying joint limits, soft deadband, and velocity/acceleration clamping."""

    q_desired_raw: np.ndarray
    q_filtered: np.ndarray
    q_safe: np.ndarray
    q_dot_safe: np.ndarray
    q_ddot_safe: np.ndarray
    clipped_joint_names: list[str]
    velocity_limited: bool
    acceleration_limited: bool

    @property
    def has_limit_warning(self) -> bool:
        return len(self.clipped_joint_names) > 0


class JointSafetyFilter:
    """Trajectory Generator & Kinematic Safety Filter.

    Replaces the harsh step deadband with a C1-continuous soft-threshold Shrinkage operator
    so small motions do not suffer staircase quantization while stationary micro-tremor is suppressed.
    """

    def __init__(
        self,
        joint_names: list[str],
        lower_limits: np.ndarray,
        upper_limits: np.ndarray,
        max_velocity: float = 6.5,
        max_acceleration: float = 45.0,
        margin_rad: float = 0.02,
        min_cutoff: float = 1.0,
        beta: float = 0.38,
        deadband_rad: float = 0.004,
    ) -> None:
        self.joint_names = list(joint_names)
        self.lower = np.asarray(lower_limits, dtype=np.float64)
        self.upper = np.asarray(upper_limits, dtype=np.float64)
        self.safe_lower = self.lower + margin_rad
        self.safe_upper = self.upper - margin_rad
        invalid = self.safe_lower > self.safe_upper
        self.safe_lower[invalid] = self.lower[invalid]
        self.safe_upper[invalid] = self.upper[invalid]

        self.max_velocity = float(max_velocity)
        self.max_acceleration = float(max_acceleration)
        self.deadband_rad = float(deadband_rad)
        self._one_euro = OneEuroFilter(min_cutoff=min_cutoff, beta=beta, d_cutoff=1.0)
        self._prev_q: np.ndarray | None = None
        self._prev_v: np.ndarray | None = None
        self._prev_t: float | None = None

    def reset(self, initial_q: np.ndarray | None = None) -> None:
        self._one_euro.reset()
        self._prev_q = None if initial_q is None else np.asarray(initial_q, dtype=np.float64).copy()
        self._prev_v = None if initial_q is None else np.zeros_like(self._prev_q)
        self._prev_t = None

    def apply(
        self,
        q_target: np.ndarray,
        timestamp: float,
        confidence: np.ndarray | None = None,
    ) -> SafetyReport:
        q_raw = np.asarray(q_target, dtype=np.float64)
        if not np.all(np.isfinite(q_raw)):
            q_raw = np.nan_to_num(
                q_raw,
                nan=0.0,
                posinf=0.0,
                neginf=0.0,
            )

        outside_mask = (q_raw < self.lower - 1e-3) | (q_raw > self.upper + 1e-3)
        clipped_names = [
            name for name, is_out in zip(self.joint_names, outside_mask) if bool(is_out)
        ]

        q_clipped = np.clip(q_raw, self.safe_lower, self.safe_upper)
        q_filtered = self._one_euro.filter(q_clipped, timestamp, confidence=confidence)

        vel_limited = False
        acc_limited = False

        if self._prev_q is None or self._prev_t is None:
            q_out = np.clip(q_filtered, self.safe_lower, self.safe_upper)
            self._prev_q = q_out.copy()
            self._prev_v = np.zeros_like(q_out)
            self._prev_t = float(timestamp)
            return SafetyReport(
                q_desired_raw=q_raw.copy(),
                q_filtered=q_filtered.copy(),
                q_safe=q_out,
                q_dot_safe=np.zeros_like(q_out),
                q_ddot_safe=np.zeros_like(q_out),
                clipped_joint_names=clipped_names,
                velocity_limited=False,
                acceleration_limited=False,
            )

        dt = max(float(timestamp) - self._prev_t, 1e-4)
        self._prev_t = float(timestamp)

        # Continuous soft-deadband shrinkage: delta_eff = sign(delta) * max(0, |delta| - db)
        # Prevents staircase jumps at the deadband boundary while keeping stationary jitter = 0
        delta = q_filtered - self._prev_q
        abs_delta = np.abs(delta)
        shrunk_delta = np.sign(delta) * np.maximum(0.0, abs_delta - self.deadband_rad)
        # Smoothly blend back to full delta once motion exceeds 3x deadband so steady tracking has zero offset
        blend = np.clip(abs_delta / max(3.0 * self.deadband_rad, 1e-6), 0.0, 1.0)
        q_smooth_target = self._prev_q + (1.0 - blend) * shrunk_delta + blend * delta

        v_desired = (q_smooth_target - self._prev_q) / dt
        dv = v_desired - self._prev_v
        max_dv = self.max_acceleration * dt
        if np.any(np.abs(dv) > max_dv):
            acc_limited = True
            v_desired = self._prev_v + np.clip(dv, -max_dv, max_dv)

        if np.any(np.abs(v_desired) > self.max_velocity):
            vel_limited = True
            v_desired = np.clip(v_desired, -self.max_velocity, self.max_velocity)

        q_out = np.clip(self._prev_q + v_desired * dt, self.safe_lower, self.safe_upper)
        v_actual = (q_out - self._prev_q) / dt
        a_actual = (v_actual - self._prev_v) / dt
        self._prev_v = v_actual.copy()
        self._prev_q = q_out.copy()

        return SafetyReport(
            q_desired_raw=q_raw.copy(),
            q_filtered=q_filtered.copy(),
            q_safe=q_out,
            q_dot_safe=v_actual,
            q_ddot_safe=a_actual,
            clipped_joint_names=clipped_names,
            velocity_limited=vel_limited,
            acceleration_limited=acc_limited,
        )
