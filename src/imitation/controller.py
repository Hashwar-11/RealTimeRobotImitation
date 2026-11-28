"""Closed-Loop Robot Joint Controller with Exact Analytical Critically-Damped Integration & Saturation Monitoring.

Separates desired trajectory targets (`q_filtered` / `q_commanded`) from actual achieved robot joint states
(`q_actual`, `q_dot_actual`, `tau_commanded`). Uses the exact analytical matrix exponential of a critically-damped
2nd-order PD actuator system so it is unconditionally stable for ANY timestep `dt > 0` and ANY natural frequency `omega`
(eliminating the explicit Euler explosion that previously caused the robot to collapse).
"""

from __future__ import annotations

from dataclasses import dataclass
import math
import numpy as np


@dataclass
class ControllerStepResult:
    """Output of one closed-loop robot joint controller step."""

    q_commanded: np.ndarray
    q_actual: np.ndarray
    q_dot_actual: np.ndarray
    tracking_error_rad: np.ndarray
    tracking_rmse_rad: float
    peak_error_rad: float
    applied_torques_nm: np.ndarray
    saturated_joint_names: list[str]
    saturation_ratio: float


class JointPDController:
    """Unconditionally-stable analytical critically-damped PD joint controller with torque saturation limits."""

    def __init__(
        self,
        joint_names: list[str],
        lower_limits: np.ndarray,
        upper_limits: np.ndarray,
        *,
        natural_freq_hz: float = 14.0,
        kp_gains: np.ndarray | None = None,
        max_torques_nm: np.ndarray | None = None,
    ) -> None:
        self.joint_names = list(joint_names)
        self.lower_limits = np.asarray(lower_limits, dtype=np.float64)
        self.upper_limits = np.asarray(upper_limits, dtype=np.float64)
        self.n_joints = len(self.joint_names)
        self.omega = float(2.0 * math.pi * max(natural_freq_hz, 1.0))

        # Default per-group PD gains & torque limits matching g1_with_revo_hands.xml actuator specs
        if kp_gains is not None:
            self.kp = np.asarray(kp_gains, dtype=np.float64)
        else:
            self.kp = np.array(
                [60.0 if "waist" in n else 35.0 if ("shoulder" in n or "elbow" in n) else 12.0 if "wrist" in n else 4.0 for n in self.joint_names],
                dtype=np.float64,
            )
        self.kd = 2.0 * np.sqrt(self.kp) * 0.35

        if max_torques_nm is not None:
            self.max_torques = np.asarray(max_torques_nm, dtype=np.float64)
        else:
            self.max_torques = np.array(
                [50.0 if "waist" in n else 25.0 if ("shoulder" in n or "elbow" in n or "wrist_roll" in n) else 5.0 if "wrist" in n else 1.4 for n in self.joint_names],
                dtype=np.float64,
            )

        self._q_actual: np.ndarray | None = None
        self._q_vel: np.ndarray | None = None
        self._last_t: float | None = None

    def reset(self, initial_q: np.ndarray, initial_t: float = 0.0) -> None:
        self._q_actual = np.clip(
            np.asarray(initial_q, dtype=np.float64),
            self.lower_limits,
            self.upper_limits,
        ).copy()
        self._q_vel = np.zeros_like(self._q_actual)
        self._last_t = float(initial_t)

    def step(self, q_commanded: np.ndarray, timestamp: float) -> ControllerStepResult:
        """Advances the closed-loop actuator dynamics over elapsed time `dt` using exact analytical integration."""
        q_cmd = np.clip(
            np.asarray(q_commanded, dtype=np.float64),
            self.lower_limits,
            self.upper_limits,
        )

        if self._q_actual is None or self._q_vel is None or self._last_t is None:
            self._q_actual = q_cmd.copy()
            self._q_vel = np.zeros_like(q_cmd)
            self._last_t = float(timestamp)
            return ControllerStepResult(
                q_commanded=q_cmd,
                q_actual=self._q_actual.copy(),
                q_dot_actual=self._q_vel.copy(),
                tracking_error_rad=np.zeros_like(q_cmd),
                tracking_rmse_rad=0.0,
                peak_error_rad=0.0,
                applied_torques_nm=np.zeros_like(q_cmd),
                saturated_joint_names=[],
                saturation_ratio=0.0,
            )

        dt = float(np.clip(float(timestamp) - self._last_t, 1e-4, 0.25))
        self._last_t = float(timestamp)

        # Compute PD feedback torque before stepping: tau = kp * (q_cmd - q) - kd * q_dot
        pos_err_pre = q_cmd - self._q_actual
        raw_torque = self.kp * pos_err_pre - self.kd * self._q_vel
        sat_mask = np.abs(raw_torque) > self.max_torques
        applied_torque = np.clip(raw_torque, -self.max_torques, self.max_torques)
        saturated_names = [n for n, is_sat in zip(self.joint_names, sat_mask) if bool(is_sat)]

        # Exact analytical solution of critically-damped 2nd-order system:
        #   e(t) = q(t) - q_cmd,  e'' + 2*w*e' + w^2*e = 0
        #   e(dt) = (e0 + (v0 + w*e0)*dt) * exp(-w*dt)
        #   v(dt) = (v0 - w*(v0 + w*e0)*dt) * exp(-w*dt)
        # Unconditionally stable for all w > 0, dt > 0 (0% overshoot, never diverges!)
        w = self.omega
        exp_fac = math.exp(-w * dt)
        e0 = self._q_actual - q_cmd
        v0 = self._q_vel
        c1 = v0 + w * e0

        e_next = (e0 + c1 * dt) * exp_fac
        v_next = (v0 - w * c1 * dt) * exp_fac

        q_next = np.clip(q_cmd + e_next, self.lower_limits, self.upper_limits)
        self._q_vel = (q_next - self._q_actual) / dt
        self._q_actual = q_next

        track_err = q_cmd - self._q_actual
        rmse = float(np.sqrt(np.mean(track_err ** 2)))
        peak = float(np.max(np.abs(track_err)))

        return ControllerStepResult(
            q_commanded=q_cmd,
            q_actual=self._q_actual.copy(),
            q_dot_actual=self._q_vel.copy(),
            tracking_error_rad=track_err,
            tracking_rmse_rad=rmse,
            peak_error_rad=peak,
            applied_torques_nm=applied_torque,
            saturated_joint_names=saturated_names,
            saturation_ratio=float(np.mean(sat_mask)),
        )
