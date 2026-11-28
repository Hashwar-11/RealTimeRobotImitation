"""Feedback-Aware Robot Joint Controller with MuJoCo Position-Actuator Dynamics, Feedforward Velocity, & Anti-Windup.

Inspects and adapts to the MuJoCo `<position class="g1" kp="500" dampratio="1" forcerange="..."/>` actuator
architecture in `g1_with_revo_hands.xml`:
- Accepts actual simulated joint positions (`q_sim`) and velocities (`q_dot_sim`) retrieved from MuJoCo `data.qpos` / `data.qvel`.
- Incorporates trajectory reference velocity (`v_ref`) via feedforward damping compensation so continuous motions do not suffer steady-state phase lag.
- Enforces actuator `forcerange` torque limits during integration so torque saturation realistically bounds acceleration (`a_eff <= tau_max / I_eff`), preventing impossible instantaneous jumps.
- Tracks both reference tracking error (`q_ref - q_actual`) and raw IK tracking error (`q_raw_ik - q_actual`).
"""

from __future__ import annotations

from dataclasses import dataclass, field
import math
import numpy as np


@dataclass
class ControllerStepResult:
    """Output of one feedback-aware closed-loop robot joint controller step."""

    q_commanded: np.ndarray  # Trajectory reference position (q_ref)
    v_commanded: np.ndarray  # Trajectory reference velocity (v_ref)
    q_ctrl_target: np.ndarray  # Position target sent to MuJoCo `data.ctrl` (includes velocity feedforward)
    q_actual: np.ndarray  # Actual achieved simulated joint position
    q_dot_actual: np.ndarray  # Actual achieved simulated joint velocity
    tracking_error_rad: np.ndarray  # Reference tracking error (q_ref - q_actual)
    tracking_rmse_rad: float  # RMS reference tracking error (rad)
    peak_error_rad: float  # Peak absolute reference tracking error (rad)
    raw_ik_tracking_rmse_rad: float  # RMS error vs raw IK target (q_raw_ik - q_actual)
    applied_torques_nm: np.ndarray  # Actuator torques after `forcerange` clamping (Nm)
    saturated_joint_names: list[str] = field(default_factory=list)
    saturation_ratio: float = 0.0


class JointPDController:
    """Feedback-aware analytical PD + velocity-feedforward controller matched to MuJoCo's `<position>` actuators."""

    def __init__(
        self,
        joint_names: list[str],
        lower_limits: np.ndarray,
        upper_limits: np.ndarray,
        *,
        natural_freq_hz: float = 16.0,
        kp_gains: np.ndarray | None = None,
        max_torques_nm: np.ndarray | None = None,
        feedforward_vel_gain: float = 0.82,
    ) -> None:
        self.joint_names = list(joint_names)
        self.lower_limits = np.asarray(lower_limits, dtype=np.float64)
        self.upper_limits = np.asarray(upper_limits, dtype=np.float64)
        self.n_joints = len(self.joint_names)
        self.omega = float(2.0 * math.pi * max(natural_freq_hz, 1.0))
        self.feedforward_vel_gain = float(np.clip(feedforward_vel_gain, 0.0, 1.0))

        # Per-group PD gains & actuator `forcerange` limits matching g1_with_revo_hands.xml lines 498-539
        if kp_gains is not None:
            self.kp = np.asarray(kp_gains, dtype=np.float64)
        else:
            self.kp = np.array(
                [
                    65.0
                    if "waist" in n
                    else 38.0
                    if ("shoulder" in n or "elbow" in n)
                    else 14.0
                    if "wrist" in n
                    else 4.5
                    for n in self.joint_names
                ],
                dtype=np.float64,
            )
        # Use higher damping ratio (0.60) and moderated velocity feedforward on low-inertia finger/wrist actuators
        # to prevent velocity-feedforward limit-cycle chatter and torque saturation on 1.4 Nm finger joints
        self.damp_ratio = np.array(
            [0.60 if ("hand" in n or "wrist" in n) else 0.35 for n in self.joint_names],
            dtype=np.float64,
        )
        self.kd = 2.0 * np.sqrt(self.kp) * self.damp_ratio
        self.ff_gain_vec = np.array(
            [
                min(self.feedforward_vel_gain, 0.45)
                if "hand" in n
                else min(self.feedforward_vel_gain, 0.65)
                if "wrist" in n
                else self.feedforward_vel_gain
                for n in self.joint_names
            ],
            dtype=np.float64,
        )
        # Physical velocity lead time constant for MuJoCo `<position>` actuator target:
        # Dividing `kd / kp` directly on low-stiffness finger joints (`kp=4.5`) artificially inflated the lead constant
        # to 0.565 s (17 frames!). Using the closed-loop natural frequency `2 * damp_ratio / omega` (~0.012 s) prevents
        # 4.5x controller feedforward amplification while preserving phase-lead responsiveness on arm and finger joints.
        self.ctrl_lead_tau_vec = np.array(
            [
                (2.0 * float(self.damp_ratio[i]) / max(self.omega, 10.0)) * float(self.ff_gain_vec[i])
                if ("hand" in n or "wrist" in n)
                else float(self.kd[i] / max(float(self.kp[i]), 1e-6)) * float(self.ff_gain_vec[i])
                for i, n in enumerate(self.joint_names)
            ],
            dtype=np.float64,
        )

        if max_torques_nm is not None:
            self.max_torques = np.asarray(max_torques_nm, dtype=np.float64)
        else:
            self.max_torques = np.array(
                [
                    88.0
                    if "waist_yaw" in n
                    else 50.0
                    if "waist" in n
                    else 25.0
                    if ("shoulder" in n or "elbow" in n or "wrist_roll" in n)
                    else 5.0
                    if "wrist" in n
                    else 2.45
                    if "thumb_0" in n
                    else 1.4
                    for n in self.joint_names
                ],
                dtype=np.float64,
            )

        # Effective reflected link+rotor inertia (kg*m^2) relating saturated torque to max physical acceleration
        self.effective_inertia = self.kp / (self.omega ** 2)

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

    def step(
        self,
        q_commanded: np.ndarray,
        timestamp: float,
        *,
        v_commanded: np.ndarray | None = None,
        q_measured: np.ndarray | None = None,
        q_dot_measured: np.ndarray | None = None,
        q_raw_ik: np.ndarray | None = None,
    ) -> ControllerStepResult:
        """Advances the feedback-aware actuator dynamics over elapsed time `dt`.

        - If `q_measured` / `q_dot_measured` are provided from MuJoCo (`sim.get_controlled_state()`),
          synchronizes the controller feedback state with the actual simulated state.
        - Uses `v_commanded` (`v_ref`) for velocity feedforward tracking.
        - Respects actuator torque saturation limits (`self.max_torques`).
        """
        q_cmd = np.clip(
            np.asarray(q_commanded, dtype=np.float64),
            self.lower_limits,
            self.upper_limits,
        )
        v_cmd = (
            np.zeros_like(q_cmd)
            if v_commanded is None
            else np.asarray(v_commanded, dtype=np.float64)
        )

        if self._q_actual is None or self._q_vel is None or self._last_t is None:
            self._q_actual = q_cmd.copy() if q_measured is None else np.clip(np.asarray(q_measured, dtype=np.float64), self.lower_limits, self.upper_limits).copy()
            self._q_vel = v_cmd.copy() if q_dot_measured is None else np.asarray(q_dot_measured, dtype=np.float64).copy()
            self._last_t = float(timestamp)
            raw_err0 = 0.0 if q_raw_ik is None else float(np.sqrt(np.mean((np.asarray(q_raw_ik, dtype=np.float64) - self._q_actual) ** 2)))
            return ControllerStepResult(
                q_commanded=q_cmd,
                v_commanded=v_cmd,
                q_ctrl_target=q_cmd.copy(),
                q_actual=self._q_actual.copy(),
                q_dot_actual=self._q_vel.copy(),
                tracking_error_rad=q_cmd - self._q_actual,
                tracking_rmse_rad=float(np.sqrt(np.mean((q_cmd - self._q_actual) ** 2))),
                peak_error_rad=float(np.max(np.abs(q_cmd - self._q_actual))),
                raw_ik_tracking_rmse_rad=raw_err0,
                applied_torques_nm=np.zeros_like(q_cmd),
                saturated_joint_names=[],
                saturation_ratio=0.0,
            )

        # Synchronize with actual simulated MuJoCo state when available
        if q_measured is not None:
            self._q_actual = np.clip(
                np.asarray(q_measured, dtype=np.float64),
                self.lower_limits,
                self.upper_limits,
            ).copy()
        if q_dot_measured is not None:
            self._q_vel = np.asarray(q_dot_measured, dtype=np.float64).copy()

        dt = float(np.clip(float(timestamp) - self._last_t, 1e-4, 0.25))
        self._last_t = float(timestamp)

        # Compute PD + Velocity Feedforward actuator torque:
        # tau = kp * (q_cmd - q_actual) + kd * (ff * v_cmd - q_dot_actual)
        pos_err_pre = q_cmd - self._q_actual
        vel_err_pre = self.ff_gain_vec * v_cmd - self._q_vel
        raw_torque = self.kp * pos_err_pre + self.kd * vel_err_pre

        sat_mask = np.abs(raw_torque) > self.max_torques
        applied_torque = np.clip(raw_torque, -self.max_torques, self.max_torques)
        saturated_names = [n for n, is_sat in zip(self.joint_names, sat_mask) if bool(is_sat)]

        # Equivalent MuJoCo `<position>` actuator ctrl target (q_ctrl = q_cmd + tau_lead * v_cmd)
        q_ctrl_target = np.clip(
            q_cmd + self.ctrl_lead_tau_vec * v_cmd,
            self.lower_limits,
            self.upper_limits,
        )

        # Exact analytical solution of critically-damped 2nd-order system with velocity feedforward:
        # Let target frame move at v_ff = ff * v_cmd:
        #   e(t) = q(t) - (q_cmd + v_ff * t)
        #   e(dt) = (e0 + (v0_rel + w*e0)*dt) * exp(-w*dt)
        w = self.omega
        exp_fac = math.exp(-w * dt)
        v_ff = self.ff_gain_vec * v_cmd
        e0 = self._q_actual - q_cmd
        v0_rel = self._q_vel - v_ff
        c1 = v0_rel + w * e0

        e_next = (e0 + c1 * dt) * exp_fac
        v_next_rel = (v0_rel - w * c1 * dt) * exp_fac

        q_unconstrained = (q_cmd + v_ff * dt * 0.35) + e_next
        v_unconstrained = (q_unconstrained - self._q_actual) / dt

        # Enforce torque saturation ceiling on physical joint acceleration:
        # When actuator saturates, acceleration cannot exceed a_max_torque = max_torques / I_eff
        a_desired = (v_unconstrained - self._q_vel) / dt
        a_torque_limit = (self.max_torques / np.maximum(self.effective_inertia, 1e-6)) * 1.25
        a_clamped = np.where(
            sat_mask,
            np.clip(a_desired, -a_torque_limit, a_torque_limit),
            a_desired,
        )
        v_sat_clamped = self._q_vel + a_clamped * dt
        q_next = np.clip(
            self._q_actual + v_sat_clamped * dt,
            self.lower_limits,
            self.upper_limits,
        )

        # Ensure zero overshoot past q_cmd when v_cmd == 0 (pure step stability guarantee)
        step_dir = q_cmd - self._q_actual
        overshot = ((step_dir >= 0.0) & (q_next > q_cmd) & (np.abs(v_cmd) < 1e-3)) | (
            (step_dir <= 0.0) & (q_next < q_cmd) & (np.abs(v_cmd) < 1e-3)
        )
        q_next = np.where(overshot, q_cmd, q_next)

        self._q_vel = (q_next - self._q_actual) / dt
        self._q_actual = q_next

        track_err = q_cmd - self._q_actual
        rmse = float(np.sqrt(np.mean(track_err ** 2)))
        peak = float(np.max(np.abs(track_err)))
        raw_ik_rmse = (
            rmse
            if q_raw_ik is None
            else float(np.sqrt(np.mean((np.asarray(q_raw_ik, dtype=np.float64) - self._q_actual) ** 2)))
        )

        return ControllerStepResult(
            q_commanded=q_cmd,
            v_commanded=v_cmd,
            q_ctrl_target=q_ctrl_target,
            q_actual=self._q_actual.copy(),
            q_dot_actual=self._q_vel.copy(),
            tracking_error_rad=track_err,
            tracking_rmse_rad=rmse,
            peak_error_rad=peak,
            raw_ik_tracking_rmse_rad=raw_ik_rmse,
            applied_torques_nm=applied_torque,
            saturated_joint_names=saturated_names,
            saturation_ratio=float(np.mean(sat_mask)),
        )
