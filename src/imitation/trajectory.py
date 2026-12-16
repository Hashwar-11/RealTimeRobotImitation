"""Online Adaptive Trajectory Generation, Discontinuity Classification, and Independent Safety Supervisor.

Maintains a continuous reference state (q_ref, v_ref, a_ref, j_ref) across irregular frame arrivals,
distinguishes genuine fast human movement from implausible target discontinuities / IK failures / occlusion jumps,
adapts dynamic responsiveness according to perception confidence and closed-loop tracking feedback,
and enforces hard kinematic safety limits (position, velocity, acceleration, jerk, NaN/Inf) independently.
"""

from __future__ import annotations

from dataclasses import dataclass, field
import math
import numpy as np


@dataclass
class TrajectoryStepResult:
    """Complete telemetry emitted by one step of AdaptiveTrajectoryGenerator + SafetySupervisor."""

    timestamp: float
    dt: float
    q_raw_ik: np.ndarray  # Raw IK target entering trajectory generator
    q_target_accepted: np.ndarray  # Sanitized & discontinuity-checked target
    q_ref: np.ndarray  # Continuous trajectory reference position
    v_ref: np.ndarray  # Continuous trajectory reference velocity (rad/s)
    a_ref: np.ndarray  # Continuous trajectory reference acceleration (rad/s^2)
    j_ref: np.ndarray  # Continuous trajectory reference jerk (rad/s^3)
    confidence: np.ndarray  # Per-joint effective confidence in [0, 1]
    replan_event: bool  # True when a genuine target reversal / large valid change triggered smooth replan
    rejected_target_event: bool  # True when an implausible target jump or invalid IK was rejected
    replan_joint_names: list[str] = field(default_factory=list)
    rejected_joint_names: list[str] = field(default_factory=list)
    clipped_joint_names: list[str] = field(default_factory=list)
    velocity_limited: bool = False
    acceleration_limited: bool = False
    jerk_limited: bool = False
    degradation_mode: str = "nominal"  # "nominal", "confidence_hold", or "neutral_relax"

    # Backward-compatible aliases with SafetyReport
    @property
    def q_desired_raw(self) -> np.ndarray:
        return self.q_raw_ik

    @property
    def q_filtered(self) -> np.ndarray:
        return self.q_ref

    @property
    def q_safe(self) -> np.ndarray:
        return self.q_ref

    @property
    def q_dot_safe(self) -> np.ndarray:
        return self.v_ref

    @property
    def q_ddot_safe(self) -> np.ndarray:
        return self.a_ref

    @property
    def has_limit_warning(self) -> bool:
        return len(self.clipped_joint_names) > 0


class SafetySupervisor:
    """Independent kinematic safety layer that cannot be overridden by adaptive or confidence heuristics.

    Enforces:
    - Numerical validity (NaN / Inf sanitization).
    - Hard joint position limits (with configurable soft buffer margin).
    - Per-joint maximum velocity limits (rad/s).
    - Per-joint maximum acceleration limits (rad/s^2).
    - Per-joint maximum jerk limits (rad/s^3).
    - Feedback anti-windup leash (prevents reference trajectory from running away when actuator is saturated).
    """

    def __init__(
        self,
        joint_names: list[str],
        lower_limits: np.ndarray,
        upper_limits: np.ndarray,
        max_velocities: np.ndarray,
        max_accelerations: np.ndarray,
        max_jerks: np.ndarray,
        margin_rad: float = 0.015,
        max_tracking_leash_rad: float = 0.65,
    ) -> None:
        self.joint_names = list(joint_names)
        self.lower = np.asarray(lower_limits, dtype=np.float64)
        self.upper = np.asarray(upper_limits, dtype=np.float64)
        self.safe_lower = self.lower + margin_rad
        self.safe_upper = self.upper - margin_rad
        invalid = self.safe_lower > self.safe_upper
        self.safe_lower[invalid] = self.lower[invalid]
        self.safe_upper[invalid] = self.upper[invalid]

        self.max_velocities = np.asarray(max_velocities, dtype=np.float64)
        self.max_accelerations = np.asarray(max_accelerations, dtype=np.float64)
        self.max_jerks = np.asarray(max_jerks, dtype=np.float64)
        self.max_tracking_leash_rad = float(max_tracking_leash_rad)

    def sanitize_target(
        self,
        q_raw: np.ndarray,
        q_fallback: np.ndarray,
        ik_valid: bool = True,
    ) -> tuple[np.ndarray, list[str], bool]:
        """Sanitizes non-finite or invalid IK targets and reports joints exceeding physical limits."""
        arr = np.asarray(q_raw, dtype=np.float64)
        non_finite = ~np.isfinite(arr)
        invalid_rejected = bool(np.any(non_finite) or not ik_valid)
        if np.any(non_finite):
            arr = np.where(non_finite, q_fallback, arr)
        if not ik_valid:
            arr = q_fallback.copy()

        outside_mask = (arr < self.lower - 1e-3) | (arr > self.upper + 1e-3)
        clipped_names = [
            name for name, is_out in zip(self.joint_names, outside_mask) if bool(is_out)
        ]
        q_clamped = np.clip(arr, self.safe_lower, self.safe_upper)
        return q_clamped, clipped_names, invalid_rejected

    def enforce_dynamics(
        self,
        q_prev: np.ndarray,
        v_prev: np.ndarray,
        a_prev: np.ndarray,
        q_candidate: np.ndarray,
        v_candidate: np.ndarray,
        dt: float,
        q_actual_feedback: np.ndarray | None = None,
    ) -> tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray, bool, bool, bool]:
        """Enforces independent jerk, acceleration, velocity, position, and feedback anti-windup constraints."""
        dt_safe = max(float(dt), 1e-4)

        # Desired velocity from candidate step
        v_des = (q_candidate - q_prev) / dt_safe

        # 0. Lookahead Position-Limit Braking Envelope (v_bound = sqrt(2 * a_max * dist_to_limit))
        # Ensures the joint decelerates smoothly BEFORE reaching safe_lower / safe_upper
        dist_to_upper = np.maximum(self.safe_upper - q_prev, 0.0)
        dist_to_lower = np.maximum(q_prev - self.safe_lower, 0.0)
        v_brake_upper = np.minimum(
            np.sqrt(2.0 * self.max_accelerations * dist_to_upper),
            dist_to_upper / dt_safe,
        )
        v_brake_lower = np.minimum(
            np.sqrt(2.0 * self.max_accelerations * dist_to_lower),
            dist_to_lower / dt_safe,
        )
        v_upper_env = np.minimum(self.max_velocities, v_brake_upper)
        v_lower_env = np.minimum(self.max_velocities, v_brake_lower)

        # 1. Velocity limit enforcement
        vel_exceed = (v_des > v_upper_env + 1e-6) | (v_des < -v_lower_env - 1e-6)
        vel_limited = bool(np.any(vel_exceed))
        v_des = np.clip(v_des, -v_lower_env, v_upper_env)

        # 2. Acceleration limit enforcement
        a_des = (v_des - v_prev) / dt_safe
        acc_exceed = np.abs(a_des) > self.max_accelerations + 1e-6
        acc_limited = bool(np.any(acc_exceed))
        a_des = np.clip(a_des, -self.max_accelerations, self.max_accelerations)

        # 3. Jerk limit enforcement
        j_des = (a_des - a_prev) / dt_safe
        jerk_exceed = np.abs(j_des) > self.max_jerks + 1e-6
        jerk_limited = bool(np.any(jerk_exceed))
        j_safe = np.clip(j_des, -self.max_jerks, self.max_jerks)

        a_safe = np.clip(a_prev + j_safe * dt_safe, -self.max_accelerations, self.max_accelerations)
        v_safe = np.clip(v_prev + a_safe * dt_safe, -v_lower_env, v_upper_env)
        q_safe = q_prev + v_safe * dt_safe

        # 4. Feedback anti-windup leash: prevent reference from running away if actual joint is blocked/saturated
        if q_actual_feedback is not None:
            q_act = np.asarray(q_actual_feedback, dtype=np.float64)
            q_safe = np.clip(
                q_safe,
                q_act - self.max_tracking_leash_rad,
                q_act + self.max_tracking_leash_rad,
            )

        # 5. Hard position limits & consistent acceleration/velocity clamping
        q_safe = np.clip(q_safe, self.safe_lower, self.safe_upper)
        v_final = np.clip((q_safe - q_prev) / dt_safe, -self.max_velocities, self.max_velocities)
        a_final = np.clip((v_final - v_prev) / dt_safe, -self.max_accelerations, self.max_accelerations)
        j_final = np.clip((a_final - a_prev) / dt_safe, -self.max_jerks, self.max_jerks)

        return q_safe, v_final, a_final, j_final, vel_limited, acc_limited, jerk_limited


class AdaptiveTrajectoryGenerator:
    """Feedback-Aware, Confidence-Adaptive, Jerk-Constrained Online Trajectory Generator.

    Replaces cascaded frame-by-frame low-pass filtering with a single continuous 3rd-order
    reference state `(q_ref, v_ref, a_ref, j_ref)` that:
    1. Never resets when a new camera frame arrives.
    2. Distinguishes genuine fast human motion from implausible target jumps / occlusion spikes.
    3. Adapts bandwidth and velocity/acceleration envelopes according to per-joint perception confidence.
    4. Uses actual simulated robot state (`q_actual`, `v_actual`) for anti-windup and recovery.
    5. Delegates final constraint enforcement to an independent `SafetySupervisor`.
    """

    def __init__(
        self,
        joint_names: list[str],
        lower_limits: np.ndarray,
        upper_limits: np.ndarray,
        *,
        neutral_q: np.ndarray | None = None,
        max_velocity: float | None = None,
        max_acceleration: float | None = None,
        max_jerk: float | None = None,
        margin_rad: float = 0.015,
        deadband_rad: float = 0.0035,
    ) -> None:
        self.joint_names = list(joint_names)
        self.n_joints = len(self.joint_names)
        self.lower = np.asarray(lower_limits, dtype=np.float64)
        self.upper = np.asarray(upper_limits, dtype=np.float64)
        self.neutral_q = (
            np.clip(0.5 * (self.lower + self.upper), self.lower, self.upper)
            if neutral_q is None
            else np.asarray(neutral_q, dtype=np.float64).copy()
        )
        self.deadband_rad = float(deadband_rad)
        # Per-joint-group soft deadband: distal finger & wrist joints experience higher monocular 3D depth noise
        self.deadband_vec = np.array(
            [
                max(self.deadband_rad, 0.0110)
                if "hand" in n
                else max(self.deadband_rad, 0.0065)
                if "wrist" in n
                else self.deadband_rad
                for n in self.joint_names
            ],
            dtype=np.float64,
        )

        # Group-specific kinematic & dynamic envelopes (Waist, Arm, Wrist, Finger)
        v_max = np.array(
            [
                3.5 if "waist" in n else 7.0 if ("shoulder" in n or "elbow" in n) else 9.0 if "wrist" in n else 11.0
                for n in self.joint_names
            ],
            dtype=np.float64,
        )
        a_max = np.array(
            [
                25.0 if "waist" in n else 55.0 if ("shoulder" in n or "elbow" in n) else 75.0 if "wrist" in n else 95.0
                for n in self.joint_names
            ],
            dtype=np.float64,
        )
        j_max = np.array(
            [
                600.0 if "waist" in n else 1400.0 if ("shoulder" in n or "elbow" in n) else 1800.0 if "wrist" in n else 2200.0
                for n in self.joint_names
            ],
            dtype=np.float64,
        )
        self.base_omega = np.array(
            [
                22.0 if "waist" in n else 30.0 if ("shoulder" in n or "elbow" in n) else 32.0 if "wrist" in n else 34.0
                for n in self.joint_names
            ],
            dtype=np.float64,
        )

        if max_velocity is not None:
            v_max[:] = float(max_velocity)
        if max_acceleration is not None:
            a_max[:] = float(max_acceleration)
        if max_jerk is not None:
            j_max[:] = float(max_jerk)

        self.supervisor = SafetySupervisor(
            joint_names=self.joint_names,
            lower_limits=self.lower,
            upper_limits=self.upper,
            max_velocities=v_max,
            max_accelerations=a_max,
            max_jerks=j_max,
            margin_rad=margin_rad,
        )

        # Continuous internal reference state
        self._q_ref: np.ndarray | None = None
        self._v_ref: np.ndarray | None = None
        self._a_ref: np.ndarray | None = None
        self._j_ref: np.ndarray | None = None
        self._q_target_prev: np.ndarray | None = None
        self._prev_t: float | None = None
        self._low_conf_duration: np.ndarray = np.zeros(self.n_joints, dtype=np.float64)
        self._was_degraded: np.ndarray = np.zeros(self.n_joints, dtype=bool)
        self._recovery_ramp: np.ndarray = np.ones(self.n_joints, dtype=np.float64)

        # Cumulative diagnostic counters
        self.total_replan_events: int = 0
        self.total_rejected_events: int = 0

    @property
    def max_velocity(self) -> float:
        return float(np.max(self.supervisor.max_velocities))

    @property
    def max_acceleration(self) -> float:
        return float(np.max(self.supervisor.max_accelerations))

    def reset(self, initial_q: np.ndarray | None = None, initial_t: float | None = None) -> None:
        if initial_q is None:
            self._q_ref = None
            self._v_ref = None
            self._a_ref = None
            self._j_ref = None
            self._q_target_prev = None
        else:
            q0 = np.clip(
                np.asarray(initial_q, dtype=np.float64),
                self.supervisor.safe_lower,
                self.supervisor.safe_upper,
            ).copy()
            self._q_ref = q0
            self._v_ref = np.zeros_like(q0)
            self._a_ref = np.zeros_like(q0)
            self._j_ref = np.zeros_like(q0)
            self._q_target_prev = q0.copy()
        self._prev_t = None if initial_t is None else float(initial_t)
        self._low_conf_duration[:] = 0.0
        self._was_degraded[:] = False
        self._recovery_ramp[:] = 1.0
        self.total_replan_events = 0
        self.total_rejected_events = 0

    def step(
        self,
        q_raw_ik: np.ndarray,
        timestamp: float,
        *,
        confidence: np.ndarray | None = None,
        q_actual: np.ndarray | None = None,
        v_actual: np.ndarray | None = None,
        ik_error_m: float = 0.0,
        occlusion_warning: bool = False,
    ) -> TrajectoryStepResult:
        """Advances the continuous reference trajectory toward `q_raw_ik` over elapsed time `dt`."""
        q_raw = np.asarray(q_raw_ik, dtype=np.float64)
        conf = (
            np.ones(self.n_joints, dtype=np.float64)
            if confidence is None
            else np.clip(np.asarray(confidence, dtype=np.float64), 0.0, 1.0)
        )
        if occlusion_warning and (confidence is None or float(np.mean(conf)) < 0.45):
            conf = np.minimum(conf, 0.25)

        fallback_q = self._q_ref if self._q_ref is not None else self.neutral_q
        ik_valid = bool(np.isfinite(ik_error_m) and ik_error_m < 0.22)
        q_sanitized, clipped_names, invalid_rejected = self.supervisor.sanitize_target(
            q_raw,
            fallback_q,
            ik_valid=ik_valid,
        )

        # First call initialization
        if self._q_ref is None or self._v_ref is None or self._a_ref is None or self._prev_t is None:
            self._q_ref = q_sanitized.copy()
            self._v_ref = np.zeros_like(q_sanitized)
            self._a_ref = np.zeros_like(q_sanitized)
            self._j_ref = np.zeros_like(q_sanitized)
            self._q_target_prev = q_sanitized.copy()
            self._prev_t = float(timestamp)
            return TrajectoryStepResult(
                timestamp=float(timestamp),
                dt=0.0,
                q_raw_ik=q_raw.copy(),
                q_target_accepted=q_sanitized.copy(),
                q_ref=self._q_ref.copy(),
                v_ref=self._v_ref.copy(),
                a_ref=self._a_ref.copy(),
                j_ref=self._j_ref.copy(),
                confidence=conf,
                replan_event=False,
                rejected_target_event=invalid_rejected,
                clipped_joint_names=clipped_names,
            )

        dt = float(np.clip(float(timestamp) - self._prev_t, 1e-4, 0.25))
        self._prev_t = float(timestamp)

        # ------------------------------------------------------------------
        # Phase 4 & 5: Target Discontinuity Detection vs. Genuine Fast Motion
        # ------------------------------------------------------------------
        assert self._q_target_prev is not None
        target_jump = q_sanitized - self._q_target_prev
        abs_jump = np.abs(target_jump)

        # Maximum physically plausible target step over dt (with 45% headroom + 0.28 rad fast-flick allowance)
        max_plausible_step = self.supervisor.max_velocities * dt * 1.45 + 0.28

        # A jump is classified as an IMPLAUSIBLE DISCONTINUITY if:
        #   (a) IK solver failed / NaN (`invalid_rejected`), OR
        #   (b) Target jumped faster than `max_plausible_step` while confidence is weak (< 0.55) or IK error is high (> 8cm), OR
        #   (c) Target jumped by an extreme instantaneous spike (> 2.2x plausible step and > 0.85 rad in one frame)
        implausible_mask = (
            (abs_jump > max_plausible_step) & ((conf < 0.55) | (ik_error_m > 0.08))
        ) | (abs_jump > np.maximum(2.2 * max_plausible_step, 0.85))
        if invalid_rejected:
            implausible_mask[:] = True

        rejected_names = [
            name for name, is_rej in zip(self.joint_names, implausible_mask) if bool(is_rej)
        ]
        rejected_event = len(rejected_names) > 0
        if rejected_event:
            self.total_rejected_events += 1

        # For rejected joints, clamp the target step softly toward the previous valid target
        safe_step = np.clip(target_jump, -0.25 * max_plausible_step, 0.25 * max_plausible_step)
        q_accepted = np.where(implausible_mask, self._q_target_prev + safe_step, q_sanitized)

        # Detect genuine fast motion / target reversal that requires smooth trajectory replanning
        # (Direction reversal while moving > 0.4 rad/s OR large valid target change > 0.18 rad)
        moving_fast = np.abs(self._v_ref) > 0.40
        reversed_dir = ((q_accepted - self._q_ref) * self._v_ref) < -0.02
        large_valid_change = (np.abs(q_accepted - self._q_target_prev) > 0.18) & (~implausible_mask) & (conf >= 0.55)
        replan_mask = (moving_fast & reversed_dir) | large_valid_change
        replan_names = [
            name for name, is_rep in zip(self.joint_names, replan_mask) if bool(is_rep)
        ]
        replan_event = len(replan_names) > 0
        if replan_event:
            self.total_replan_events += 1

        self._q_target_prev = q_accepted.copy()

        # ------------------------------------------------------------------
        # Phase 4: Confidence-Aware Bounded Degradation & Smooth Recovery
        # ------------------------------------------------------------------
        low_conf_mask = conf < 0.35
        self._low_conf_duration = np.where(low_conf_mask, self._low_conf_duration + dt, 0.0)

        # Stage A (0 < t <= 0.5s low confidence): hold last reliable reference and damp velocity
        # Stage B (t > 0.5s low confidence): smoothly glide toward neutral resting posture
        relax_Mask = self._low_conf_duration > 0.50
        hold_mask = low_conf_mask & (~relax_Mask)

        # When recovering from low-confidence degradation, ramp bandwidth smoothly over ~0.18s
        newly_recovered = self._was_degraded & (~low_conf_mask)
        self._recovery_ramp = np.where(newly_recovered, 0.35, np.minimum(1.0, self._recovery_ramp + dt * 5.0))
        self._was_degraded = low_conf_mask.copy()

        degradation_mode = "nominal"
        if np.any(relax_Mask):
            degradation_mode = "neutral_relax"
        elif np.any(hold_mask):
            degradation_mode = "confidence_hold"

        q_goal = q_accepted.copy()
        q_goal = np.where(hold_mask, self._q_ref, q_goal)
        # In neutral_relax, blend target smoothly toward neutral posture
        relax_alpha = np.clip((self._low_conf_duration - 0.50) / 1.2, 0.0, 1.0)
        q_goal = np.where(
            relax_Mask,
            (1.0 - relax_alpha) * self._q_ref + relax_alpha * self.neutral_q,
            q_goal,
        )
        # Keep _q_target_prev anchored to the actual degraded reference during low-confidence/occlusion
        # so the first valid frame after occlusion recovery is never misclassified as an implausible jump
        self._q_target_prev = np.where(low_conf_mask, q_goal, q_accepted).copy()

        # ------------------------------------------------------------------
        # Phase 2 & 3: Continuous Second/Third-Order Reference Trajectory Step
        # ------------------------------------------------------------------
        # C1-continuous per-joint soft-deadband around current reference to suppress stationary micro-tremor
        err = q_goal - self._q_ref
        abs_err = np.abs(err)
        db_vec = self.deadband_vec if self.deadband_rad > 0.0 else np.zeros_like(abs_err)
        shrunk_err = np.sign(err) * np.maximum(0.0, abs_err - db_vec)
        blend = np.clip(abs_err / np.maximum(3.0 * db_vec, 1e-6), 0.0, 1.0)
        eff_err = (1.0 - blend) * shrunk_err + blend * err

        # Confidence, speed & recovery-scaled natural frequency omega_eff
        conf_gain = np.clip(0.28 + 0.72 * (conf ** 1.2), 0.28, 1.0) * self._recovery_ramp
        speed_boost = 1.0 + np.clip(abs_err / 0.12, 0.0, 0.85) * (conf ** 1.5)
        omega = self.base_omega * conf_gain * speed_boost

        # Feedback-aware damping: if actual simulated joint lags behind reference, increase damping
        feedback_lag = np.zeros(self.n_joints, dtype=np.float64)
        if q_actual is not None:
            feedback_lag = np.abs(self._q_ref - np.asarray(q_actual, dtype=np.float64))
        damping_boost = 1.0 + np.clip(feedback_lag / 0.35, 0.0, 0.65)

        # Analytical critically-damped step toward q_eff_goal = _q_ref + eff_err
        exp_fac = np.exp(-omega * damping_boost * dt)
        e0 = -eff_err
        v0 = self._v_ref
        # On hold_mask, damp existing velocity smoothly to 0
        v0 = np.where(hold_mask, v0 * np.exp(-12.0 * dt), v0)

        w_eff = omega * damping_boost
        c1 = v0 + w_eff * e0
        e_next = (e0 + c1 * dt) * exp_fac
        v_cand = (v0 - w_eff * c1 * dt) * exp_fac
        q_cand = (self._q_ref + eff_err) + e_next

        # ------------------------------------------------------------------
        # Phase 6: Independent Safety Supervisor Enforcement
        # ------------------------------------------------------------------
        (
            q_safe,
            v_safe,
            a_safe,
            j_safe,
            vel_lim,
            acc_lim,
            jerk_lim,
        ) = self.supervisor.enforce_dynamics(
            q_prev=self._q_ref,
            v_prev=self._v_ref,
            a_prev=self._a_ref,
            q_candidate=q_cand,
            v_candidate=v_cand,
            dt=dt,
            q_actual_feedback=q_actual,
        )

        self._q_ref = q_safe.copy()
        self._v_ref = v_safe.copy()
        self._a_ref = a_safe.copy()
        self._j_ref = j_safe.copy()

        return TrajectoryStepResult(
            timestamp=float(timestamp),
            dt=dt,
            q_raw_ik=q_raw.copy(),
            q_target_accepted=q_accepted,
            q_ref=q_safe,
            v_ref=v_safe,
            a_ref=a_safe,
            j_ref=j_safe,
            confidence=conf,
            replan_event=replan_event,
            rejected_target_event=rejected_event,
            replan_joint_names=replan_names,
            rejected_joint_names=rejected_names,
            clipped_joint_names=clipped_names,
            velocity_limited=vel_lim,
            acceleration_limited=acc_lim,
            jerk_limited=jerk_lim,
            degradation_mode=degradation_mode,
        )

    def apply(
        self,
        q_target: np.ndarray,
        timestamp: float,
        confidence: np.ndarray | None = None,
        *,
        q_actual: np.ndarray | None = None,
        v_actual: np.ndarray | None = None,
        ik_error_m: float = 0.0,
        occlusion_warning: bool = False,
    ) -> TrajectoryStepResult:
        """Backward-compatible alias for `step()`."""
        return self.step(
            q_target,
            timestamp,
            confidence=confidence,
            q_actual=q_actual,
            v_actual=v_actual,
            ik_error_m=ik_error_m,
            occlusion_warning=occlusion_warning,
        )
