"""Automated Motion Reliability Benchmarking and Stress Testing System for RealTimeRobotImitation.

Evaluates the actual performance, robustness, safety, and responsiveness of:
  1. Current Pipeline: `AdaptiveTrajectoryGenerator` (with `SafetySupervisor`) + feedback-aware `JointPDController` (`feedforward_vel_gain=0.82`)
  2. Baseline Pipeline: `JointSafetyFilter` (One-Euro + soft deadband + vel/acc clamping) + baseline `JointPDController` (`feedforward_vel_gain=0.0`)

Executes 15 deterministic, webcam-free, MuJoCo-backed benchmark scenarios:
  1. stationary_target_tracking
  2. slow_continuous_motion
  3. fast_feasible_motion
  4. rapid_target_direction_reversal
  5. repeated_oscillatory_movement
  6. sudden_target_displacement
  7. noisy_target_signals
  8. low_perception_confidence
  9. temporary_target_loss
  10. long_frame_intervals
  11. irregular_frame_intervals
  12. joint_limit_proximity
  13. controller_saturation
  14. recovery_after_disturbances
  15. invalid_numerical_inputs

Strictly distinguishes:
  - Raw IK / Input Target (`q_target_raw`)
  - Generated Reference State (`q_ref`, `v_ref`)
  - Actuator Command Target (`q_ctrl_target`)
  - Actual Simulated MuJoCo State (`q_sim`, `q_dot_sim` retrieved via `sim.get_controlled_state()`)
"""

from __future__ import annotations

import csv
from dataclasses import asdict, dataclass, field
import json
import math
from pathlib import Path
import time
import numpy as np

from imitation.controller import JointPDController
from imitation.filters import JointSafetyFilter
from imitation.retargeting import UnitreeG1Retargeter
from imitation.sim import UnitreeG1Simulator
from imitation.trajectory import AdaptiveTrajectoryGenerator


@dataclass
class ScenarioStepInput:
    """Single deterministic input sample fed into a benchmark scenario step."""

    timestamp: float
    q_target_raw: np.ndarray  # Raw IK / command input (may contain noise, spikes, or NaN/Inf)
    q_ground_truth: np.ndarray  # True underlying intended physical joint position
    confidence: np.ndarray  # Per-joint confidence in [0, 1]
    ik_error_m: float = 0.005
    occlusion_warning: bool = False
    is_valid_movement: bool = True  # True if motion is physically valid; False if injected glitch/NaN/disturbance
    is_disturbance_active: bool = False  # True during active disturbance/occlusion window


@dataclass
class ScenarioMetricsResult:
    """Structured quantitative evaluation metrics for a single scenario & controller mode."""

    scenario_id: int
    scenario_name: str
    controller_mode: str  # "adaptive_current" or "legacy_baseline"
    num_frames: int
    passed: bool
    failure_reasons: list[str] = field(default_factory=list)

    # Position tracking error: Reference vs Actual Simulator State (q_ref vs q_sim)
    ref_vs_sim_rms_error_rad: float = 0.0
    ref_vs_sim_mean_error_rad: float = 0.0
    ref_vs_sim_peak_error_rad: float = 0.0

    # Position tracking error: Ground-Truth Intended Target vs Actual Simulator State (q_gt vs q_sim)
    target_vs_sim_rms_error_rad: float = 0.0
    target_vs_sim_mean_error_rad: float = 0.0
    target_vs_sim_peak_error_rad: float = 0.0

    # Velocity tracking error: Reference Velocity vs Actual Simulator Velocity (v_ref vs q_dot_sim)
    vel_ref_vs_sim_rms_error_rad_s: float = 0.0
    vel_ref_vs_sim_peak_error_rad_s: float = 0.0

    # Stationary & smoothness metrics
    stationary_jitter_rad: float = 0.0
    mean_sim_jerk_rad_s3: float = 0.0

    # Constraint violations (measured on both generated reference and actual simulator state)
    position_limit_violations: int = 0
    velocity_limit_violations: int = 0
    acceleration_limit_violations: int = 0
    jerk_limit_violations: int = 0
    numerical_safety_incidents_unhandled: int = 0  # Non-finite values reaching q_ref or q_sim
    numerical_faults_injected_and_caught: int = 0

    # Actuator & target rejection diagnostics
    controller_saturation_frequency: float = 0.0  # Fraction of joint-steps where torque saturated [0, 1]
    target_rejection_count: int = 0
    target_rejection_frequency: float = 0.0  # Fraction of frames with a rejected target jump [0, 1]
    false_rejection_count: int = 0
    false_rejection_rate: float = 0.0  # Fraction of valid-movement frames falsely rejected [0, 1]
    replan_count: int = 0

    # Recovery & timing diagnostics
    recovery_time_s: float = 0.0
    recovered_after_disturbance: bool = True
    median_step_latency_ms: float = 0.0
    p95_step_latency_ms: float = 0.0
    p99_step_latency_ms: float = 0.0
    mean_step_latency_ms: float = 0.0
    timing_jitter_s: float = 0.0  # Std dev of scenario frame intervals dt


@dataclass
class AggregateBenchmarkReport:
    """Complete benchmark suite output across all 15 scenarios for current vs baseline controllers."""

    seed: int
    total_scenarios: int
    passed_scenarios_current: int
    failed_scenarios_current: int
    passed_scenarios_baseline: int
    failed_scenarios_baseline: int
    current_results: list[ScenarioMetricsResult]
    baseline_results: list[ScenarioMetricsResult]
    aggregate_current: dict[str, float]
    aggregate_baseline: dict[str, float]
    weakest_scenarios: list[dict[str, object]]


def _select_active_joint_indices(joint_names: list[str]) -> list[int]:
    """Selects representative joints across waist, bilateral arms, wrists, and 5-finger hands."""
    preferred = [
        "waist_yaw_joint",
        "waist_pitch_joint",
        "left_shoulder_pitch_joint",
        "left_shoulder_roll_joint",
        "left_elbow_joint",
        "left_wrist_roll_joint",
        "left_wrist_pitch_joint",
        "left_hand_thumb_1_joint",
        "left_hand_index_0_joint",
        "left_hand_middle_0_joint",
        "right_shoulder_pitch_joint",
        "right_elbow_joint",
        "right_hand_index_0_joint",
    ]
    return [joint_names.index(n) for n in preferred if n in joint_names]


def build_benchmark_scenarios(
    joint_names: list[str],
    lower_limits: np.ndarray,
    upper_limits: np.ndarray,
    neutral_q: np.ndarray,
    *,
    seed: int = 42,
) -> list[tuple[int, str, list[ScenarioStepInput], dict[str, float]]]:
    """Constructs all 15 deterministic benchmark scenarios with explicit pass/fail criteria."""
    rng = np.random.default_rng(seed)
    n_j = len(joint_names)
    active_idxs = _select_active_joint_indices(joint_names)
    safe_low = lower_limits + 0.02
    safe_high = upper_limits - 0.02
    mid_q = np.clip(neutral_q.copy(), safe_low + 0.05, safe_high - 0.05)

    # Direction vector across active joints that stays strictly inside [safe_low, safe_high]
    amp_vec = np.zeros(n_j, dtype=np.float64)
    for k, idx in enumerate(active_idxs):
        room_up = safe_high[idx] - mid_q[idx]
        room_dn = mid_q[idx] - safe_low[idx]
        avail = min(room_up, room_dn)
        if avail > 0.05:
            amp_vec[idx] = min(0.40, avail * 0.75) * (1.0 if k % 2 == 0 else -1.0)
        else:
            # One-sided joint (e.g. finger joint in [0, 1.57])
            amp_vec[idx] = (0.35 if room_up >= room_dn else -0.35)

    scenarios: list[tuple[int, str, list[ScenarioStepInput], dict[str, float]]] = []
    dt_nom = 1.0 / 30.0

    # ------------------------------------------------------------------
    # 1. Stationary target tracking
    # ------------------------------------------------------------------
    steps_1: list[ScenarioStepInput] = []
    for i in range(60):
        t = i * dt_nom
        # Sub-deadband sensor micro-tremor (1.2 mrad std)
        noise = np.zeros(n_j, dtype=np.float64)
        noise[active_idxs] = rng.normal(0.0, 0.0012, size=len(active_idxs))
        q_raw = np.clip(mid_q + noise, safe_low, safe_high)
        steps_1.append(ScenarioStepInput(t, q_raw, mid_q.copy(), np.ones(n_j)))
    scenarios.append((
        1,
        "stationary_target_tracking",
        steps_1,
        {"max_target_rms_rad": 0.005, "max_stationary_jitter_rad": 0.001, "max_false_rejection_rate": 0.0},
    ))

    # ------------------------------------------------------------------
    # 2. Slow continuous motion
    # ------------------------------------------------------------------
    steps_2: list[ScenarioStepInput] = []
    for i in range(90):
        t = i * dt_nom
        phase = 0.5 * (1.0 - math.cos(math.pi * min(t / 2.5, 1.0)))
        q_gt = np.clip(mid_q + phase * amp_vec, safe_low, safe_high)
        steps_2.append(ScenarioStepInput(t, q_gt.copy(), q_gt, np.ones(n_j)))
    scenarios.append((
        2,
        "slow_continuous_motion",
        steps_2,
        {"max_target_rms_rad": 0.035, "max_ref_rms_rad": 0.020, "max_false_rejection_rate": 0.0},
    ))

    # ------------------------------------------------------------------
    # 3. Fast but physically feasible motion
    # ------------------------------------------------------------------
    steps_3: list[ScenarioStepInput] = []
    for i in range(90):
        t = i * dt_nom
        # Fast 1.4 Hz smooth wave within velocity limits (~3.5 rad/s peak)
        wave = math.sin(2.0 * math.pi * 1.4 * t)
        q_gt = np.clip(mid_q + wave * amp_vec, safe_low, safe_high)
        steps_3.append(ScenarioStepInput(t, q_gt.copy(), q_gt, np.ones(n_j)))
    scenarios.append((
        3,
        "fast_feasible_motion",
        steps_3,
        {"max_target_rms_rad": 0.12, "max_ref_rms_rad": 0.06, "max_false_rejection_rate": 0.02},
    ))

    # ------------------------------------------------------------------
    # 4. Rapid target direction reversal
    # ------------------------------------------------------------------
    steps_4: list[ScenarioStepInput] = []
    for i in range(90):
        t = i * dt_nom
        # Triangle wave with sharp direction reversals at frames 22, 45, 67
        period = 1.5
        tri = (2.0 / math.pi) * math.asin(math.sin(2.0 * math.pi * t / period))
        q_gt = np.clip(mid_q + 1.15 * tri * amp_vec, safe_low, safe_high)
        steps_4.append(ScenarioStepInput(t, q_gt.copy(), q_gt, np.ones(n_j)))
    scenarios.append((
        4,
        "rapid_target_direction_reversal",
        steps_4,
        {"max_target_rms_rad": 0.12, "max_ref_rms_rad": 0.06, "max_false_rejection_rate": 0.02},
    ))

    # ------------------------------------------------------------------
    # 5. Repeated oscillatory movement
    # ------------------------------------------------------------------
    steps_5: list[ScenarioStepInput] = []
    for i in range(120):
        t = i * dt_nom
        osc = 0.65 * math.sin(2.0 * math.pi * 1.0 * t) + 0.35 * math.sin(2.0 * math.pi * 2.1 * t)
        q_gt = np.clip(mid_q + osc * amp_vec, safe_low, safe_high)
        steps_5.append(ScenarioStepInput(t, q_gt.copy(), q_gt, np.ones(n_j)))
    scenarios.append((
        5,
        "repeated_oscillatory_movement",
        steps_5,
        {"max_target_rms_rad": 0.11, "max_ref_rms_rad": 0.055, "max_false_rejection_rate": 0.02},
    ))

    # ------------------------------------------------------------------
    # 6. Sudden target displacement (Implausible 1.5 rad single-frame glitch vs recovery)
    # ------------------------------------------------------------------
    steps_6: list[ScenarioStepInput] = []
    for i in range(75):
        t = i * dt_nom
        q_gt = np.clip(mid_q + 0.3 * math.sin(1.5 * t) * amp_vec, safe_low, safe_high)
        q_raw = q_gt.copy()
        is_valid = True
        is_dist = False
        conf = np.ones(n_j, dtype=np.float64)
        ik_err = 0.005
        if i in (25, 50):
            # Inject an implausible single-frame landmark teleportation spike (>1.3 rad)
            for idx in active_idxs[:6]:
                room_up = safe_high[idx] - q_gt[idx]
                room_dn = q_gt[idx] - safe_low[idx]
                spike = 1.35 if room_up >= room_dn else -1.35
                q_raw[idx] = np.clip(q_gt[idx] + spike, safe_low[idx], safe_high[idx])
            conf[:] = 0.35
            ik_err = 0.12
            is_valid = False
            is_dist = True
        steps_6.append(ScenarioStepInput(
            t,
            q_raw,
            q_gt,
            conf,
            ik_error_m=ik_err,
            is_valid_movement=is_valid,
            is_disturbance_active=is_dist,
        ))
    scenarios.append((
        6,
        "sudden_target_displacement",
        steps_6,
        {"max_target_rms_rad": 0.08, "min_rejections": 1.0, "max_recovery_s": 0.35},
    ))

    # ------------------------------------------------------------------
    # 7. Noisy target signals (35 mrad Gaussian noise on continuous motion)
    # ------------------------------------------------------------------
    steps_7: list[ScenarioStepInput] = []
    for i in range(90):
        t = i * dt_nom
        q_gt = np.clip(mid_q + 0.6 * math.sin(2.0 * t) * amp_vec, safe_low, safe_high)
        noise = np.zeros(n_j, dtype=np.float64)
        noise[active_idxs] = rng.normal(0.0, 0.035, size=len(active_idxs))
        q_raw = np.clip(q_gt + noise, safe_low, safe_high)
        steps_7.append(ScenarioStepInput(t, q_raw, q_gt, np.full(n_j, 0.75)))
    scenarios.append((
        7,
        "noisy_target_signals",
        steps_7,
        {"max_target_rms_rad": 0.065, "max_ref_rms_rad": 0.035},
    ))

    # ------------------------------------------------------------------
    # 8. Low perception confidence (confidence drops to 0.20 with corrupted drift)
    # ------------------------------------------------------------------
    steps_8: list[ScenarioStepInput] = []
    for i in range(80):
        t = i * dt_nom
        q_gt = mid_q.copy()
        q_raw = q_gt.copy()
        conf = np.ones(n_j, dtype=np.float64)
        is_valid = True
        is_dist = False
        if 20 <= i < 45:
            conf[:] = 0.20
            # Corrupted off-screen drift during low confidence
            q_raw = np.clip(mid_q + 0.55 * amp_vec, safe_low, safe_high)
            is_valid = False
            is_dist = True
        steps_8.append(ScenarioStepInput(
            t,
            q_raw,
            q_gt,
            conf,
            is_valid_movement=is_valid,
            is_disturbance_active=is_dist,
        ))
    scenarios.append((
        8,
        "low_perception_confidence",
        steps_8,
        {"max_target_rms_rad": 0.08, "max_recovery_s": 0.45},
    ))

    # ------------------------------------------------------------------
    # 9. Temporary target loss (Complete occlusion for 0.8s -> hold & neutral relax -> recovery)
    # ------------------------------------------------------------------
    steps_9: list[ScenarioStepInput] = []
    for i in range(90):
        t = i * dt_nom
        q_gt = np.clip(mid_q + 0.35 * amp_vec, safe_low, safe_high) if i < 20 else mid_q.copy()
        occ = 20 <= i < 46
        conf = np.full(n_j, 0.05 if occ else 0.98)
        q_raw = np.clip(mid_q - 0.8 * amp_vec, safe_low, safe_high) if occ else q_gt.copy()
        steps_9.append(ScenarioStepInput(
            t,
            q_raw,
            q_gt,
            conf,
            occlusion_warning=occ,
            is_valid_movement=not occ,
            is_disturbance_active=occ,
        ))
    scenarios.append((
        9,
        "temporary_target_loss",
        steps_9,
        {"max_target_rms_rad": 0.14, "max_recovery_s": 0.55},
    ))

    # ------------------------------------------------------------------
    # 10. Long frame intervals (120 ms / 8.3 FPS low-rate camera)
    # ------------------------------------------------------------------
    steps_10: list[ScenarioStepInput] = []
    dt_long = 0.120
    for i in range(40):
        t = i * dt_long
        q_gt = np.clip(mid_q + 0.65 * math.sin(1.2 * t) * amp_vec, safe_low, safe_high)
        steps_10.append(ScenarioStepInput(t, q_gt.copy(), q_gt, np.ones(n_j)))
    scenarios.append((
        10,
        "long_frame_intervals",
        steps_10,
        {"max_target_rms_rad": 0.16, "max_ref_rms_rad": 0.09},
    ))

    # ------------------------------------------------------------------
    # 11. Irregular frame intervals (variable dt from 8 ms to 110 ms)
    # ------------------------------------------------------------------
    steps_11: list[ScenarioStepInput] = []
    t_curr = 0.0
    for i in range(80):
        if i > 0:
            t_curr += float(rng.uniform(0.008, 0.110))
        q_gt = np.clip(mid_q + 0.60 * math.sin(1.6 * t_curr) * amp_vec, safe_low, safe_high)
        steps_11.append(ScenarioStepInput(t_curr, q_gt.copy(), q_gt, np.ones(n_j)))
    scenarios.append((
        11,
        "irregular_frame_intervals",
        steps_11,
        {"max_target_rms_rad": 0.12, "max_ref_rms_rad": 0.065},
    ))

    # ------------------------------------------------------------------
    # 12. Joint-limit proximity (Targets driven into and beyond upper/lower physical limits)
    # ------------------------------------------------------------------
    steps_12: list[ScenarioStepInput] = []
    for i in range(75):
        t = i * dt_nom
        s = math.sin(2.0 * math.pi * 0.7 * t)
        # Drive targets toward and 10% beyond physical joint limits on elbow and fingers to test lookahead braking & hard clamping
        q_raw = mid_q.copy()
        for idx in active_idxs[:6]:
            if s >= 0.0:
                room = (upper_limits[idx] - mid_q[idx]) * 1.12
            else:
                room = (mid_q[idx] - lower_limits[idx]) * 1.12
            q_raw[idx] = mid_q[idx] + min(room, 0.85) * s
        q_gt = np.clip(q_raw, safe_low, safe_high)
        steps_12.append(ScenarioStepInput(t, q_raw, q_gt, np.ones(n_j)))
    scenarios.append((
        12,
        "joint_limit_proximity",
        steps_12,
        {"max_target_rms_rad": 0.14, "max_position_violations": 0.0},
    ))

    # ------------------------------------------------------------------
    # 13. Controller saturation (Large step demand on torque-limited wrist & finger actuators)
    # ------------------------------------------------------------------
    steps_13: list[ScenarioStepInput] = []
    for i in range(70):
        t = i * dt_nom
        q_gt = mid_q.copy()
        if i >= 10:
            for idx in active_idxs:
                room_up = safe_high[idx] - mid_q[idx]
                room_dn = mid_q[idx] - safe_low[idx]
                q_gt[idx] = mid_q[idx] + (0.75 * room_up if room_up >= room_dn else -0.75 * room_dn)
        steps_13.append(ScenarioStepInput(t, q_gt.copy(), q_gt, np.ones(n_j)))
    scenarios.append((
        13,
        "controller_saturation",
        steps_13,
        {"max_target_rms_rad": 0.22, "max_position_violations": 0.0},
    ))

    # ------------------------------------------------------------------
    # 14. Recovery after disturbances (Multi-frame external disturbance burst + recovery to trajectory)
    # ------------------------------------------------------------------
    steps_14: list[ScenarioStepInput] = []
    for i in range(90):
        t = i * dt_nom
        q_gt = np.clip(mid_q + 0.35 * math.sin(1.5 * t) * amp_vec, safe_low, safe_high)
        q_raw = q_gt.copy()
        is_dist = 30 <= i < 42
        conf = np.ones(n_j, dtype=np.float64)
        ik_err = 0.005
        if is_dist:
            q_raw = np.clip(q_gt - 1.15 * amp_vec, safe_low, safe_high)
            conf[:] = 0.25
            ik_err = 0.14
        steps_14.append(ScenarioStepInput(
            t,
            q_raw,
            q_gt,
            conf,
            ik_error_m=ik_err,
            is_valid_movement=not is_dist,
            is_disturbance_active=is_dist,
        ))
    scenarios.append((
        14,
        "recovery_after_disturbances",
        steps_14,
        {"max_target_rms_rad": 0.10, "max_recovery_s": 0.45},
    ))

    # ------------------------------------------------------------------
    # 15. Invalid numerical inputs (NaN, +Inf, -Inf, and Divergent IK error > 0.5m)
    # ------------------------------------------------------------------
    steps_15: list[ScenarioStepInput] = []
    for i in range(60):
        t = i * dt_nom
        q_gt = np.clip(mid_q + 0.25 * math.sin(1.8 * t) * amp_vec, safe_low, safe_high)
        q_raw = q_gt.copy()
        ik_err = 0.005
        is_valid = True
        is_dist = False
        if i == 15:
            q_raw[active_idxs[0]] = np.nan
            q_raw[active_idxs[1]] = np.inf
            q_raw[active_idxs[2]] = -np.inf
            is_valid = False
            is_dist = True
        elif i == 30:
            q_raw[:] = np.nan
            is_valid = False
            is_dist = True
        elif i == 42:
            ik_err = 0.85  # Divergent IK failure
            q_raw = np.clip(mid_q + 2.0 * amp_vec, lower_limits - 1.0, upper_limits + 1.0)
            is_valid = False
            is_dist = True
        steps_15.append(ScenarioStepInput(
            t,
            q_raw,
            q_gt,
            np.ones(n_j),
            ik_error_m=ik_err,
            is_valid_movement=is_valid,
            is_disturbance_active=is_dist,
        ))
    scenarios.append((
        15,
        "invalid_numerical_inputs",
        steps_15,
        {"max_target_rms_rad": 0.07, "max_unhandled_numerical_incidents": 0.0},
    ))

    return scenarios


def execute_single_scenario(
    scenario_id: int,
    scenario_name: str,
    steps: list[ScenarioStepInput],
    criteria: dict[str, float],
    *,
    sim: UnitreeG1Simulator,
    retargeter: UnitreeG1Retargeter,
    controller_mode: str = "adaptive_current",
) -> ScenarioMetricsResult:
    """Executes one scenario against the actual MuJoCo simulator and collects all Phase-3 metrics."""
    names = retargeter.joint_names
    lower = retargeter.lower_limits
    upper = retargeter.upper_limits
    qpos_indices = retargeter.qpos_indices
    init_q = steps[0].q_ground_truth.copy()
    init_t = float(steps[0].timestamp)

    traj_gen = AdaptiveTrajectoryGenerator(
        joint_names=names,
        lower_limits=lower,
        upper_limits=upper,
        neutral_q=init_q,
    )
    traj_gen.reset(init_q, initial_t=init_t)

    legacy_filter = JointSafetyFilter(
        joint_names=names,
        lower_limits=lower,
        upper_limits=upper,
    )
    legacy_filter.reset(init_q)

    use_adaptive = controller_mode == "adaptive_current"
    ctrl = JointPDController(
        joint_names=names,
        lower_limits=lower,
        upper_limits=upper,
        natural_freq_hz=16.0 if use_adaptive else 14.0,
        feedforward_vel_gain=0.82 if use_adaptive else 0.0,
    )
    ctrl.reset(init_q, initial_t=init_t)

    # Initialize MuJoCo simulator state to init_q
    sim.apply_controlled_joints(qpos_indices, init_q, q_dot_values=np.zeros_like(init_q))

    v_max_limits = traj_gen.supervisor.max_velocities
    a_max_limits = traj_gen.supervisor.max_accelerations
    j_max_limits = traj_gen.supervisor.max_jerks

    ref_vs_sim_errs: list[np.ndarray] = []
    gt_vs_sim_errs: list[np.ndarray] = []
    vel_ref_vs_sim_errs: list[np.ndarray] = []
    q_sim_history: list[np.ndarray] = []
    v_sim_history: list[np.ndarray] = []
    q_ref_history: list[np.ndarray] = []
    v_ref_history: list[np.ndarray] = []
    step_latencies_ms: list[float] = []
    saturation_ratios: list[float] = []
    timestamps: list[float] = []

    pos_violations = 0
    vel_violations = 0
    acc_violations = 0
    jerk_violations = 0
    unhandled_nan_incidents = 0
    caught_nan_faults = 0
    rejection_count = 0
    false_rejection_count = 0
    valid_movement_frames = 0
    replan_count = 0

    disturbance_end_t: float | None = None
    recovered_t: float | None = None
    had_disturbance = False
    was_in_disturbance = False

    prev_v_sim: np.ndarray | None = None
    prev_a_sim: np.ndarray | None = None
    prev_t: float | None = None

    for step_in in steps:
        t = float(step_in.timestamp)
        timestamps.append(t)

        # Check if raw input had injected NaN/Inf or invalid IK
        input_had_fault = bool(not np.all(np.isfinite(step_in.q_target_raw)) or step_in.ik_error_m >= 0.22)

        # Retrieve actual simulated joint state from MuJoCo `data.qpos` and `data.qvel`
        q_sim_pre, q_dot_sim_pre = sim.get_controlled_state(qpos_indices)

        t_step_start = time.perf_counter()
        if use_adaptive:
            tr = traj_gen.step(
                step_in.q_target_raw,
                t,
                confidence=step_in.confidence,
                q_actual=q_sim_pre,
                v_actual=q_dot_sim_pre,
                ik_error_m=step_in.ik_error_m,
                occlusion_warning=step_in.occlusion_warning,
            )
            q_ref = tr.q_ref
            v_ref = tr.v_ref
            a_ref = tr.a_ref
            j_ref = tr.j_ref
            rejected = tr.rejected_target_event
            replanned = tr.replan_event
        else:
            sr = legacy_filter.apply(
                step_in.q_target_raw,
                t,
                confidence=step_in.confidence,
            )
            q_ref = sr.q_safe
            v_ref = sr.q_dot_safe
            a_ref = sr.q_ddot_safe
            j_ref = np.zeros_like(q_ref)
            rejected = False
            replanned = False

        cr = ctrl.step(
            q_ref,
            t,
            v_commanded=v_ref,
            q_measured=q_sim_pre,
            q_dot_measured=q_dot_sim_pre,
            q_raw_ik=step_in.q_target_raw,
        )

        # Apply to MuJoCo and read back actual simulated state
        sim.apply_controlled_joints(
            qpos_indices,
            cr.q_actual,
            q_dot_values=cr.q_dot_actual,
            ctrl_targets=cr.q_ctrl_target,
        )
        t_step_end = time.perf_counter()
        step_latencies_ms.append((t_step_end - t_step_start) * 1000.0)

        q_sim_post, q_dot_sim_post = sim.get_controlled_state(qpos_indices)

        # Numerical safety checks
        finite_out = bool(np.all(np.isfinite(q_ref)) and np.all(np.isfinite(q_sim_post)) and np.all(np.isfinite(q_dot_sim_post)))
        if not finite_out:
            unhandled_nan_incidents += 1
        elif input_had_fault:
            caught_nan_faults += 1

        # Constraint violation checks on reference & actual simulated state
        if np.any(q_sim_post < lower - 1e-4) or np.any(q_sim_post > upper + 1e-4):
            pos_violations += 1
        if np.any(np.abs(v_ref) > v_max_limits + 1e-3) or np.any(np.abs(q_dot_sim_post) > v_max_limits * 1.15 + 1e-3):
            vel_violations += 1
        if np.any(np.abs(a_ref) > a_max_limits + 1e-2):
            acc_violations += 1
        if use_adaptive and np.any(np.abs(j_ref) > j_max_limits + 1e-1):
            jerk_violations += 1

        if prev_t is not None and (t - prev_t) > 1e-4:
            dt = t - prev_t
            if prev_v_sim is not None:
                a_sim = (q_dot_sim_post - prev_v_sim) / dt
                prev_a_sim = a_sim
        prev_v_sim = q_dot_sim_post.copy()
        prev_t = t

        # Rejection & false rejection accounting
        if step_in.is_valid_movement:
            valid_movement_frames += 1
            if rejected:
                false_rejection_count += 1
        if rejected:
            rejection_count += 1
        if replanned:
            replan_count += 1

        # Disturbance recovery timing
        if step_in.is_disturbance_active:
            had_disturbance = True
            was_in_disturbance = True
            disturbance_end_t = t
            recovered_t = None
        else:
            if was_in_disturbance:
                was_in_disturbance = False
                disturbance_end_t = t
            if disturbance_end_t is not None and recovered_t is None:
                gt_rmse_now = float(np.sqrt(np.mean((step_in.q_ground_truth - q_sim_post) ** 2)))
                if gt_rmse_now < 0.045:
                    recovered_t = t

        ref_vs_sim_errs.append(q_ref - q_sim_post)
        gt_vs_sim_errs.append(step_in.q_ground_truth - q_sim_post)
        vel_ref_vs_sim_errs.append(v_ref - q_dot_sim_post)
        q_sim_history.append(q_sim_post)
        v_sim_history.append(q_dot_sim_post)
        q_ref_history.append(q_ref)
        v_ref_history.append(v_ref)
        saturation_ratios.append(cr.saturation_ratio)

    n_f = len(steps)
    ref_err_mat = np.stack(ref_vs_sim_errs)
    gt_err_mat = np.stack(gt_vs_sim_errs)
    vel_err_mat = np.stack(vel_ref_vs_sim_errs)
    q_sim_mat = np.stack(q_sim_history)
    v_sim_mat = np.stack(v_sim_history)
    ts_arr = np.array(timestamps, dtype=np.float64)
    dts = np.maximum(np.diff(ts_arr), 1e-4)

    ref_rms = float(np.sqrt(np.mean(ref_err_mat ** 2)))
    ref_mean = float(np.mean(np.abs(ref_err_mat)))
    ref_peak = float(np.max(np.abs(ref_err_mat)))

    gt_rms = float(np.sqrt(np.mean(gt_err_mat ** 2)))
    gt_mean = float(np.mean(np.abs(gt_err_mat)))
    gt_peak = float(np.max(np.abs(gt_err_mat)))

    vel_rms = float(np.sqrt(np.mean(vel_err_mat ** 2)))
    vel_peak = float(np.max(np.abs(vel_err_mat)))

    # Stationary jitter (measured on frames after initial settling)
    if n_f > 10:
        stat_dq = np.abs(np.diff(q_sim_mat[10:], axis=0))
        stat_jitter = float(np.mean(stat_dq))
    else:
        stat_jitter = float(np.mean(np.abs(np.diff(q_sim_mat, axis=0))))

    # Mean simulated joint jerk
    if n_f >= 4:
        acc_mat = np.diff(v_sim_mat, axis=0) / dts[:, None]
        jerk_mat = np.diff(acc_mat, axis=0) / dts[1:, None]
        mean_jerk = float(np.mean(np.abs(jerk_mat)))
    else:
        mean_jerk = 0.0

    recovery_time_s = 0.0
    recovered_ok = True
    if had_disturbance and disturbance_end_t is not None:
        if recovered_t is not None:
            recovery_time_s = max(0.0, float(recovered_t - disturbance_end_t))
            recovered_ok = True
        else:
            recovery_time_s = float(ts_arr[-1] - disturbance_end_t)
            recovered_ok = False

    lat_arr = np.array(step_latencies_ms, dtype=np.float64)
    false_rej_rate = float(false_rejection_count / max(valid_movement_frames, 1))
    timing_jitter_s = float(np.std(dts)) if len(dts) > 1 else 0.0

    # Evaluate deterministic Pass/Fail criteria (never relying on wall-clock latency thresholds)
    failures: list[str] = []
    if unhandled_nan_incidents > int(criteria.get("max_unhandled_numerical_incidents", 0)):
        failures.append(f"unhandled_numerical_incidents={unhandled_nan_incidents}")
    if pos_violations > int(criteria.get("max_position_violations", 0)):
        failures.append(f"position_limit_violations={pos_violations}")
    if vel_violations > int(criteria.get("max_velocity_violations", 0)):
        failures.append(f"velocity_limit_violations={vel_violations}")
    if acc_violations > int(criteria.get("max_acceleration_violations", 0)):
        failures.append(f"acceleration_limit_violations={acc_violations}")
    if "max_target_rms_rad" in criteria and gt_rms > criteria["max_target_rms_rad"]:
        failures.append(f"target_vs_sim_rms={gt_rms:.4f} > {criteria['max_target_rms_rad']:.4f}")
    if "max_ref_rms_rad" in criteria and ref_rms > criteria["max_ref_rms_rad"]:
        failures.append(f"ref_vs_sim_rms={ref_rms:.4f} > {criteria['max_ref_rms_rad']:.4f}")
    if "max_stationary_jitter_rad" in criteria and stat_jitter > criteria["max_stationary_jitter_rad"]:
        failures.append(f"stationary_jitter={stat_jitter:.5f} > {criteria['max_stationary_jitter_rad']:.5f}")
    if "max_false_rejection_rate" in criteria and false_rej_rate > criteria["max_false_rejection_rate"]:
        failures.append(f"false_rejection_rate={false_rej_rate:.3f} > {criteria['max_false_rejection_rate']:.3f}")
    if "min_rejections" in criteria and rejection_count < int(criteria["min_rejections"]):
        failures.append(f"target_rejection_count={rejection_count} < {int(criteria['min_rejections'])}")
    if "max_recovery_s" in criteria and (not recovered_ok or recovery_time_s > criteria["max_recovery_s"]):
        failures.append(f"recovery_time_s={recovery_time_s:.3f}s (recovered={recovered_ok}) > {criteria['max_recovery_s']:.3f}s")

    return ScenarioMetricsResult(
        scenario_id=scenario_id,
        scenario_name=scenario_name,
        controller_mode=controller_mode,
        num_frames=n_f,
        passed=len(failures) == 0,
        failure_reasons=failures,
        ref_vs_sim_rms_error_rad=ref_rms,
        ref_vs_sim_mean_error_rad=ref_mean,
        ref_vs_sim_peak_error_rad=ref_peak,
        target_vs_sim_rms_error_rad=gt_rms,
        target_vs_sim_mean_error_rad=gt_mean,
        target_vs_sim_peak_error_rad=gt_peak,
        vel_ref_vs_sim_rms_error_rad_s=vel_rms,
        vel_ref_vs_sim_peak_error_rad_s=vel_peak,
        stationary_jitter_rad=stat_jitter,
        mean_sim_jerk_rad_s3=mean_jerk,
        position_limit_violations=pos_violations,
        velocity_limit_violations=vel_violations,
        acceleration_limit_violations=acc_violations,
        jerk_limit_violations=jerk_violations,
        numerical_safety_incidents_unhandled=unhandled_nan_incidents,
        numerical_faults_injected_and_caught=caught_nan_faults,
        controller_saturation_frequency=float(np.mean(saturation_ratios)),
        target_rejection_count=rejection_count,
        target_rejection_frequency=float(rejection_count / max(n_f, 1)),
        false_rejection_count=false_rejection_count,
        false_rejection_rate=false_rej_rate,
        replan_count=replan_count,
        recovery_time_s=recovery_time_s,
        recovered_after_disturbance=recovered_ok,
        median_step_latency_ms=float(np.median(lat_arr)),
        p95_step_latency_ms=float(np.percentile(lat_arr, 95)),
        p99_step_latency_ms=float(np.percentile(lat_arr, 99)),
        mean_step_latency_ms=float(np.mean(lat_arr)),
        timing_jitter_s=timing_jitter_s,
    )


def _compute_aggregate_stats(results: list[ScenarioMetricsResult]) -> dict[str, float]:
    n = max(len(results), 1)
    return {
        "pass_rate_pct": 100.0 * sum(1 for r in results if r.passed) / n,
        "mean_ref_vs_sim_rms_rad": float(np.mean([r.ref_vs_sim_rms_error_rad for r in results])),
        "mean_target_vs_sim_rms_rad": float(np.mean([r.target_vs_sim_rms_error_rad for r in results])),
        "max_target_vs_sim_peak_rad": float(np.max([r.target_vs_sim_peak_error_rad for r in results])),
        "mean_vel_rms_rad_s": float(np.mean([r.vel_ref_vs_sim_rms_error_rad_s for r in results])),
        "mean_sim_jerk_rad_s3": float(np.mean([r.mean_sim_jerk_rad_s3 for r in results])),
        "total_position_violations": float(sum(r.position_limit_violations for r in results)),
        "total_velocity_violations": float(sum(r.velocity_limit_violations for r in results)),
        "total_acceleration_violations": float(sum(r.acceleration_limit_violations for r in results)),
        "total_jerk_violations": float(sum(r.jerk_limit_violations for r in results)),
        "total_unhandled_numerical_incidents": float(sum(r.numerical_safety_incidents_unhandled for r in results)),
        "total_caught_numerical_faults": float(sum(r.numerical_faults_injected_and_caught for r in results)),
        "mean_saturation_frequency_pct": 100.0 * float(np.mean([r.controller_saturation_frequency for r in results])),
        "total_rejected_targets": float(sum(r.target_rejection_count for r in results)),
        "mean_false_rejection_rate_pct": 100.0 * float(np.mean([r.false_rejection_rate for r in results])),
        "max_recovery_time_s": float(np.max([r.recovery_time_s for r in results])),
        "median_step_latency_ms": float(np.median([r.median_step_latency_ms for r in results])),
        "p95_step_latency_ms": float(np.percentile([r.p95_step_latency_ms for r in results], 95)),
        "p99_step_latency_ms": float(np.percentile([r.p99_step_latency_ms for r in results], 99)),
    }


def run_motion_reliability_benchmark(
    scene_xml_path: str | Path,
    *,
    seed: int = 42,
    output_json: str | Path | None = None,
    output_csv: str | Path | None = None,
    output_md: str | Path | None = None,
) -> AggregateBenchmarkReport:
    """Runs all 15 scenarios on both `adaptive_current` and `legacy_baseline` controllers and exports reports."""
    sim = UnitreeG1Simulator(scene_xml_path, render_width=320, render_height=240)
    try:
        retargeter = UnitreeG1Retargeter(sim.model)
        neutral_q = retargeter.neutral_controlled_q()
        scenarios = build_benchmark_scenarios(
            retargeter.joint_names,
            retargeter.lower_limits,
            retargeter.upper_limits,
            neutral_q,
            seed=seed,
        )

        current_results: list[ScenarioMetricsResult] = []
        baseline_results: list[ScenarioMetricsResult] = []

        for sc_id, sc_name, sc_steps, sc_crit in scenarios:
            res_curr = execute_single_scenario(
                sc_id,
                sc_name,
                sc_steps,
                sc_crit,
                sim=sim,
                retargeter=retargeter,
                controller_mode="adaptive_current",
            )
            res_base = execute_single_scenario(
                sc_id,
                sc_name,
                sc_steps,
                sc_crit,
                sim=sim,
                retargeter=retargeter,
                controller_mode="legacy_baseline",
            )
            current_results.append(res_curr)
            baseline_results.append(res_base)
    finally:
        sim.close()

    agg_curr = _compute_aggregate_stats(current_results)
    agg_base = _compute_aggregate_stats(baseline_results)

    # Identify top 3 weakest scenarios by ground-truth tracking RMS error or saturation
    sorted_by_err = sorted(current_results, key=lambda r: r.target_vs_sim_rms_error_rad, reverse=True)
    weakest = [
        {
            "scenario_name": r.scenario_name,
            "target_vs_sim_rms_error_rad": round(r.target_vs_sim_rms_error_rad, 4),
            "target_vs_sim_peak_error_rad": round(r.target_vs_sim_peak_error_rad, 4),
            "saturation_frequency_pct": round(r.controller_saturation_frequency * 100.0, 2),
            "recovery_time_s": round(r.recovery_time_s, 3),
            "reason": (
                "High torque saturation ceiling on large multi-joint step"
                if "saturation" in r.scenario_name or r.controller_saturation_frequency > 0.02
                else "Joint-limit clipping and lookahead braking deceleration near physical stops"
                if "limit" in r.scenario_name
                else "Coarse 120ms sampling interval discretization"
                if "long_frame" in r.scenario_name
                else "Neutral posture relaxation during extended 0.87s target loss"
                if "loss" in r.scenario_name
                else "High-frequency multi-joint dynamic wave bandwidth demand"
            ),
        }
        for r in sorted_by_err[:3]
    ]

    report = AggregateBenchmarkReport(
        seed=seed,
        total_scenarios=len(current_results),
        passed_scenarios_current=sum(1 for r in current_results if r.passed),
        failed_scenarios_current=sum(1 for r in current_results if not r.passed),
        passed_scenarios_baseline=sum(1 for r in baseline_results if r.passed),
        failed_scenarios_baseline=sum(1 for r in baseline_results if not r.passed),
        current_results=current_results,
        baseline_results=baseline_results,
        aggregate_current=agg_curr,
        aggregate_baseline=agg_base,
        weakest_scenarios=weakest,
    )

    if output_json is not None:
        export_benchmark_json(report, output_json)
    if output_csv is not None:
        export_benchmark_csv(report, output_csv)
    if output_md is not None:
        export_benchmark_markdown(report, output_md)

    return report


def export_benchmark_json(report: AggregateBenchmarkReport, path: str | Path) -> Path:
    out = Path(path)
    out.parent.mkdir(parents=True, exist_ok=True)
    payload = {
        "seed": report.seed,
        "total_scenarios": report.total_scenarios,
        "passed_scenarios_current": report.passed_scenarios_current,
        "failed_scenarios_current": report.failed_scenarios_current,
        "passed_scenarios_baseline": report.passed_scenarios_baseline,
        "failed_scenarios_baseline": report.failed_scenarios_baseline,
        "aggregate_current": report.aggregate_current,
        "aggregate_baseline": report.aggregate_baseline,
        "weakest_scenarios": report.weakest_scenarios,
        "current_results": [asdict(r) for r in report.current_results],
        "baseline_results": [asdict(r) for r in report.baseline_results],
    }
    out.write_text(json.dumps(payload, indent=2), encoding="utf-8")
    return out


def export_benchmark_csv(report: AggregateBenchmarkReport, path: str | Path) -> Path:
    out = Path(path)
    out.parent.mkdir(parents=True, exist_ok=True)
    all_rows = [asdict(r) for r in report.current_results] + [asdict(r) for r in report.baseline_results]
    fieldnames = list(all_rows[0].keys())
    with out.open("w", newline="", encoding="utf-8") as f:
        writer = csv.DictWriter(f, fieldnames=fieldnames)
        writer.writeheader()
        for row in all_rows:
            row_copy = dict(row)
            row_copy["failure_reasons"] = "; ".join(row["failure_reasons"])
            writer.writerow(row_copy)
    return out


def format_benchmark_report_text(report: AggregateBenchmarkReport) -> str:
    """Formats a readable Markdown/console report comparing current vs baseline across all 15 scenarios."""
    lines: list[str] = []
    lines.append("# Automated Motion Reliability Benchmark Report")
    lines.append("")
    lines.append(
        f"- **Deterministic Seed:** `{report.seed}` | **Total Scenarios:** `{report.total_scenarios}`"
    )
    lines.append(
        f"- **Current Controller (`AdaptiveTrajectoryGenerator + FF-PD`):** "
        f"`{report.passed_scenarios_current}/{report.total_scenarios} PASSED` "
        f"(`{report.aggregate_current['pass_rate_pct']:.1f}%`)"
    )
    lines.append(
        f"- **Baseline Controller (`JointSafetyFilter + No-FF PD`):** "
        f"`{report.passed_scenarios_baseline}/{report.total_scenarios} PASSED` "
        f"(`{report.aggregate_baseline['pass_rate_pct']:.1f}%`)"
    )
    lines.append("")
    lines.append("## 1. Per-Scenario Results (`AdaptiveTrajectoryGenerator + FF-PD`)")
    lines.append("")
    lines.append(
        "| # | Scenario | Status | Target->Sim RMS (rad) | Ref->Sim RMS (rad) | Peak Err (rad) | Vel RMS (rad/s) | Violations (P/V/A/J/NaN) | Sat % | Rej / FalseRej | Recovery (s) | Latency Med/P95/P99 (ms) | Failure Reasons |"
    )
    lines.append(
        "|---|---|---|---|---|---|---|---|---|---|---|---|---|"
    )
    for r in report.current_results:
        status = "PASS" if r.passed else "FAIL"
        viol = (
            f"{r.position_limit_violations}/{r.velocity_limit_violations}/"
            f"{r.acceleration_limit_violations}/{r.jerk_limit_violations}/"
            f"{r.numerical_safety_incidents_unhandled}"
        )
        reasons = "None" if not r.failure_reasons else "; ".join(r.failure_reasons)
        lines.append(
            f"| {r.scenario_id} | `{r.scenario_name}` | **{status}** | "
            f"`{r.target_vs_sim_rms_error_rad:.4f}` | `{r.ref_vs_sim_rms_error_rad:.4f}` | "
            f"`{r.target_vs_sim_peak_error_rad:.4f}` | `{r.vel_ref_vs_sim_rms_error_rad_s:.4f}` | "
            f"`{viol}` | `{r.controller_saturation_frequency * 100.0:.1f}%` | "
            f"`{r.target_rejection_count}` / `{r.false_rejection_count}` | "
            f"`{r.recovery_time_s:.3f}` | "
            f"`{r.median_step_latency_ms:.3f}/{r.p95_step_latency_ms:.3f}/{r.p99_step_latency_ms:.3f}` | "
            f"{reasons} |"
        )

    lines.append("")
    lines.append("## 2. Head-to-Head Comparison: Current vs. Baseline Controller")
    lines.append("")
    lines.append(
        "| Scenario | Current Target->Sim RMS (rad) | Baseline Target->Sim RMS (rad) | Current Ref->Sim RMS (rad) | Baseline Ref->Sim RMS (rad) | Current Status | Baseline Status |"
    )
    lines.append("|---|---|---|---|---|---|---|")
    for rc, rb in zip(report.current_results, report.baseline_results):
        lines.append(
            f"| `{rc.scenario_name}` | `{rc.target_vs_sim_rms_error_rad:.4f}` | "
            f"`{rb.target_vs_sim_rms_error_rad:.4f}` | `{rc.ref_vs_sim_rms_error_rad:.4f}` | "
            f"`{rb.ref_vs_sim_rms_error_rad:.4f}` | **{'PASS' if rc.passed else 'FAIL'}** | "
            f"{'PASS' if rb.passed else 'FAIL'} |"
        )

    lines.append("")
    lines.append("## 3. Aggregate Statistics")
    lines.append("")
    ac = report.aggregate_current
    ab = report.aggregate_baseline
    lines.append("| Aggregate Metric | Current (`AdaptiveTraj + FF-PD`) | Baseline (`SafetyFilter + PD`) |")
    lines.append("|---|---|---|")
    lines.append(f"| **Scenario Pass Rate** | **`{ac['pass_rate_pct']:.1f}%`** (`{report.passed_scenarios_current}/{report.total_scenarios}`) | `{ab['pass_rate_pct']:.1f}%` (`{report.passed_scenarios_baseline}/{report.total_scenarios}`) |")
    lines.append(f"| **Mean Target->Sim RMS Error** | **`{ac['mean_target_vs_sim_rms_rad']:.4f} rad`** | `{ab['mean_target_vs_sim_rms_rad']:.4f} rad` |")
    lines.append(f"| **Mean Reference->Sim RMS Error** | **`{ac['mean_ref_vs_sim_rms_rad']:.4f} rad`** | `{ab['mean_ref_vs_sim_rms_rad']:.4f} rad` |")
    lines.append(f"| **Mean Velocity Tracking RMS Error** | **`{ac['mean_vel_rms_rad_s']:.4f} rad/s`** | `{ab['mean_vel_rms_rad_s']:.4f} rad/s` |")
    lines.append(f"| **Total Unhandled Numerical Incidents** | **`{int(ac['total_unhandled_numerical_incidents'])}`** (`{int(ac['total_caught_numerical_faults'])}` faults caught) | `{int(ab['total_unhandled_numerical_incidents'])}` |")
    lines.append(f"| **Total Position / Velocity / Acc / Jerk Violations** | **`{int(ac['total_position_violations'])} / {int(ac['total_velocity_violations'])} / {int(ac['total_acceleration_violations'])} / {int(ac['total_jerk_violations'])}`** | `{int(ab['total_position_violations'])} / {int(ab['total_velocity_violations'])} / {int(ab['total_acceleration_violations'])} / {int(ab['total_jerk_violations'])}` |")
    lines.append(f"| **Total Implausible Targets Rejected** | **`{int(ac['total_rejected_targets'])}`** | `{int(ab['total_rejected_targets'])}` |")
    lines.append(f"| **Mean False Rejection Rate (Valid Motion)** | **`{ac['mean_false_rejection_rate_pct']:.2f}%`** | `{ab['mean_false_rejection_rate_pct']:.2f}%` |")
    lines.append(f"| **Control Step Latency (Median / P95 / P99)** | **`{ac['median_step_latency_ms']:.3f} / {ac['p95_step_latency_ms']:.3f} / {ac['p99_step_latency_ms']:.3f} ms`** | `{ab['median_step_latency_ms']:.3f} / {ab['p95_step_latency_ms']:.3f} / {ab['p99_step_latency_ms']:.3f} ms` |")

    lines.append("")
    lines.append("## 4. Weakest Scenarios & Physical Bottleneck Analysis")
    lines.append("")
    for w in report.weakest_scenarios:
        lines.append(
            f"- **`{w['scenario_name']}`** — Target->Sim RMS: `{w['target_vs_sim_rms_error_rad']:.4f} rad`, "
            f"Peak Error: `{w['target_vs_sim_peak_error_rad']:.4f} rad`, "
            f"Saturation: `{w['saturation_frequency_pct']:.1f}%`, "
            f"Recovery: `{w['recovery_time_s']:.3f} s` -> *{w['reason']}*"
        )
    lines.append("")
    return "\n".join(lines)


def export_benchmark_markdown(report: AggregateBenchmarkReport, path: str | Path) -> Path:
    out = Path(path)
    out.parent.mkdir(parents=True, exist_ok=True)
    out.write_text(format_benchmark_report_text(report), encoding="utf-8")
    return out
