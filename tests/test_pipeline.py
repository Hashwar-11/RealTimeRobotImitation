"""Comprehensive unit, stress, and integration test suite for the Real-Time Human-to-Humanoid Imitation Pipeline."""

from __future__ import annotations

import math
import os
from pathlib import Path
import numpy as np

from imitation.app import (
    DEFAULT_HAND_MODEL,
    DEFAULT_POSE_MODEL,
    DEFAULT_SCENE_XML,
    main as app_main,
)
from imitation.analytics import (
    ReadinessThresholds,
    analyze_dataset_readiness,
    format_readiness_report_markdown,
)
from imitation.benchmark import (
    ScenarioStepInput,
    build_benchmark_scenarios,
    execute_single_scenario,
    format_benchmark_report_text,
    run_motion_reliability_benchmark,
)
from imitation.controller import JointPDController
from imitation.dataset import (
    ALWAYS_FINITE_NUMERIC_SIGNALS,
    DATASET_SCHEMA_VERSION,
    DemonstrationDatasetManager,
    DemonstrationQualityAssessor,
    EpisodeValidator,
    QualityThresholds,
    validate_safe_episode_id,
)
from imitation.filters import JointSafetyFilter, OneEuroFilter
from imitation.imitation_learning import (
    BC_OBSERVATION_DIM,
    BCTrainingConfig,
    BehavioralCloningPolicy,
    build_bc_observation_vector,
    extract_episode_xy,
    run_bc_v1_experiment,
    train_and_evaluate_bc_from_episodes,
    train_bc_v1_model,
)
from imitation.metrics import (
    MetricsTracker,
    TrajectoryRecorder,
    save_trajectory_comparison_plot,
)
from imitation.trajectory import AdaptiveTrajectoryGenerator, SafetySupervisor
from imitation.perception import (
    HAND_WRIST,
    INDEX_DIP,
    INDEX_MCP,
    INDEX_PIP,
    INDEX_TIP,
    LEFT_ELBOW,
    LEFT_HIP,
    LEFT_INDEX,
    LEFT_PINKY,
    LEFT_SHOULDER,
    LEFT_WRIST,
    MIDDLE_DIP,
    MIDDLE_MCP,
    MIDDLE_PIP,
    MIDDLE_TIP,
    NOSE,
    PINKY_DIP,
    PINKY_MCP,
    PINKY_PIP,
    PINKY_TIP,
    RIGHT_ELBOW,
    RIGHT_HIP,
    RIGHT_INDEX,
    RIGHT_PINKY,
    RIGHT_SHOULDER,
    RIGHT_WRIST,
    RING_DIP,
    RING_MCP,
    RING_PIP,
    RING_TIP,
    THUMB_CMC,
    THUMB_IP,
    THUMB_MCP,
    THUMB_TIP,
    HandObservation,
    PerceptionResult,
    PoseHandTracker,
)
from imitation.retargeting import (
    LEFT_HAND_JOINTS,
    LOWER_BODY_BALANCE_JOINTS,
    RIGHT_HAND_JOINTS,
    UnitreeG1Retargeter,
)
from imitation.rl_env import HumanoidImitationRLEnv
from imitation.sim import UnitreeG1Simulator


def _make_test_hand(side: str, curl: float) -> HandObservation:
    """Builds a 21-point 3D hand observation with finger curl in [0, 1]."""
    pts = np.zeros((21, 3), dtype=np.float64)
    sign = 1.0 if side == "left" else -1.0
    pts[HAND_WRIST] = [0.0, 0.0, 0.0]
    pts[INDEX_MCP] = [0.025 * sign, -0.08, 0.0]
    pts[MIDDLE_MCP] = [0.0, -0.085, 0.0]
    pts[RING_MCP] = [-0.022 * sign, -0.08, 0.0]
    pts[PINKY_MCP] = [-0.042 * sign, -0.072, 0.0]

    def build_finger(mcp: int, pip: int, dip: int, tip: int, curl_amt: float) -> None:
        a1 = curl_amt * 1.3
        a2 = a1 + curl_amt * 1.2
        a3 = a2 + curl_amt * 0.8
        pts[pip] = pts[mcp] + np.array([0.0, -math.cos(a1), math.sin(a1)]) * 0.038
        pts[dip] = pts[pip] + np.array([0.0, -math.cos(a2), math.sin(a2)]) * 0.026
        pts[tip] = pts[dip] + np.array([0.0, -math.cos(a3), math.sin(a3)]) * 0.020

    build_finger(INDEX_MCP, INDEX_PIP, INDEX_DIP, INDEX_TIP, curl)
    build_finger(MIDDLE_MCP, MIDDLE_PIP, MIDDLE_DIP, MIDDLE_TIP, curl)
    build_finger(RING_MCP, RING_PIP, RING_DIP, RING_TIP, curl)
    build_finger(PINKY_MCP, PINKY_PIP, PINKY_DIP, PINKY_TIP, curl)

    pts[THUMB_CMC] = [0.03 * sign, -0.025, 0.005]
    pts[THUMB_MCP] = [0.055 * sign, -0.05, 0.015]
    t1 = curl * 0.9
    t2 = t1 + curl * 0.9
    pts[THUMB_IP] = pts[THUMB_MCP] + np.array([0.025 * sign * math.cos(t1), -0.025 * math.cos(t1), 0.03 * math.sin(t1)])
    pts[THUMB_TIP] = pts[THUMB_IP] + np.array([-0.02 * sign * math.sin(t2), -0.02 * math.cos(t2), 0.025 * math.sin(t2)])

    return HandObservation(handedness=side, landmarks_2d=np.zeros((21, 3)), landmarks_3d=pts, score=0.99)


def _build_pose_obs(
    l_el_offset: list[float],
    l_wr_offset: list[float],
    r_el_offset: list[float],
    r_wr_offset: list[float],
    left_curl: float = 0.0,
    right_curl: float = 0.0,
    wrist_roll_twist: float = 0.0,
) -> PerceptionResult:
    pose_3d = np.zeros((33, 3), dtype=np.float64)
    pose_3d[LEFT_HIP] = [0.11, 0.0, 0.0]
    pose_3d[RIGHT_HIP] = [-0.11, 0.0, 0.0]
    pose_3d[LEFT_SHOULDER] = [0.17, -0.48, 0.0]
    pose_3d[RIGHT_SHOULDER] = [-0.17, -0.48, 0.0]
    pose_3d[NOSE] = [0.0, -0.66, -0.05]

    pose_3d[LEFT_ELBOW] = pose_3d[LEFT_SHOULDER] + np.array(l_el_offset)
    pose_3d[LEFT_WRIST] = pose_3d[LEFT_ELBOW] + np.array(l_wr_offset)
    c, s = math.cos(wrist_roll_twist), math.sin(wrist_roll_twist)
    pose_3d[LEFT_INDEX] = pose_3d[LEFT_WRIST] + np.array([-0.03 * c, -0.03 * s, -0.05])
    pose_3d[LEFT_PINKY] = pose_3d[LEFT_WRIST] + np.array([0.03 * c, 0.03 * s, -0.05])

    pose_3d[RIGHT_ELBOW] = pose_3d[RIGHT_SHOULDER] + np.array(r_el_offset)
    pose_3d[RIGHT_WRIST] = pose_3d[RIGHT_ELBOW] + np.array(r_wr_offset)
    pose_3d[RIGHT_INDEX] = pose_3d[RIGHT_WRIST] + np.array([0.03 * c, -0.03 * s, -0.05])
    pose_3d[RIGHT_PINKY] = pose_3d[RIGHT_WRIST] + np.array([-0.03 * c, 0.03 * s, -0.05])

    return PerceptionResult(
        pose_detected=True,
        pose_2d=np.full((33, 3), 0.5, dtype=np.float64),
        pose_3d=pose_3d,
        pose_visibility=np.ones(33, dtype=np.float64),
        left_hand=_make_test_hand("left", left_curl),
        right_hand=_make_test_hand("right", right_curl),
        occlusion_warning=False,
        timestamp=0.0,
        tracking_valid=True,
    )


def test_one_euro_filter_reduces_jitter_and_tracks_step() -> None:
    filt = OneEuroFilter(min_cutoff=1.0, beta=0.1)
    rng = np.random.default_rng(42)
    raw = np.sin(np.linspace(0, 2 * np.pi, 100))[:, None] + rng.normal(0, 0.08, (100, 3))
    out = np.array([filt.filter(raw[i], i / 30.0) for i in range(100)])

    raw_jitter = float(np.mean(np.abs(np.diff(raw, n=2, axis=0))))
    out_jitter = float(np.mean(np.abs(np.diff(out, n=2, axis=0))))
    assert out_jitter < raw_jitter * 0.5


def test_safety_filter_soft_deadband_and_limits() -> None:
    safety = JointSafetyFilter(
        joint_names=["j0", "j1"],
        lower_limits=np.array([-1.0, -1.0]),
        upper_limits=np.array([1.0, 1.0]),
        max_velocity=2.0,
        max_acceleration=20.0,
        margin_rad=0.05,
        deadband_rad=0.005,
    )
    rep0 = safety.apply(np.array([0.0, 0.0]), timestamp=0.0)
    assert not rep0.has_limit_warning

    # Micro-tremor below deadband should be suppressed to 0
    rep_still = safety.apply(np.array([0.001, -0.001]), timestamp=0.033)
    assert np.allclose(rep_still.q_safe, 0.0, atol=1e-4)

    # Large excursion -> clips limits and caps velocity
    rep1 = safety.apply(np.array([5.0, -5.0]), timestamp=0.133)
    assert rep1.clipped_joint_names == ["j0", "j1"]
    assert np.all(rep1.q_safe <= 0.95 + 1e-9)
    assert np.all(rep1.q_safe >= -0.95 - 1e-9)
    assert abs(rep1.q_safe[0] - rep_still.q_safe[0]) <= 2.0 * 0.1 + 1e-6


def test_analytical_pd_controller_unconditional_stability_and_saturation() -> None:
    ctrl = JointPDController(
        joint_names=["shoulder", "finger"],
        lower_limits=np.array([-2.0, -1.5]),
        upper_limits=np.array([2.0, 1.5]),
        natural_freq_hz=15.0,
    )
    ctrl.reset(np.array([0.0, 0.0]))

    # Even with a huge 200ms frame lag spike, analytical critically-damped integration must NEVER overshoot
    target = np.array([1.2, -1.0])
    res_big_dt = ctrl.step(target, timestamp=0.20)
    assert np.all(res_big_dt.q_actual <= np.maximum(0.0, target) + 1e-9)
    assert np.all(res_big_dt.q_actual >= np.minimum(0.0, target) - 1e-9)
    assert res_big_dt.saturation_ratio > 0.0

    # Converges monotonically to target over 20 frames at 30 Hz
    for i in range(1, 25):
        res = ctrl.step(target, timestamp=0.20 + i / 30.0)
    assert res.tracking_rmse_rad < 1e-3


def test_task_space_retargeter_5finger_wrist_and_confidence_gating() -> None:
    sim = UnitreeG1Simulator(DEFAULT_SCENE_XML, render_width=320, render_height=240)
    retargeter = UnitreeG1Retargeter(sim.model, ik_iterations=18, mirror_robot=True)

    obs_open = _build_pose_obs(
        l_el_offset=[0.05, 0.10, -0.25],
        l_wr_offset=[0.0, -0.05, -0.25],
        r_el_offset=[-0.05, 0.10, -0.25],
        r_wr_offset=[0.0, -0.05, -0.25],
        left_curl=0.0,
        right_curl=0.0,
    )
    for _ in range(3):
        res_open = retargeter.retarget(obs_open)

    assert res_open.ik_position_error_m < 0.04
    assert res_open.q_lower_body is not None and len(res_open.q_lower_body) == 12
    assert np.all(res_open.q_controlled >= retargeter.lower_limits - 1e-6)
    assert np.all(res_open.q_controlled <= retargeter.upper_limits + 1e-6)

    obs_closed = _build_pose_obs(
        l_el_offset=[0.05, 0.10, -0.25],
        l_wr_offset=[0.0, -0.05, -0.25],
        r_el_offset=[-0.05, 0.10, -0.25],
        r_wr_offset=[0.0, -0.05, -0.25],
        left_curl=1.0,
        right_curl=1.0,
        wrist_roll_twist=0.6,
    )
    for _ in range(3):
        res_closed = retargeter.retarget(obs_closed)

    idx_l_index = retargeter.joint_names.index("left_hand_index_0_joint")
    idx_r_index = retargeter.joint_names.index("right_hand_index_0_joint")
    idx_l_ring = retargeter.joint_names.index("left_hand_ring_0_joint")
    idx_r_pinky = retargeter.joint_names.index("right_hand_pinky_0_joint")
    idx_l_wroll = retargeter.joint_names.index("left_wrist_roll_joint")

    assert res_closed.q_controlled[idx_l_index] < res_open.q_controlled[idx_l_index] - 0.5
    assert res_closed.q_controlled[idx_r_index] > res_open.q_controlled[idx_r_index] + 0.5
    assert res_closed.q_controlled[idx_l_ring] < res_open.q_controlled[idx_l_ring] - 0.5
    assert res_closed.q_controlled[idx_r_pinky] > res_open.q_controlled[idx_r_pinky] + 0.5
    assert abs(res_closed.q_controlled[idx_l_wroll] - res_open.q_controlled[idx_l_wroll]) > 0.05

    # Verify grip closure indicator, virtual impedance proxy, and honest MuJoCo contact force separation
    tel_open = sim.apply_controlled_joints(
        retargeter.qpos_indices,
        res_open.q_controlled,
        left_grip_ratio=res_open.left_grip_ratio,
        right_grip_ratio=res_open.right_grip_ratio,
    )
    tel_closed = sim.apply_controlled_joints(
        retargeter.qpos_indices,
        res_closed.q_controlled,
        left_grip_ratio=res_closed.left_grip_ratio,
        right_grip_ratio=res_closed.right_grip_ratio,
    )
    assert tel_closed.left_grip_ratio > tel_open.left_grip_ratio + 0.4
    assert tel_closed.left_total_force_n > 20.0
    assert tel_open.left_total_force_n < 2.0
    assert tel_closed.left_opposing_thumb is True
    # No physical object in free air -> simulated MuJoCo contact force is honestly 0.0 N
    assert tel_open.left_simulated_contact_force_n == 0.0

    # Verify low-confidence gating freezes arm against hallucinated jumps
    obs_low_conf = _build_pose_obs(
        l_el_offset=[0.35, -0.35, -0.45],
        l_wr_offset=[0.30, -0.30, -0.40],
        r_el_offset=[-0.35, -0.35, -0.45],
        r_wr_offset=[-0.30, -0.30, -0.40],
    )
    obs_low_conf.pose_visibility[:] = 0.1
    res_frozen = retargeter.retarget(obs_low_conf)
    l_arm_idxs = [retargeter.joint_names.index(n) for n in ["left_shoulder_pitch_joint", "left_elbow_joint"]]
    assert np.allclose(res_frozen.q_controlled[l_arm_idxs], res_closed.q_controlled[l_arm_idxs], atol=1e-5)

    sim.close()


def test_stress_scenarios_stationary_slow_fast_occlusion_and_noise() -> None:
    """Tests stationary jitter, slow vs fast motion tracking, camera noise, and occlusion recovery."""
    sim = UnitreeG1Simulator(DEFAULT_SCENE_XML, render_width=320, render_height=240)
    retargeter = UnitreeG1Retargeter(sim.model)
    safety = JointSafetyFilter(retargeter.joint_names, retargeter.lower_limits, retargeter.upper_limits)
    ctrl = JointPDController(retargeter.joint_names, retargeter.lower_limits, retargeter.upper_limits)
    init_q = retargeter.neutral_controlled_q()
    safety.reset(init_q)
    ctrl.reset(init_q)

    rng = np.random.default_rng(7)
    stationary_qs: list[np.ndarray] = []

    # 1. Stationary pose with sub-centimeter camera depth noise -> stationary jitter must be near zero
    for i in range(25):
        noise = rng.normal(0.0, 0.004, size=3)
        obs = _build_pose_obs(
            l_el_offset=list(np.array([0.05, 0.15, -0.20]) + noise),
            l_wr_offset=list(np.array([0.0, 0.0, -0.22]) + noise),
            r_el_offset=[-0.05, 0.15, -0.20],
            r_wr_offset=[0.0, 0.0, -0.22],
        )
        ret = retargeter.retarget(obs)
        saf = safety.apply(ret.q_controlled, timestamp=i / 30.0, confidence=ret.joint_confidence)
        c_res = ctrl.step(saf.q_safe, timestamp=i / 30.0)
        if i >= 10:
            stationary_qs.append(c_res.q_actual)

    stat_diffs = np.abs(np.diff(np.stack(stationary_qs), axis=0))
    assert float(np.mean(stat_diffs)) < 0.002

    # 2. Fast cyclical wave + temporary 10-frame occlusion + smooth recovery
    max_vel = 0.0
    for i in range(25, 75):
        t = i / 30.0
        wave = 0.20 * math.sin(4.0 * t)
        obs = _build_pose_obs(
            l_el_offset=[0.10, 0.10 + wave, -0.20],
            l_wr_offset=[0.0, wave, -0.22],
            r_el_offset=[-0.10, 0.10 - wave, -0.20],
            r_wr_offset=[0.0, -wave, -0.22],
        )
        if 40 <= i < 50:
            obs.pose_detected = False
            obs.pose_3d = None
            obs.occlusion_warning = True
        ret = retargeter.retarget(obs)
        saf = safety.apply(ret.q_controlled, timestamp=t, confidence=ret.joint_confidence)
        c_res = ctrl.step(saf.q_safe, timestamp=t)
        max_vel = max(max_vel, float(np.max(np.abs(c_res.q_dot_actual))))
        assert np.all(np.isfinite(c_res.q_actual))

    assert max_vel <= safety.max_velocity + 0.5
    sim.close()


def test_episode_recording_validation_plot_bc_and_rl_env(tmp_path: Path) -> None:
    os.environ.setdefault("MUJOCO_GL", "egl")
    ep_path = tmp_path / "episode_01.npz"
    plot_path = tmp_path / "comparison.png"

    sim = UnitreeG1Simulator(DEFAULT_SCENE_XML, render_width=320, render_height=240)
    retargeter = UnitreeG1Retargeter(sim.model)
    rec = TrajectoryRecorder(joint_names=retargeter.joint_names, task_label="wave_and_grasp")

    for i in range(20):
        t = i / 30.0
        curl = 0.5 * (1.0 + math.sin(3.0 * t))
        obs = _build_pose_obs(
            l_el_offset=[0.05, 0.12 + 0.05 * math.sin(2.0 * t), -0.22],
            l_wr_offset=[0.0, -0.04, -0.22],
            r_el_offset=[-0.05, 0.12, -0.22],
            r_wr_offset=[0.0, -0.04, -0.22],
            left_curl=curl,
            right_curl=curl,
        )
        ret = retargeter.retarget(obs)
        rec.append(
            timestamp=t,
            pose_3d=obs.pose_3d,
            pose_vis=obs.pose_visibility,
            left_hand_pts=obs.left_hand.landmarks_3d if obs.left_hand else None,
            right_hand_pts=obs.right_hand.landmarks_3d if obs.right_hand else None,
            q_target=ret.q_controlled,
            q_filtered=ret.q_controlled * 0.98,
            q_actual=ret.q_controlled * 0.96,
            ik_error_m=ret.ik_position_error_m,
            occlusion_flag=False,
            left_grip_ratio=ret.left_grip_ratio,
            right_grip_ratio=ret.right_grip_ratio,
            tracking_valid=True,
        )
    rec.save(ep_path)
    sim.close()

    # 1. Validate episode structure
    val = TrajectoryRecorder.validate_episode(ep_path)
    assert val["num_frames"] == 20
    assert val["timestamps_monotonic"] is True
    assert val["valid_sample_ratio"] == 1.0
    assert val["has_hand_landmarks"] is True

    # 2. Generate Desired vs. Filtered vs. Actual trajectory comparison plot
    saved_plot = save_trajectory_comparison_plot(ep_path, plot_path)
    assert saved_plot.exists() and saved_plot.stat().st_size > 2000

    # 3. Train & evaluate Supervised Behavioral Cloning policy against deterministic retargeting
    bc_path = tmp_path / "bc_policy.npz"
    bc_pol, bc_eval = train_and_evaluate_bc_from_episodes([ep_path])
    assert bc_eval["valid_samples"] == 20.0
    assert bc_eval["mlp_bc_rmse_rad"] <= bc_eval["linear_bc_rmse_rad"] + 1e-4
    bc_pol.save(bc_path)
    loaded_bc = BehavioralCloningPolicy.load(bc_path)
    d = np.load(ep_path)
    q_pred = loaded_bc.predict(d["human_pose_3d"][0], d["pose_visibility"][0])
    assert q_pred.shape == (39,)

    # 4. Test Offline Episode Replay via CLI
    replay_mp4 = tmp_path / "replay.mp4"
    rc = app_main([
        "--replay-episode", str(ep_path),
        "--headless",
        "--max-frames", "10",
        "--width", "320",
        "--height", "240",
        "--output-video", str(replay_mp4),
    ])
    assert rc == 0
    assert replay_mp4.exists() and replay_mp4.stat().st_size > 1000

    # 5. Test RL Environment Interface (reset, step, validated decomposed rewards)
    env = HumanoidImitationRLEnv(DEFAULT_SCENE_XML, reference_npz_path=ep_path)
    obs0 = env.reset()
    assert obs0.shape == (env.obs_dim,)
    obs1, rew, term, trunc, info = env.step(np.zeros(env.action_dim))
    assert obs1.shape == (env.obs_dim,)
    assert np.isfinite(rew)
    assert info.wrist_error_m < 0.05
    assert term is False
    env.close()


def test_mediapipe_models_load_and_run_on_blank_frame() -> None:
    with PoseHandTracker(DEFAULT_POSE_MODEL, DEFAULT_HAND_MODEL, enable_hands=True) as tracker:
        blank = np.zeros((240, 320, 3), dtype=np.uint8)
        res = tracker.process(blank, timestamp_ms=33)
        assert res.pose_detected is False
        assert res.occlusion_warning is True
        assert res.tracking_valid is False
        assert res.left_hand is None
        assert res.right_hand is None


def test_adaptive_trajectory_generator_9_scenarios_and_safety_supervisor() -> None:
    """Tests all 9 Phase-8 scenarios on AdaptiveTrajectoryGenerator + SafetySupervisor + Feedback-Aware JointPDController:
    1. Stationary tracking
    2. Slow motion
    3. Fast motion
    4. Target reversal (smooth replan without discontinuity)
    5. Sudden implausible target jump (discontinuity detection & rejection)
    6. Occlusion (hold then neutral relaxation)
    7. Low confidence (bounded degradation & smooth recovery)
    8. Joint-limit approach (position & boundary velocity clamping)
    9. Repeated cyclical movements (head-to-head comparison vs legacy filter+controller)
    """
    names = ["waist_yaw_joint", "left_shoulder_pitch_joint", "left_elbow_joint", "left_hand_index_0_joint"]
    lower = np.array([-1.5, -2.0, -1.0, 0.0], dtype=np.float64)
    upper = np.array([1.5, 2.0, 2.0, 1.5], dtype=np.float64)
    neutral = np.array([0.0, 0.2, 1.0, 0.1], dtype=np.float64)

    traj = AdaptiveTrajectoryGenerator(names, lower, upper, neutral_q=neutral)
    ctrl = JointPDController(names, lower, upper, natural_freq_hz=16.0)
    traj.reset(neutral, initial_t=0.0)
    ctrl.reset(neutral, initial_t=0.0)

    q_sim = neutral.copy()
    v_sim = np.zeros_like(neutral)
    dt = 1.0 / 30.0
    t = 0.0

    # 1. Stationary tracking with camera micro-tremor -> stationary jitter must be near zero
    rng = np.random.default_rng(123)
    stat_positions: list[np.ndarray] = []
    for _ in range(20):
        t += dt
        noisy_target = neutral + rng.normal(0.0, 0.002, size=4)
        tr = traj.step(noisy_target, t, q_actual=q_sim, v_actual=v_sim)
        cr = ctrl.step(tr.q_ref, t, v_commanded=tr.v_ref, q_measured=q_sim, q_dot_measured=v_sim, q_raw_ik=noisy_target)
        q_sim, v_sim = cr.q_actual.copy(), cr.q_dot_actual.copy()
        stat_positions.append(q_sim)
    stat_jitter = float(np.mean(np.abs(np.diff(np.stack(stat_positions), axis=0))))
    assert stat_jitter < 5e-4

    # 2. Slow motion ramp -> tracks smoothly with low lag
    for i in range(1, 21):
        t += dt
        slow_target = neutral + np.array([0.1, 0.3, -0.2, 0.4]) * (i / 20.0)
        tr = traj.step(slow_target, t, q_actual=q_sim, v_actual=v_sim)
        cr = ctrl.step(tr.q_ref, t, v_commanded=tr.v_ref, q_measured=q_sim, q_dot_measured=v_sim, q_raw_ik=slow_target)
        q_sim, v_sim = cr.q_actual.copy(), cr.q_dot_actual.copy()
    assert cr.tracking_rmse_rad < 0.015

    # 3. Fast genuine motion + 4. Target reversal -> triggers replan_event, respects velocity/acc/jerk limits
    saw_replan = False
    for i in range(1, 31):
        t += dt
        phase = 1.0 if i <= 15 else -1.0
        fast_target = neutral + phase * np.array([0.3, 0.8, -0.4, 0.6])
        tr = traj.step(fast_target, t, confidence=np.ones(4), q_actual=q_sim, v_actual=v_sim)
        if tr.replan_event:
            saw_replan = True
        cr = ctrl.step(tr.q_ref, t, v_commanded=tr.v_ref, q_measured=q_sim, q_dot_measured=v_sim, q_raw_ik=fast_target)
        q_sim, v_sim = cr.q_actual.copy(), cr.q_dot_actual.copy()
        assert np.all(np.abs(tr.v_ref) <= traj.supervisor.max_velocities + 1e-5)
        assert np.all(np.abs(tr.a_ref) <= traj.supervisor.max_accelerations + 1e-4)
    assert saw_replan is True

    # 5. Sudden implausible target jump (e.g., 1.8 rad single-frame landmark glitch) -> rejected_target_event
    t += dt
    q_before_spike = q_sim.copy()
    glitch_target = q_sim + np.array([1.4, -1.8, 1.5, 1.3])
    tr_glitch = traj.step(
        glitch_target,
        t,
        confidence=np.full(4, 0.30),
        q_actual=q_sim,
        v_actual=v_sim,
        ik_error_m=0.14,
    )
    assert tr_glitch.rejected_target_event is True
    assert len(tr_glitch.rejected_joint_names) > 0
    # Reference must not jump violently on a rejected target
    assert float(np.max(np.abs(tr_glitch.q_ref - q_before_spike))) < 0.12

    # 6. Occlusion & 7. Low confidence -> Stage A hold (<=0.5s), then Stage B neutral_relax (>0.5s), then smooth recovery
    modes_seen: set[str] = set()
    for i in range(28):
        t += dt
        tr_occ = traj.step(
            glitch_target,
            t,
            confidence=np.full(4, 0.10),
            q_actual=q_sim,
            v_actual=v_sim,
            occlusion_warning=True,
        )
        modes_seen.add(tr_occ.degradation_mode)
        cr = ctrl.step(tr_occ.q_ref, t, v_commanded=tr_occ.v_ref, q_measured=q_sim, q_dot_measured=v_sim)
        q_sim, v_sim = cr.q_actual.copy(), cr.q_dot_actual.copy()
    assert "confidence_hold" in modes_seen
    assert "neutral_relax" in modes_seen

    # Recovery after occlusion
    for _ in range(15):
        t += dt
        tr_rec = traj.step(neutral, t, confidence=np.ones(4), q_actual=q_sim, v_actual=v_sim, occlusion_warning=False)
        cr = ctrl.step(tr_rec.q_ref, t, v_commanded=tr_rec.v_ref, q_measured=q_sim, q_dot_measured=v_sim)
        q_sim, v_sim = cr.q_actual.copy(), cr.q_dot_actual.copy()
    assert tr_rec.degradation_mode == "nominal"
    assert float(np.max(np.abs(q_sim - neutral))) < 0.08

    # 8. Joint-limit approach + NaN safety supervisor check
    t += dt
    tr_lim = traj.step(np.array([10.0, -10.0, np.nan, 5.0]), t, q_actual=q_sim, v_actual=v_sim)
    assert len(tr_lim.clipped_joint_names) >= 3
    assert np.all(np.isfinite(tr_lim.q_ref))
    assert np.all(tr_lim.q_ref <= traj.supervisor.safe_upper + 1e-7)
    assert np.all(tr_lim.q_ref >= traj.supervisor.safe_lower - 1e-7)

    # 9. Head-to-head benchmark on repeated sinusoidal tracking: New Adaptive+Feedforward vs Legacy Filter+PD
    traj_new = AdaptiveTrajectoryGenerator(names, lower, upper, neutral_q=neutral)
    ctrl_new = JointPDController(names, lower, upper, natural_freq_hz=16.0, feedforward_vel_gain=0.82)
    traj_new.reset(neutral, initial_t=0.0)
    ctrl_new.reset(neutral, initial_t=0.0)

    legacy_filter = JointSafetyFilter(names, lower, upper)
    ctrl_old = JointPDController(names, lower, upper, natural_freq_hz=14.0, feedforward_vel_gain=0.0)
    legacy_filter.reset(neutral)
    ctrl_old.reset(neutral, initial_t=0.0)

    q_new = neutral.copy()
    v_new = np.zeros_like(neutral)
    q_old = neutral.copy()
    v_old = np.zeros_like(neutral)
    errs_new: list[float] = []
    errs_old: list[float] = []

    for k in range(1, 90):
        tk = k / 30.0
        clean_target = neutral + np.array([0.25, 0.55, -0.35, 0.45]) * math.sin(3.2 * tk)
        # New pipeline
        tr_n = traj_new.step(clean_target, tk, q_actual=q_new, v_actual=v_new)
        cr_n = ctrl_new.step(tr_n.q_ref, tk, v_commanded=tr_n.v_ref, q_measured=q_new, q_dot_measured=v_new, q_raw_ik=clean_target)
        q_new, v_new = cr_n.q_actual.copy(), cr_n.q_dot_actual.copy()
        errs_new.append(float(np.sqrt(np.mean((clean_target - q_new) ** 2))))

        # Legacy pipeline (filter without velocity feedforward)
        sr_o = legacy_filter.apply(clean_target, tk)
        cr_o = ctrl_old.step(sr_o.q_safe, tk, q_measured=q_old, q_dot_measured=v_old)
        q_old, v_old = cr_o.q_actual.copy(), cr_o.q_dot_actual.copy()
        errs_old.append(float(np.sqrt(np.mean((clean_target - q_old) ** 2))))

    assert float(np.mean(errs_new)) < float(np.mean(errs_old))


def test_motion_reliability_benchmark_suite_reproducibility_and_regression(tmp_path: Path) -> None:
    """Comprehensive Phase-5 regression test covering:
    1. All 15 benchmark scenarios execute without a webcam and pass on current controller.
    2. Trajectory continuity, tracking behavior, safety constraint enforcement (0 violations).
    3. Invalid numerical inputs (NaN, +Inf, -Inf, divergent IK) are 100% caught with 0 unhandled incidents.
    4. Recovery behavior after disturbances & timing irregularities (long 120ms & irregular 8-110ms intervals).
    5. Exact deterministic reproducibility across runs with the same seed (excluding wall-clock step latency).
    6. Metrics correctness & explicit scenario failure detection when strict criteria are violated.
    7. JSON, CSV, and Markdown export integrity.
    """
    json_p = tmp_path / "bench.json"
    csv_p = tmp_path / "bench.csv"
    md_p = tmp_path / "bench.md"

    rep1 = run_motion_reliability_benchmark(
        DEFAULT_SCENE_XML,
        seed=42,
        output_json=json_p,
        output_csv=csv_p,
        output_md=md_p,
    )
    rep2 = run_motion_reliability_benchmark(DEFAULT_SCENE_XML, seed=42)

    assert rep1.total_scenarios == 15
    assert rep1.passed_scenarios_current == 15
    assert rep1.failed_scenarios_current == 0
    assert json_p.exists() and csv_p.exists() and md_p.exists()

    # Verify zero unhandled numerical incidents and zero kinematic constraint violations across all 15 scenarios
    ac = rep1.aggregate_current
    assert ac["total_unhandled_numerical_incidents"] == 0.0
    assert ac["total_caught_numerical_faults"] >= 3.0
    assert ac["total_position_violations"] == 0.0
    assert ac["total_velocity_violations"] == 0.0
    assert ac["total_acceleration_violations"] == 0.0
    assert ac["total_jerk_violations"] == 0.0
    assert ac["mean_false_rejection_rate_pct"] < 1.0

    # Verify current adaptive+feedforward controller outperforms baseline on aggregate Target->Sim RMS
    ab = rep1.aggregate_baseline
    assert ac["mean_target_vs_sim_rms_rad"] < ab["mean_target_vs_sim_rms_rad"]
    assert ac["mean_vel_rms_rad_s"] < ab["mean_vel_rms_rad_s"]

    # Verify exact deterministic reproducibility of all simulated trajectories and error metrics across rep1 and rep2
    for r1, r2 in zip(rep1.current_results, rep2.current_results):
        assert r1.scenario_name == r2.scenario_name
        assert r1.passed == r2.passed
        assert abs(r1.target_vs_sim_rms_error_rad - r2.target_vs_sim_rms_error_rad) < 1e-12
        assert abs(r1.ref_vs_sim_rms_error_rad - r2.ref_vs_sim_rms_error_rad) < 1e-12
        assert abs(r1.vel_ref_vs_sim_rms_error_rad_s - r2.vel_ref_vs_sim_rms_error_rad_s) < 1e-12
        assert r1.target_rejection_count == r2.target_rejection_count
        assert r1.replan_count == r2.replan_count

    # Verify explicit scenario failure detection when an impossible threshold is supplied
    sim = UnitreeG1Simulator(DEFAULT_SCENE_XML, render_width=160, render_height=120)
    try:
        retargeter = UnitreeG1Retargeter(sim.model)
        scenarios = build_benchmark_scenarios(
            retargeter.joint_names,
            retargeter.lower_limits,
            retargeter.upper_limits,
            retargeter.neutral_controlled_q(),
            seed=42,
        )
        sc_id, sc_name, sc_steps, _ = scenarios[2]  # fast_feasible_motion
        fail_res = execute_single_scenario(
            sc_id,
            sc_name,
            sc_steps,
            {"max_target_rms_rad": 1e-7},  # deliberately impossible criterion
            sim=sim,
            retargeter=retargeter,
            controller_mode="adaptive_current",
        )
        assert fail_res.passed is False
        assert len(fail_res.failure_reasons) >= 1
        assert "target_vs_sim_rms" in fail_res.failure_reasons[0]
    finally:
        sim.close()

    md_text = format_benchmark_report_text(rep1)
    assert "stationary_target_tracking" in md_text
    assert "invalid_numerical_inputs" in md_text
    assert "Weakest Scenarios" in md_text


def test_demonstration_dataset_lifecycle_validation_quality_manifest_export_and_replay(tmp_path: Path) -> None:
    """Comprehensive Phase-9 test covering all 11 required dataset & quality pipeline verification areas:
    1. Recording lifecycle (start, pause, resume, stop, save, discard)
    2. Schema v2.0 validation (all 36 required arrays, dimensions, joint ordering, coordinate conventions)
    3. Timestamp consistency (monotonicity, duplicate timestamp detection, dropped frame intervals)
    4. Missing signals detection
    5. Invalid numerical values detection (NaN/Inf in joints, unmasked NaN in pose, out-of-range confidence)
       and safe copy-only repair (`repair_episode_copy`) preserving original data untouched
    6. Explainable quality assessment (`accepted`, `review_required`, `rejected`, configurable thresholds,
       and guarantee that critical failures cannot be hidden by high sub-scores)
    7. Multi-episode dataset organization & `manifest.json` generation (+ accidental overwrite protection)
    8. Reproducible curated export (`export_accepted_dataset` -> `consolidated_dataset.npz` & `export_manifest.json`)
    9. Offline episode replay & 6-panel visualization (`save_trajectory_comparison_plot`)
    10. Version compatibility (`1.0`, `2.0` accepted; incompatible `"9.9"` rejected)
    11. Deterministic checksum & export reproducibility
    """
    sim = UnitreeG1Simulator(DEFAULT_SCENE_XML, render_width=240, render_height=180)
    retargeter = UnitreeG1Retargeter(sim.model)
    joint_names = retargeter.joint_names
    n_j = len(joint_names)
    neutral_q = retargeter.neutral_controlled_q()
    sim.close()

    # ------------------------------------------------------------------
    # 1. Recording Lifecycle: start -> append -> pause -> ignored append -> resume -> stop -> save / discard
    # ------------------------------------------------------------------
    rec = TrajectoryRecorder(joint_names=joint_names, task_label="pick_and_place")
    rec.start(task_label="bimanual_wave", recording_conditions="unit_test_synthetic")
    assert rec.status == "recording"

    pose_template = np.zeros((33, 3), dtype=np.float32)
    pose_template[:, 2] = -0.5

    for i in range(8):
        ok = rec.append(
            timestamp=i / 30.0,
            frame_index=i,
            pose_3d=pose_template + i * 0.002,
            pose_2d=np.full((33, 3), 0.5, dtype=np.float32),
            pose_conf=np.full(33, 0.92, dtype=np.float32),
            pose_vis=np.full(33, 0.92, dtype=np.float32),
            q_target=neutral_q,
            q_filtered=neutral_q,
            v_ref=np.zeros(n_j),
            a_ref=np.zeros(n_j),
            j_ref=np.zeros(n_j),
            q_ctrl_cmd=neutral_q,
            applied_torques_nm=np.zeros(n_j),
            q_actual=neutral_q,
            q_dot_actual=np.zeros(n_j),
            ik_error_m=0.004,
            occlusion_flag=False,
        )
        assert ok is True
    assert len(rec.timestamps) == 8

    # Pause recording -> append must return False and not grow buffer
    rec.pause()
    assert rec.status == "paused"
    assert rec.paused_segments_count == 1
    assert rec.append(timestamp=99.0, pose_3d=pose_template, q_target=neutral_q, q_actual=neutral_q, ik_error_m=0.0, occlusion_flag=False) is False
    assert len(rec.timestamps) == 8

    # Resume recording -> append succeeds
    rec.resume()
    assert rec.status == "recording"
    for i in range(8, 16):
        assert rec.append(
            timestamp=i / 30.0,
            frame_index=i,
            pose_3d=pose_template + i * 0.002,
            pose_2d=np.full((33, 3), 0.5, dtype=np.float32),
            pose_conf=np.full(33, 0.92, dtype=np.float32),
            pose_vis=np.full(33, 0.92, dtype=np.float32),
            q_target=neutral_q,
            q_filtered=neutral_q,
            q_actual=neutral_q,
            ik_error_m=0.004,
            occlusion_flag=False,
        ) is True
    assert len(rec.timestamps) == 16

    rec.stop()
    assert rec.status == "stopped"
    assert rec.append(timestamp=100.0, pose_3d=pose_template, q_target=neutral_q, q_actual=neutral_q, ik_error_m=0.0, occlusion_flag=False) is False

    ep_accepted_path = tmp_path / "ep_accepted.npz"
    rec.episode_id = "ep_accepted_01"
    rec.save(ep_accepted_path, allow_overwrite=False)
    assert rec.status == "saved"
    assert ep_accepted_path.exists()
    assert ep_accepted_path.with_suffix(".meta.json").exists()

    # Overwrite protection check
    try:
        rec.save(ep_accepted_path, allow_overwrite=False)
        raise AssertionError("Expected FileExistsError when allow_overwrite=False")
    except FileExistsError:
        pass

    # Discard lifecycle check
    rec_discard = TrajectoryRecorder(joint_names=joint_names)
    rec_discard.append(0.0, pose_template, neutral_q, neutral_q, 0.005, False)
    rec_discard.discard()
    assert rec_discard.status == "discarded"
    assert len(rec_discard.timestamps) == 0
    try:
        rec_discard.save(tmp_path / "should_not_exist.npz")
        raise AssertionError("Expected RuntimeError when saving a discarded recorder")
    except RuntimeError:
        pass

    # ------------------------------------------------------------------
    # 2, 3, 4, 5, 10. Schema Validation, Timestamps, Missing Signals, Invalid Numerics, Version Compatibility
    # ------------------------------------------------------------------
    validator = EpisodeValidator(expected_joint_names=joint_names)
    val_good = validator.validate(ep_accepted_path)
    assert val_good.is_valid is True
    assert val_good.schema_version == DATASET_SCHEMA_VERSION
    assert val_good.version_compatible is True
    assert val_good.num_frames == 16
    assert val_good.num_joints == n_j
    assert len(val_good.errors) == 0

    # Create a corrupted episode with: duplicate timestamp, non-finite q_actual, out-of-range confidence, and missing signal
    corrupt_path = tmp_path / "ep_corrupt.npz"
    d_corrupt = dict(np.load(ep_accepted_path, allow_pickle=False))
    d_corrupt["episode_id"] = np.array("ep_corrupt_03")
    ts_bad = d_corrupt["timestamps"].copy()
    ts_bad[5] = ts_bad[4]  # duplicate timestamp
    ts_bad[6] = ts_bad[5] - 0.05  # non-monotonic backward jump
    d_corrupt["timestamps"] = ts_bad
    q_bad = d_corrupt["q_actual"].copy()
    q_bad[3, 0] = np.nan  # non-finite joint measurement
    d_corrupt["q_actual"] = q_bad
    conf_bad = d_corrupt["pose_confidence"].copy()
    conf_bad[2, 0] = 1.75  # invalid confidence > 1.0
    d_corrupt["pose_confidence"] = conf_bad
    d_corrupt.pop("v_ref")  # missing required v2.0 signal
    np.savez_compressed(corrupt_path, **d_corrupt)

    val_corrupt = validator.validate(corrupt_path)
    assert val_corrupt.is_valid is False
    assert "v_ref" in val_corrupt.missing_signals
    assert val_corrupt.timestamps_monotonic is False
    assert val_corrupt.duplicate_timestamp_count >= 1
    assert val_corrupt.non_finite_joint_count == 1
    assert val_corrupt.invalid_confidence_count == 1

    # Test safe copy-only repair (original file must remain untouched!)
    repair_src_path = tmp_path / "ep_repairable.npz"
    d_rep_src = dict(np.load(ep_accepted_path, allow_pickle=False))
    d_rep_src["timestamps"][4] = d_rep_src["timestamps"][3]  # duplicate timestamp
    d_rep_src["pose_confidence"][1, 0] = 1.5  # out-of-range confidence
    np.savez_compressed(repair_src_path, **d_rep_src)

    repaired_path = tmp_path / "ep_repaired_copy.npz"
    _, repair_notes = validator.repair_episode_copy(repair_src_path, repaired_path)
    assert len(repair_notes) >= 2
    # Original still fails validation (not silently altered!)
    assert validator.validate(repair_src_path).is_valid is False
    # Repaired copy passes validation
    assert validator.validate(repaired_path).is_valid is True

    # Test incompatible schema version handling ("9.9")
    incompat_path = tmp_path / "ep_v99.npz"
    d_v99 = dict(np.load(ep_accepted_path, allow_pickle=False))
    d_v99["schema_version"] = np.array("9.9")
    np.savez_compressed(incompat_path, **d_v99)
    val_v99 = validator.validate(incompat_path)
    assert val_v99.version_compatible is False
    assert val_v99.is_valid is False

    # ------------------------------------------------------------------
    # 6. Demonstration Quality Assessment (`accepted`, `review_required`, `rejected`)
    # ------------------------------------------------------------------
    assessor = DemonstrationQualityAssessor()
    q_good = assessor.assess(ep_accepted_path, validation_report=val_good)
    assert q_good.classification == "accepted"
    assert q_good.overall_score >= 80.0
    assert len(q_good.critical_failures) == 0

    # Create a "review_required" episode (moderate perception confidence = 0.52, valid schema)
    ep_review_path = tmp_path / "ep_review.npz"
    d_rev = dict(np.load(ep_accepted_path, allow_pickle=False))
    d_rev["episode_id"] = np.array("ep_review_02")
    d_rev["pose_confidence"] = np.full_like(d_rev["pose_confidence"], 0.52)
    np.savez_compressed(ep_review_path, **d_rev)
    q_rev = assessor.assess(ep_review_path)
    assert q_rev.classification == "review_required"
    assert len(q_rev.review_reasons) >= 1
    assert len(q_rev.critical_failures) == 0

    # Corrupted episode must be classified as "rejected" even if other sub-scores are high
    q_rej = assessor.assess(corrupt_path, validation_report=val_corrupt)
    assert q_rej.classification == "rejected"
    assert len(q_rej.critical_failures) >= 1

    # ------------------------------------------------------------------
    # 7, 8, 11. Dataset Organization, Manifest, Curated Export & Reproducibility
    # ------------------------------------------------------------------
    ds_dir = tmp_path / "dataset_store"
    mgr = DemonstrationDatasetManager(ds_dir, expected_joint_names=joint_names)
    meta1 = mgr.register_episode(ep_accepted_path, episode_id="ep_accepted_01")
    meta2 = mgr.register_episode(ep_review_path, episode_id="ep_review_02")
    meta3 = mgr.register_episode(corrupt_path, episode_id="ep_corrupt_03")

    assert meta1.quality["classification"] == "accepted"
    assert meta2.quality["classification"] == "review_required"
    assert meta3.quality["classification"] == "rejected"

    # Prevent accidental overwrite in dataset manager
    try:
        mgr.register_episode(ep_accepted_path, episode_id="ep_accepted_01", allow_overwrite=False)
        raise AssertionError("Expected FileExistsError on duplicate episode registration")
    except FileExistsError:
        pass

    manifest = mgr.rebuild_manifest()
    assert manifest["total_episodes"] == 3
    assert manifest["accepted_episodes_count"] == 1
    assert manifest["review_required_episodes_count"] == 1
    assert manifest["rejected_episodes_count"] == 1
    assert manifest["accepted_frames"] == 16

    export_dir_1 = tmp_path / "export_run_1"
    export_dir_2 = tmp_path / "export_run_2"
    exp1 = mgr.export_accepted_dataset(export_dir_1)
    exp2 = mgr.export_accepted_dataset(export_dir_2)
    assert exp1["exported_episodes_count"] == 1
    assert exp1["exported_frames_count"] == 16
    assert (export_dir_1 / "consolidated_dataset.npz").exists()
    assert (export_dir_1 / "export_manifest.json").exists()
    # Deterministic export verification
    d_c1 = np.load(export_dir_1 / "consolidated_dataset.npz")
    d_c2 = np.load(export_dir_2 / "consolidated_dataset.npz")
    assert np.array_equal(d_c1["q_actual"], d_c2["q_actual"])
    assert np.array_equal(d_c1["episode_boundaries"], np.array([[0, 16]], dtype=np.int32))

    # ------------------------------------------------------------------
    # 9. Episode Replay & 6-Panel Audit Visualization Plot
    # ------------------------------------------------------------------
    plot_png = tmp_path / "audit_6panel.png"
    save_trajectory_comparison_plot(ep_accepted_path, plot_png)
    assert plot_png.exists() and plot_png.stat().st_size > 4000

    replayed_npz = tmp_path / "replayed_out.npz"
    rc = app_main([
        "--replay-episode", str(ep_accepted_path),
        "--headless",
        "--save-trajectory", str(replayed_npz),
    ])
    assert rc == 0
    assert replayed_npz.exists()
    val_replayed = validator.validate(replayed_npz)
    assert val_replayed.is_valid is True
    assert val_replayed.num_frames == 16


def test_dataset_integrity_hardening_all_signals_sync_atomic_export_and_quality(tmp_path: Path) -> None:
    """Comprehensive Phase-6 Dataset Integrity Hardening regression suite covering:
    1. NaN and Inf across EVERY critical numeric signal in Schema v2.0 (all 24 always-finite signals + 4 perception landmark signals).
    2. Missing landmarks and validity masks (legitimate missing hands/occluded pose accepted; unmasked or Inf rejected).
    3. Timestamp synchronization anomalies (non-monotonic control_timestamps, duplicate control_timestamps, inter-clock drift).
    4. Duplicate, negative, and non-monotonic frame_indices + timestamp/frame alignment anomalies.
    5. Episode ID path traversal prevention (`../`, `/`, `\\`, null bytes, invalid characters).
    6. Metadata ID mismatch detection (NPZ internal `episode_id` != sidecar `.meta.json` or registration ID).
    7. Export overwrite protection (`FileExistsError` when `allow_overwrite=False`).
    8. Export interruption / failure cleanup (no leftover `.staging_*` directories when export fails mid-flight).
    9. Stale export contamination prevention (atomic swap removes stale files when `allow_overwrite=True`).
    10. Source file missing or tampered (SHA-256 mismatch) during export.
    11. Every `QualityThresholds` parameter actively used + separation of structural, numerical, physical, and quality rejections.
    12. Valid fast movement not automatically rejected due to high raw jerk.
    """
    import json

    sim = UnitreeG1Simulator(DEFAULT_SCENE_XML, render_width=160, render_height=120)
    retargeter = UnitreeG1Retargeter(sim.model)
    joint_names = retargeter.joint_names
    n_j = len(joint_names)
    neutral_q = retargeter.neutral_controlled_q()
    sim.close()

    # Build a clean baseline Schema v2.0 episode
    rec = TrajectoryRecorder(joint_names=joint_names, task_label="hardening_test")
    rec.start(task_label="hardening_test")
    rec.episode_id = "ep_baseline_clean"
    pose_ok = np.zeros((33, 3), dtype=np.float32)
    pose_ok[:, 2] = -0.55
    hand_ok = np.zeros((21, 3), dtype=np.float32)

    for i in range(20):
        t = i / 30.0
        rec.append(
            timestamp=t,
            frame_index=i,
            control_timestamp=t + 0.002,
            pose_3d=pose_ok + i * 0.001,
            pose_2d=np.full((33, 3), 0.5, dtype=np.float32),
            pose_conf=np.full(33, 0.94, dtype=np.float32),
            pose_vis=np.full(33, 0.94, dtype=np.float32),
            left_hand_pts=hand_ok,
            right_hand_pts=hand_ok,
            left_hand_score=0.95,
            right_hand_score=0.95,
            q_target=neutral_q,
            q_filtered=neutral_q,
            v_ref=np.zeros(n_j),
            a_ref=np.zeros(n_j),
            j_ref=np.zeros(n_j),
            q_ctrl_cmd=neutral_q,
            applied_torques_nm=np.zeros(n_j),
            q_actual=neutral_q,
            q_dot_actual=np.zeros(n_j),
            ik_error_m=0.004,
            ik_orientation_error_rad=0.01,
            occlusion_flag=False,
        )
    rec.stop()
    clean_npz = tmp_path / "ep_baseline_clean.npz"
    rec.save(clean_npz)
    base_dict = {k: np.asarray(v).copy() for k, v in np.load(clean_npz, allow_pickle=False).items()}

    validator = EpisodeValidator(expected_joint_names=joint_names)
    assessor = DemonstrationQualityAssessor()
    assert validator.validate(clean_npz).is_valid is True

    # ------------------------------------------------------------------
    # 1. NaN and Inf across EVERY always-finite numeric signal in Schema v2.0
    # ------------------------------------------------------------------
    for sig_name in ALWAYS_FINITE_NUMERIC_SIGNALS:
        for bad_val, label in ((np.nan, "nan"), (np.inf, "posinf"), (-np.inf, "neginf")):
            d_mut = {k: v.copy() for k, v in base_dict.items()}
            arr = d_mut[sig_name].astype(np.float64)
            arr.flat[min(2, arr.size - 1)] = bad_val
            d_mut[sig_name] = arr
            mut_p = tmp_path / f"mut_{sig_name}_{label}.npz"
            np.savez_compressed(mut_p, **d_mut)
            rep = validator.validate(mut_p, check_sidecar_agreement=False)
            assert rep.is_valid is False, f"Expected validation failure for {sig_name}={label}"
            assert rep.numerical_integrity_ok is False
            assert sig_name in rep.non_finite_signal_counts
            q_rep = assessor.assess(mut_p, validation_report=rep)
            assert q_rep.classification == "rejected"
            assert q_rep.rejection_category == "numerical_integrity"

    # ------------------------------------------------------------------
    # 2. Missing landmarks and validity masks (legitimate vs corrupted)
    # ------------------------------------------------------------------
    # (a) Legitimate missing hands (hand_scores=0, left_hand_3d=NaN) and legitimate occluded pose frame
    d_legit = {k: v.copy() for k, v in base_dict.items()}
    d_legit["left_hand_3d"][:] = np.nan
    d_legit["hand_scores"][:, 0] = 0.0
    d_legit["human_pose_3d"][10] = np.nan
    d_legit["human_pose_2d"][10] = np.nan
    d_legit["occlusion_flag"][10] = True
    d_legit["sample_valid"][10] = False
    legit_p = tmp_path / "legit_missing_obs.npz"
    np.savez_compressed(legit_p, **d_legit)
    rep_legit = validator.validate(legit_p, check_sidecar_agreement=False)
    assert rep_legit.is_valid is True
    assert rep_legit.numerical_integrity_ok is True

    # (b) Corrupted hand landmarks: hand_scores > 0 but left_hand_3d has NaN, or right_hand_3d has Inf
    for h_sig, side_idx, bad_val in (("left_hand_3d", 0, np.nan), ("right_hand_3d", 1, np.inf), ("human_pose_2d", 0, np.inf)):
        d_hbad = {k: v.copy() for k, v in base_dict.items()}
        d_hbad[h_sig][4, 0, 0] = bad_val
        hbad_p = tmp_path / f"bad_{h_sig}.npz"
        np.savez_compressed(hbad_p, **d_hbad)
        rep_h = validator.validate(hbad_p, check_sidecar_agreement=False)
        assert rep_h.is_valid is False
        assert rep_h.numerical_integrity_ok is False
        assert h_sig in rep_h.non_finite_signal_counts

    # ------------------------------------------------------------------
    # 3 & 4. Timestamp synchronization anomalies & frame_indices validation
    # ------------------------------------------------------------------
    # (a) Non-monotonic control_timestamps
    d_ct_bad = {k: v.copy() for k, v in base_dict.items()}
    d_ct_bad["control_timestamps"][8] = d_ct_bad["control_timestamps"][7] - 0.02
    ct_p = tmp_path / "bad_ctrl_ts.npz"
    np.savez_compressed(ct_p, **d_ct_bad)
    rep_ct = validator.validate(ct_p, check_sidecar_agreement=False)
    assert rep_ct.is_valid is False
    assert rep_ct.control_timestamps_monotonic is False
    assert rep_ct.synchronization_integrity_ok is False

    # (b) Inter-clock synchronization drift anomaly (control_timestamps step jumps by 1.2s while presentation advances 33ms)
    d_drift = {k: v.copy() for k, v in base_dict.items()}
    d_drift["control_timestamps"][10:] += 1.25
    drift_p = tmp_path / "bad_sync_drift.npz"
    np.savez_compressed(drift_p, **d_drift)
    rep_drift = validator.validate(drift_p, check_sidecar_agreement=False)
    assert rep_drift.is_valid is False
    assert rep_drift.sync_drift_anomalies >= 1
    assert rep_drift.synchronization_integrity_ok is False

    # (c) Duplicate and negative frame_indices + timestamp/frame alignment anomaly
    d_fdup = {k: v.copy() for k, v in base_dict.items()}
    d_fdup["frame_indices"][6] = d_fdup["frame_indices"][5]
    fdup_p = tmp_path / "bad_frame_dup.npz"
    np.savez_compressed(fdup_p, **d_fdup)
    rep_fdup = validator.validate(fdup_p, check_sidecar_agreement=False)
    assert rep_fdup.is_valid is False
    assert rep_fdup.duplicate_frame_index_count >= 1
    assert rep_fdup.frame_indices_valid is False

    d_falign = {k: v.copy() for k, v in base_dict.items()}
    d_falign["timestamps"][12:] += 2.0  # 2.0s jump on a single frame_index increment (+1)
    d_falign["control_timestamps"][12:] += 2.0
    falign_p = tmp_path / "bad_frame_align.npz"
    np.savez_compressed(falign_p, **d_falign)
    rep_falign = validator.validate(falign_p, check_sidecar_agreement=False)
    assert rep_falign.is_valid is False
    assert rep_falign.timestamp_frame_alignment_anomalies >= 1

    # ------------------------------------------------------------------
    # 5 & 6. Episode ID path traversal & Metadata ID mismatch
    # ------------------------------------------------------------------
    for unsafe_id in ("../escape", "sub/ep1", "sub\\ep1", "..", "ep..01", "ep space", ""):
        try:
            validate_safe_episode_id(unsafe_id)
            raise AssertionError(f"Expected ValueError for unsafe episode_id '{unsafe_id}'")
        except ValueError:
            pass

    ds_mgr = DemonstrationDatasetManager(tmp_path / "hardened_ds", expected_joint_names=joint_names)
    for unsafe_id in ("../escape", "a/b"):
        try:
            ds_mgr.register_episode(clean_npz, episode_id=unsafe_id)
            raise AssertionError(f"Expected ValueError when registering unsafe episode_id '{unsafe_id}'")
        except ValueError:
            pass

    # Metadata ID mismatch: NPZ internal episode_id='ep_baseline_clean' != requested 'ep_different_id'
    try:
        ds_mgr.register_episode(clean_npz, episode_id="ep_different_id")
        raise AssertionError("Expected ValueError on NPZ vs registration episode_id mismatch")
    except ValueError:
        pass

    # Sidecar `.meta.json` ID mismatch detection
    tampered_meta_npz = tmp_path / "ep_sidecar_mismatch.npz"
    np.savez_compressed(tampered_meta_npz, **base_dict)
    tampered_meta_npz.with_suffix(".meta.json").write_text(
        json.dumps({"episode_id": "wrong_sidecar_id"}),
        encoding="utf-8",
    )
    rep_mismatch = validator.validate(tampered_meta_npz, check_sidecar_agreement=True)
    assert rep_mismatch.is_valid is False
    assert rep_mismatch.metadata_id_matches is False
    assert rep_mismatch.structural_integrity_ok is False

    # ------------------------------------------------------------------
    # 7, 8, 9, 10. Atomic Export, Overwrite Protection, Cleanup, Stale Files & Missing Source
    # ------------------------------------------------------------------
    ds_mgr.register_episode(clean_npz, episode_id="ep_baseline_clean")
    exp_target = tmp_path / "curated_export"
    stale_marker = exp_target / "stale_leftover.txt"

    # First export succeeds
    res_exp1 = ds_mgr.export_accepted_dataset(exp_target, allow_overwrite=False)
    assert res_exp1["exported_episodes_count"] == 1

    # (7) Export overwrite protection: second export with allow_overwrite=False must fail with FileExistsError
    try:
        ds_mgr.export_accepted_dataset(exp_target, allow_overwrite=False)
        raise AssertionError("Expected FileExistsError when exporting into non-empty directory with allow_overwrite=False")
    except FileExistsError:
        pass

    # (9) Stale export contamination: place a stale file in exp_target, then re-export with allow_overwrite=True
    stale_marker.write_text("stale artifact", encoding="utf-8")
    assert stale_marker.exists()
    ds_mgr.export_accepted_dataset(exp_target, allow_overwrite=True)
    assert not stale_marker.exists(), "Stale file must be removed by atomic staging swap"
    assert (exp_target / "consolidated_dataset.npz").exists()

    # (8 & 10) Source file missing during export -> raises FileNotFoundError, leaves existing export intact, cleans up staging
    ep_stored_npz = ds_mgr.episodes_dir / "ep_baseline_clean.npz"
    backup_npz = tmp_path / "backup_ep.npz"
    ep_stored_npz.rename(backup_npz)
    try:
        ds_mgr.export_accepted_dataset(exp_target, allow_overwrite=True)
        raise AssertionError("Expected FileNotFoundError when source episode NPZ is missing on disk")
    except FileNotFoundError:
        pass
    finally:
        backup_npz.rename(ep_stored_npz)

    # Verify existing export was preserved untouched and no `.staging_*` directories leaked
    assert (exp_target / "consolidated_dataset.npz").exists()
    staging_leaks = list(tmp_path.glob(".staging_*"))
    assert len(staging_leaks) == 0, f"Leaked staging directories found: {staging_leaks}"

    # ------------------------------------------------------------------
    # 11 & 12. QualityThresholds Parameter Coverage & Fast Valid Movement Not Rejected
    # ------------------------------------------------------------------
    # (11) Tightening max_mean_jerk_accept_rad_s3 or min_mean_confidence_accept must trigger review_required
    strict_th = QualityThresholds(min_mean_confidence_accept=0.99)
    q_strict = DemonstrationQualityAssessor(thresholds=strict_th).assess(clean_npz)
    assert q_strict.classification == "review_required"
    assert any("perception confidence" in r.lower() for r in q_strict.review_reasons)

    # (12) Fast valid movement (2.2 Hz smooth wave, ~4.8 rad/s speed, raw jerk ~700 rad/s^3 > static 650 threshold)
    # Because velocity-normalized jerk scales by (1 + 0.55 * mean_speed), legitimate fast motion is ACCEPTED!
    d_fast = {k: v.copy() for k, v in base_dict.items()}
    d_fast["episode_id"] = np.array("ep_fast_agile")
    ts_fast = d_fast["timestamps"]
    fast_wave = 0.48 * np.sin(2.0 * np.pi * 2.2 * ts_fast)[:, None]
    d_fast["q_target"] = (neutral_q[None, :] + fast_wave).astype(np.float32)
    d_fast["q_ref"] = d_fast["q_target"].copy()
    d_fast["q_filtered"] = d_fast["q_target"].copy()
    d_fast["q_actual"] = d_fast["q_target"].copy()
    fast_p = tmp_path / "ep_fast_agile.npz"
    np.savez_compressed(fast_p, **d_fast)

    val_fast = validator.validate(fast_p, check_sidecar_agreement=False)
    assert val_fast.is_valid is True
    q_fast = assessor.assess(fast_p, validation_report=val_fast)
    assert q_fast.metrics_summary["mean_joint_jerk_rad_s3"] > 650.0
    assert q_fast.metrics_summary["velocity_normalized_jerk_rad_s3"] < 650.0
    assert q_fast.classification == "accepted"


def test_dataset_readiness_audit_inventory_diversity_duplicates_splits_and_cli(tmp_path: Path) -> None:
    """Comprehensive Phase-11 test covering all 17 Dataset Readiness Audit & Demonstration Analytics verification areas:
    1. Dataset inventory (raw vs curated, unique vs duplicated episode counting, durations, schema versions).
    2. Signal statistics (mean, std, min, max, median, P05..P95).
    3. Validity masks (legitimate missing hands/occluded frames separated from corrupted control signals).
    4. Signal completeness calculation.
    5. Joint coverage & motion diversity (per-joint ROM, limit utilization %, velocity/acceleration, stationary ratio, reversals, low-variation flags).
    6. Temporal & state-action alignment analysis (presentation vs control timestamps, FPS, lags, anomaly detection).
    7. Exact duplicate detection (cryptographic SHA-256 & trajectory-content SHA-256).
    8. Near-duplicate detection (64-step resampled trajectory RMSE + Pearson correlation).
    9. Episode cluster grouping (connected components of exact and near-duplicates).
    10. Split reproducibility (deterministic seed produces identical train/val/test assignments).
    11. Split leakage prevention (exact and near-duplicate episodes are always placed in the same partition, 0 cross-partition overlap).
    12. Small-dataset warnings (< 3 clusters or < 10 clusters).
    13. Readiness classification (`insufficient_data`, `ready_with_significant_limitations`, `ready_for_baseline_experiment`).
    14. Empty dataset handling (explicit empty report & dashboard without fabricated numbers).
    15. Invalid/corrupted dataset blocking (critical alignment/numerical issue forces `insufficient_data` even with many episodes).
    16. CLI integration (`--analyze-dataset`, `--readiness-json`, `--readiness-report`, `--split-manifest`, `--readiness-plot`).
    17. JSON, Markdown, Split Manifest, and 6-Panel Visual PNG Dashboard generation.
    """
    sim = UnitreeG1Simulator(DEFAULT_SCENE_XML, render_width=160, render_height=120)
    retargeter = UnitreeG1Retargeter(sim.model)
    joint_names = retargeter.joint_names
    lower_limits = retargeter.lower_limits
    upper_limits = retargeter.upper_limits
    neutral_q = retargeter.neutral_controlled_q()
    n_j = len(joint_names)
    sim.close()

    # ------------------------------------------------------------------
    # (14) Empty dataset handling: must produce explicit empty report without fabricating metrics
    # ------------------------------------------------------------------
    empty_dir = tmp_path / "empty_ds"
    empty_dir.mkdir()
    empty_plot = tmp_path / "empty_plot.png"
    rep_empty = analyze_dataset_readiness(
        empty_dir,
        joint_names=joint_names,
        lower_limits=lower_limits,
        upper_limits=upper_limits,
        output_plot_png=empty_plot,
    )
    assert rep_empty.inventory.dataset_type == "empty"
    assert rep_empty.inventory.total_episode_files_found == 0
    assert rep_empty.inventory.unique_episodes_count == 0
    assert rep_empty.readiness.overall_classification == "insufficient_data"
    assert empty_plot.exists() and empty_plot.stat().st_size > 2000

    # Helper to synthesize a Schema v2.0 episode with configurable trajectory pattern
    def make_episode(
        ep_id: str,
        out_file: Path,
        *,
        freq_hz: float,
        amp_scale: float,
        phase_shift: float = 0.0,
        n_frames: int = 36,
        active_joint_count: int = 20,
        include_hands: bool = True,
        occlude_frame_idx: int | None = None,
        corrupt_sync: bool = False,
    ) -> Path:
        rec = TrajectoryRecorder(joint_names=joint_names, task_label="analytic_test")
        rec.start(task_label="analytic_test")
        rec.episode_id = ep_id
        pose_base = np.zeros((33, 3), dtype=np.float32)
        pose_base[:, 2] = -0.55
        hand_base = np.zeros((21, 3), dtype=np.float32) if include_hands else None

        safe_low = lower_limits + 0.03
        safe_high = upper_limits - 0.03
        mid_q = np.clip(neutral_q, safe_low + 0.05, safe_high - 0.05)

        for i in range(n_frames):
            t = i / 30.0
            ctrl_t = (t - 0.5) if (corrupt_sync and i == 10) else (t + 0.002)
            q_val = mid_q.copy()
            for j_idx in range(min(active_joint_count, n_j)):
                span = min(safe_high[j_idx] - mid_q[j_idx], mid_q[j_idx] - safe_low[j_idx])
                if span > 0.04:
                    q_val[j_idx] = mid_q[j_idx] + amp_scale * span * math.sin(2.0 * math.pi * freq_hz * t + phase_shift + j_idx * 0.2)
                else:
                    # One-sided finger joint
                    q_val[j_idx] = safe_low[j_idx] + 0.5 * (safe_high[j_idx] - safe_low[j_idx]) * (
                        1.0 + amp_scale * math.sin(2.0 * math.pi * freq_hz * t + phase_shift)
                    )
            q_val = np.clip(q_val, safe_low, safe_high)

            is_occ = occlude_frame_idx is not None and i == occlude_frame_idx
            rec.append(
                timestamp=t,
                frame_index=i,
                control_timestamp=ctrl_t,
                pose_3d=None if is_occ else (pose_base + 0.01 * math.sin(t)),
                pose_2d=None if is_occ else np.full((33, 3), 0.5, dtype=np.float32),
                pose_conf=np.full(33, 0.15 if is_occ else 0.93, dtype=np.float32),
                pose_vis=np.full(33, 0.15 if is_occ else 0.93, dtype=np.float32),
                left_hand_pts=hand_base,
                right_hand_pts=hand_base,
                left_hand_score=0.95 if include_hands else 0.0,
                right_hand_score=0.95 if include_hands else 0.0,
                q_target=q_val,
                q_filtered=q_val,
                v_ref=np.zeros(n_j),
                a_ref=np.zeros(n_j),
                j_ref=np.zeros(n_j),
                q_ctrl_cmd=q_val,
                applied_torques_nm=np.zeros(n_j),
                q_actual=q_val,
                q_dot_actual=np.zeros(n_j),
                ik_error_m=0.004,
                ik_orientation_error_rad=0.01,
                occlusion_flag=is_occ,
                tracking_valid=not is_occ,
            )
        rec.stop()
        return rec.save(out_file)

    # ------------------------------------------------------------------
    # (12) Small dataset (< 3 clusters) -> insufficient_data & explicit split warning
    # ------------------------------------------------------------------
    small_dir = tmp_path / "small_ds"
    small_dir.mkdir()
    ep1_p = make_episode("ep_distinct_01", small_dir / "ep_distinct_01.npz", freq_hz=0.8, amp_scale=0.6, phase_shift=0.0, include_hands=False, occlude_frame_idx=5)
    # Create an exact trajectory duplicate (different filename/episode_id, identical trajectory content)
    d_ep1 = dict(np.load(ep1_p, allow_pickle=False))
    d_ep1["episode_id"] = np.array("ep_exact_dup_of_01")
    ep1_dup_p = small_dir / "ep_exact_dup_of_01.npz"
    np.savez_compressed(ep1_dup_p, **d_ep1)

    # Create a near-duplicate of ep_distinct_01 (tiny 0.004 rad perturbation)
    d_near = dict(np.load(ep1_p, allow_pickle=False))
    d_near["episode_id"] = np.array("ep_near_dup_of_01")
    d_near["q_actual"] = d_near["q_actual"] + 0.003
    d_near["q_target"] = d_near["q_target"] + 0.003
    d_near["q_ref"] = d_near["q_ref"] + 0.003
    d_near["q_filtered"] = d_near["q_filtered"] + 0.003
    ep1_near_p = small_dir / "ep_near_dup_of_01.npz"
    np.savez_compressed(ep1_near_p, **d_near)

    rep_small = analyze_dataset_readiness(
        small_dir,
        joint_names=joint_names,
        lower_limits=lower_limits,
        upper_limits=upper_limits,
    )
    # 3 files total, 1 exact content duplicate -> 2 unique records, and near-duplicate clusters all 3 into 1 cluster!
    assert rep_small.inventory.total_episode_files_found == 3
    assert rep_small.inventory.unique_episodes_count == 2
    assert rep_small.inventory.exact_duplicate_files_count == 1
    assert len(rep_small.duplicate_analysis.exact_trajectory_duplicate_groups) == 1
    assert any(p.duplicate_type == "near_duplicate_trajectory" for p in rep_small.duplicate_analysis.duplicate_pairs)
    assert rep_small.duplicate_analysis.unique_cluster_count == 1
    assert rep_small.split_manifest.split_feasible is False
    assert rep_small.split_manifest.leakage_free_verified is True
    assert len(rep_small.split_manifest.warnings) >= 1
    # Verify all 3 episodes are preserved in the split manifest (never silently dropped!)
    all_split_eps = (
        rep_small.split_manifest.train_episode_ids
        + rep_small.split_manifest.val_episode_ids
        + rep_small.split_manifest.test_episode_ids
    )
    assert sorted(all_split_eps) == ["ep_distinct_01", "ep_exact_dup_of_01", "ep_near_dup_of_01"]
    assert rep_small.readiness.overall_classification == "insufficient_data"

    # Verify validity masks on signal quality: missing hands (hand_scores=0) and occluded frame 5 are counted
    # as expected_missing_observation_count, with 0 corrupted_non_finite_count!
    lh_stat = next(s for s in rep_small.signal_quality if s.signal_name == "left_hand_3d")
    p3d_stat = next(s for s in rep_small.signal_quality if s.signal_name == "human_pose_3d")
    qact_stat = next(s for s in rep_small.signal_quality if s.signal_name == "q_actual")
    assert lh_stat.expected_missing_observation_count > 0
    assert lh_stat.corrupted_non_finite_count == 0
    assert p3d_stat.expected_missing_observation_count == 2 * 33 * 3  # 1 occluded frame across 2 unique episodes
    assert p3d_stat.corrupted_non_finite_count == 0
    assert qact_stat.missing_data_pct == 0.0
    assert qact_stat.corrupted_non_finite_count == 0

    # ------------------------------------------------------------------
    # (10, 11, 13) Medium dataset (4 distinct clusters + 1 near-duplicate) -> ready_with_significant_limitations
    #              and deterministic leakage-free train/val/test split
    # ------------------------------------------------------------------
    med_dir = tmp_path / "medium_ds"
    med_dir.mkdir()
    for k_idx in range(4):
        make_episode(
            f"ep_med_{k_idx:02d}",
            med_dir / f"ep_med_{k_idx:02d}.npz",
            freq_hz=0.5 + 0.15 * k_idx,
            amp_scale=0.32 + 0.05 * k_idx,
            phase_shift=k_idx * 1.4,
            n_frames=40,
            active_joint_count=22,
        )
    # Add a near-duplicate of ep_med_00
    d_m0 = dict(np.load(med_dir / "ep_med_00.npz", allow_pickle=False))
    d_m0["episode_id"] = np.array("ep_med_00_neardup")
    d_m0["q_actual"] = d_m0["q_actual"] + 0.002
    np.savez_compressed(med_dir / "ep_med_00_neardup.npz", **d_m0)

    th_med = ReadinessThresholds(
        min_accepted_duration_s_limited=4.0,
        min_valid_frames_limited=120,
    )
    rep_med_a = analyze_dataset_readiness(
        med_dir,
        joint_names=joint_names,
        lower_limits=lower_limits,
        upper_limits=upper_limits,
        thresholds=th_med,
        seed=99,
    )
    rep_med_b = analyze_dataset_readiness(
        med_dir,
        joint_names=joint_names,
        lower_limits=lower_limits,
        upper_limits=upper_limits,
        thresholds=th_med,
        seed=99,
    )
    assert rep_med_a.split_manifest.split_feasible is True
    assert rep_med_a.split_manifest.leakage_free_verified is True
    # Exact reproducibility across runs with same seed
    assert rep_med_a.split_manifest.train_episode_ids == rep_med_b.split_manifest.train_episode_ids
    assert rep_med_a.split_manifest.val_episode_ids == rep_med_b.split_manifest.val_episode_ids
    assert rep_med_a.split_manifest.test_episode_ids == rep_med_b.split_manifest.test_episode_ids
    # Near-duplicate pair (ep_med_00 and ep_med_00_neardup) MUST be in the same partition
    for part_list in (
        rep_med_a.split_manifest.train_episode_ids,
        rep_med_a.split_manifest.val_episode_ids,
        rep_med_a.split_manifest.test_episode_ids,
    ):
        if "ep_med_00" in part_list:
            assert "ep_med_00_neardup" in part_list
    assert rep_med_a.readiness.overall_classification == "ready_with_significant_limitations"

    # ------------------------------------------------------------------
    # (15) Dataset with critical temporal/sync corruption must be classified as `insufficient_data`
    #      even if thresholds are otherwise met
    # ------------------------------------------------------------------
    make_episode(
        "ep_corrupt_sync",
        med_dir / "ep_corrupt_sync.npz",
        freq_hz=1.0,
        amp_scale=0.5,
        corrupt_sync=True,
    )
    rep_corrupt = analyze_dataset_readiness(
        med_dir,
        joint_names=joint_names,
        lower_limits=lower_limits,
        upper_limits=upper_limits,
        thresholds=th_med,
    )
    assert rep_corrupt.temporal_alignment.sync_drift_anomaly_count >= 1
    assert rep_corrupt.readiness.overall_classification == "insufficient_data"

    # ------------------------------------------------------------------
    # (16 & 17) CLI Integration & Report/Plot Artifact Generation
    # ------------------------------------------------------------------
    out_json = tmp_path / "cli_readiness.json"
    out_md = tmp_path / "cli_readiness.md"
    out_split = tmp_path / "cli_split.json"
    out_plot = tmp_path / "cli_dashboard.png"
    rc = app_main([
        "--analyze-dataset", str(small_dir),
        "--readiness-json", str(out_json),
        "--readiness-report", str(out_md),
        "--split-manifest", str(out_split),
        "--readiness-plot", str(out_plot),
    ])
    assert rc == 0
    assert out_json.exists() and out_md.exists() and out_split.exists() and out_plot.exists()
    assert out_plot.stat().st_size > 5000
    md_text = out_md.read_text(encoding="utf-8")
    assert "Multi-Dimensional Readiness Scorecard" in md_text
    assert "Motion Diversity & Per-Joint Kinematic Coverage" in md_text


def test_behavior_cloning_v1_pipeline_splits_norm_reproducibility_and_mujoco_rollout(tmp_path: Path) -> None:
    """Comprehensive Phase-7 test covering all 10 Behavior Cloning v1 verification areas:
    1. Dataset loading & `extract_episode_xy` (respecting `sample_valid == True`).
    2. Episode-level split integrity (disjoint train/val/test partitions, near-duplicate grouping, zero frame-level leakage).
    3. Input & output normalization (`normalize_x`, `normalize_y`).
    4. Exact output denormalization invertibility (`denormalize_y(normalize_y(Y)) == Y`).
    5. Model output shape (`(39,)` single sample and `(N, 39)` batch) and joint-limit clipping.
    6. Training reproducibility (identical seeds yield bit-identical weights and loss curves).
    7. Checkpoint saving & loading (`.npz` + `.config.json` + `.history.json` round-trip equivalence).
    8. Offline evaluation metrics (MAE, RMSE, median, P50/P90/P95/P99, per-joint, per-episode, stationary vs active segments).
    9. Mask-aware missing-data handling (absent hands, NaN landmarks, low confidence < 0.05 masked to 0.0 without NaN propagation).
    10. Closed-loop MuJoCo simulation & safety controller integration (`Policy -> AdaptiveTraj -> SafetySupervisor -> PD -> MuJoCo`,
        0 position/velocity/acceleration violations, NaN output fallback handling).
    """
    sim = UnitreeG1Simulator(DEFAULT_SCENE_XML, render_width=160, render_height=120)
    retargeter = UnitreeG1Retargeter(sim.model)
    joint_names = retargeter.joint_names
    lower_limits = retargeter.lower_limits
    upper_limits = retargeter.upper_limits
    neutral_q = retargeter.neutral_controlled_q()
    n_j = len(joint_names)
    sim.close()

    # ------------------------------------------------------------------
    # (9) Mask-aware missing-data handling in 84-D observation vector
    # ------------------------------------------------------------------
    pose_with_nans = np.full((33, 3), np.nan, dtype=np.float64)
    pose_with_nans[11] = [0.15, -0.45, -0.5]
    pose_with_nans[12] = [-0.15, -0.45, -0.5]
    pose_with_nans[23] = [0.10, 0.0, -0.5]
    pose_with_nans[24] = [-0.10, 0.0, -0.5]
    conf_partial = np.zeros(33, dtype=np.float64)
    conf_partial[[11, 12, 23, 24]] = 0.95

    obs_vec = build_bc_observation_vector(
        pose_with_nans,
        conf_partial,
        left_hand_3d=None,
        right_hand_3d=np.full((21, 3), np.nan),
        hand_scores=np.array([0.0, 0.0]),
    )
    assert obs_vec.shape == (BC_OBSERVATION_DIM,)
    assert np.all(np.isfinite(obs_vec))
    # Absent hands -> hand tip features [52:82] and hand validity flags [82:84] are all 0.0
    assert np.all(obs_vec[52:84] == 0.0)

    # ------------------------------------------------------------------
    # (1 & 2) Synthesize 5 distinct episodes with a learnable pose->joint mapping
    # ------------------------------------------------------------------
    ds_dir = tmp_path / "bc_v1_dataset"
    ds_dir.mkdir()
    safe_low = lower_limits + 0.04
    safe_high = upper_limits - 0.04
    mid_q = np.clip(neutral_q, safe_low + 0.05, safe_high - 0.05)

    for ep_idx in range(5):
        rec = TrajectoryRecorder(joint_names=joint_names, task_label="bc_v1_synthetic")
        rec.start(task_label="bc_v1_synthetic")
        rec.episode_id = f"ep_synth_{ep_idx:02d}"
        freq = 0.6 + 0.12 * ep_idx
        phase0 = ep_idx * 0.9

        for f_idx in range(36):
            t = f_idx / 30.0
            # First 6 frames stationary, remaining 30 frames smooth wave
            s = 0.0 if f_idx < 6 else math.sin(2.0 * math.pi * freq * (t - 0.2) + phase0)
            c = 0.0 if f_idx < 6 else math.cos(2.0 * math.pi * freq * (t - 0.2) + phase0)

            pose = np.zeros((33, 3), dtype=np.float32)
            pose[11] = [0.17, -0.48, 0.0]
            pose[12] = [-0.17, -0.48, 0.0]
            pose[23] = [0.11, 0.0, 0.0]
            pose[24] = [-0.11, 0.0, 0.0]
            # Elbows and wrists encode s and c directly
            pose[13] = [0.22 + 0.12 * s, -0.25 + 0.10 * c, -0.15 * s]
            pose[14] = [-0.22 - 0.12 * s, -0.25 - 0.10 * c, 0.15 * s]
            pose[15] = [0.25 + 0.18 * s, -0.10 + 0.14 * c, -0.25 * s]
            pose[16] = [-0.25 - 0.18 * s, -0.10 - 0.14 * c, 0.25 * s]

            q_ref = mid_q.copy()
            q_ref[3] = np.clip(mid_q[3] + 0.35 * s, safe_low[3], safe_high[3])  # left_shoulder_pitch
            q_ref[6] = np.clip(mid_q[6] + 0.30 * c, safe_low[6], safe_high[6])  # left_elbow
            q_ref[21] = np.clip(mid_q[21] - 0.35 * s, safe_low[21], safe_high[21])  # right_shoulder_pitch
            q_ref[24] = np.clip(mid_q[24] - 0.30 * c, safe_low[24], safe_high[24])  # right_elbow

            rec.append(
                timestamp=t,
                frame_index=f_idx,
                control_timestamp=t + 0.002,
                pose_3d=pose,
                pose_2d=np.full((33, 3), 0.5, dtype=np.float32),
                pose_conf=np.full(33, 0.95, dtype=np.float32),
                pose_vis=np.full(33, 0.95, dtype=np.float32),
                q_target=q_ref,
                q_filtered=q_ref,
                v_ref=np.zeros(n_j),
                a_ref=np.zeros(n_j),
                j_ref=np.zeros(n_j),
                q_ctrl_cmd=q_ref,
                applied_torques_nm=np.zeros(n_j),
                q_actual=q_ref,
                q_dot_actual=np.zeros(n_j),
                ik_error_m=0.004,
                occlusion_flag=False,
            )
        rec.stop()
        rec.save(ds_dir / f"ep_synth_{ep_idx:02d}.npz")

    # (1) Test extract_episode_xy
    x0, y0, ts0 = extract_episode_xy(ds_dir / "ep_synth_00.npz")
    assert x0.shape == (36, BC_OBSERVATION_DIM)
    assert y0.shape == (36, n_j)
    assert len(ts0) == 36

    # ------------------------------------------------------------------
    # (3, 4, 5, 6, 7) Normalization, Denormalization, Output Shape, Reproducibility, Save/Load
    # ------------------------------------------------------------------
    cfg = BCTrainingConfig(hidden_dims=(64, 32), max_epochs=60, patience=20, seed=123)
    pol_a, hist_a = train_bc_v1_model(
        x0,
        y0,
        lower_limits=lower_limits,
        upper_limits=upper_limits,
        joint_names=joint_names,
        config=cfg,
    )
    pol_b, hist_b = train_bc_v1_model(
        x0,
        y0,
        lower_limits=lower_limits,
        upper_limits=upper_limits,
        joint_names=joint_names,
        config=cfg,
    )
    # (6) Bit-identical training reproducibility
    assert hist_a.train_losses_norm_mse == hist_b.train_losses_norm_mse
    assert np.allclose(pol_a.W_lin, pol_b.W_lin, atol=1e-12)
    for wa, wb in zip(pol_a.weights, pol_b.weights):
        assert np.allclose(wa, wb, atol=1e-12)

    # (3 & 4) Normalization and exact denormalization invertibility
    y_norm = pol_a.normalize_y(y0)
    y_roundtrip = pol_a.denormalize_y(y_norm)
    assert np.allclose(y_roundtrip, y0, atol=1e-10)

    # (5) Output shape and physical joint limit clipping
    q_single, fb_single = pol_a.predict_from_vector(x0[0])
    q_batch, fb_batch = pol_a.predict_from_vector(x0)
    assert q_single.shape == (n_j,)
    assert q_batch.shape == (36, n_j)
    assert fb_single is False and fb_batch is False
    assert np.all(q_batch >= lower_limits - 1e-7)
    assert np.all(q_batch <= upper_limits + 1e-7)

    # (7) Checkpoint save/load round-trip equivalence
    ckpt_p = tmp_path / "ckpt_v1.npz"
    pol_a.save(ckpt_p)
    pol_loaded = BehavioralCloningPolicy.load(ckpt_p)
    q_loaded, _ = pol_loaded.predict_from_vector(x0)
    assert np.allclose(q_batch, q_loaded, atol=1e-5)

    # ------------------------------------------------------------------
    # (2, 8, 10) Full End-to-End BC v1 Experiment with 3-Way Split, Held-Out Test & Closed-Loop MuJoCo Rollout
    # ------------------------------------------------------------------
    out_pol = tmp_path / "exp_policy.npz"
    out_json = tmp_path / "exp_report.json"
    out_md = tmp_path / "exp_report.md"
    out_plot = tmp_path / "exp_plot.png"

    _, exp_rep = run_bc_v1_experiment(
        ds_dir,
        scene_xml_path=DEFAULT_SCENE_XML,
        config=cfg,
        policy_out_path=out_pol,
        report_json_path=out_json,
        report_md_path=out_md,
        plot_png_path=out_plot,
    )

    assert exp_rep.split_mode == "episode_level_3way"
    assert len(exp_rep.train_episode_ids) == 3
    assert len(exp_rep.val_episode_ids) == 1
    assert len(exp_rep.test_episode_ids) == 1
    # Disjoint episode partitions
    assert len(set(exp_rep.train_episode_ids) & set(exp_rep.test_episode_ids)) == 0
    assert len(set(exp_rep.train_episode_ids) & set(exp_rep.val_episode_ids)) == 0
    assert exp_rep.test_metrics is not None
    assert exp_rep.test_metrics.is_held_out is True
    assert exp_rep.test_metrics.rmse_rad < 0.08
    assert len(exp_rep.test_metrics.per_joint_rmse_rad) == n_j

    # Verify MuJoCo simulation rollout succeeded with 0 safety violations
    assert len(exp_rep.simulation_rollouts) >= 2
    for ro in exp_rep.simulation_rollouts:
        assert ro.rollout_succeeded is True
        assert ro.position_limit_violations == 0
        assert ro.velocity_limit_violations == 0
        assert ro.acceleration_limit_violations == 0
        assert ro.policy_nan_fallback_count == 0
        assert ro.sim_actual_vs_demo_ref_rmse_rad < 0.09

    assert out_pol.exists() and out_json.exists() and out_md.exists() and out_plot.exists()
    assert out_pol.with_suffix(".config.json").exists()
    assert out_pol.with_suffix(".history.json").exists()


def test_policy_evaluation_robustness_and_comparative_benchmark(tmp_path: Path) -> None:
    """Phase 11 verification for Policy Evaluation, Robustness Testing & Comparative Benchmark:
    1. Metric calculations (Upstream vs. Ref, Sim vs. Ref, group-wise fidelity, motion quality, active tracking gain, runtime latency)
    2. Evaluation reproducibility (two runs with identical seed produce bit-identical fidelity, quality, and safety metrics)
    3. Scenario & benchmark configuration (PolicyEvalBenchmarkConfig, custom PerturbationSpec suite)
    4. Perturbation generation (noise, missing hands, partial occlusion, blackout, delayed obs, dt jitter, sudden jump, speed/amplitude scaling, NaN/Inf fault without mutating input arrays)
    5. Safety-event recording & recovery classification (recovered, protective_hold_or_relax, NaN fault interception with 0 unhandled failures and 0 physical limit violations)
    6. Result serialization, 3-system comparison logic, failure mode identification, and report/dashboard generation
    """
    import json
    from imitation.imitation_learning import BCTrainingConfig, run_bc_v1_experiment
    from imitation.metrics import TrajectoryRecorder
    from imitation.perception import HandObservation, PerceptionResult
    from imitation.policy_benchmark import (
        PerturbationSpec,
        PolicyEvalBenchmarkConfig,
        apply_controlled_perturbation,
        build_default_perturbation_suite,
        format_policy_benchmark_report_markdown,
        run_policy_comparative_benchmark,
    )
    from imitation.retargeting import UnitreeG1Retargeter
    from imitation.sim import UnitreeG1Simulator

    sim = UnitreeG1Simulator(DEFAULT_SCENE_XML, render_width=64, render_height=64)
    ret = UnitreeG1Retargeter(sim.model)
    joint_names = ret.joint_names
    n_j = len(joint_names)
    neutral_q = ret.neutral_controlled_q().copy()
    sim.close()

    # ------------------------------------------------------------------
    # Build 3 synthetic Schema v2.0 episodes and pre-train a checkpoint
    # ------------------------------------------------------------------
    ds_dir = tmp_path / "bench_ds"
    ds_dir.mkdir(parents=True, exist_ok=True)
    n_frames = 40

    base_pose = np.zeros((33, 3), dtype=np.float32)
    base_pose[11] = [-0.18, 0.0, 0.0]
    base_pose[12] = [0.18, 0.0, 0.0]
    base_pose[23] = [-0.12, 0.45, 0.0]
    base_pose[24] = [0.12, 0.45, 0.0]

    for ep_idx in range(3):
        ret_ep = UnitreeG1Retargeter(sim.model)
        rec = TrajectoryRecorder(joint_names=joint_names, task_label=f"bench_wave_{ep_idx}")
        rec.episode_id = f"ep_bench_{ep_idx:02d}"
        for i in range(n_frames):
            t = i / 30.0
            phase = 2.0 * np.pi * (0.55 * t) + 0.25 * ep_idx
            s1 = float(np.sin(phase))
            c1 = float(np.cos(phase))

            p3d = base_pose.copy()
            p3d[13] = [-0.22 + 0.08 * s1, 0.22 - 0.06 * c1, -0.14 + 0.05 * s1]
            p3d[15] = [-0.25 + 0.14 * s1, 0.15 - 0.12 * c1, -0.28 + 0.09 * s1]
            p3d[14] = [0.22 - 0.08 * c1, 0.22 - 0.06 * s1, -0.14 - 0.05 * c1]
            p3d[16] = [0.25 - 0.14 * c1, 0.15 - 0.12 * s1, -0.28 - 0.09 * c1]

            lh = np.zeros((21, 3), dtype=np.float32)
            rh = np.zeros((21, 3), dtype=np.float32)
            curl = 0.5 * (1.0 + s1)
            for tip_idx in (4, 8, 12, 16, 20):
                lh[tip_idx] = [0.02, 0.05 + 0.08 * (1.0 - curl), -0.02]
                rh[tip_idx] = [0.02, 0.05 + 0.08 * curl, -0.02]

            obs_synth = PerceptionResult(
                pose_detected=True,
                pose_2d=None,
                pose_3d=p3d,
                pose_visibility=np.full(33, 0.95, dtype=np.float32),
                pose_confidence=np.full(33, 0.95, dtype=np.float32),
                left_hand=HandObservation("left", np.zeros((21, 3)), lh, 0.92, timestamp=t),
                right_hand=HandObservation("right", np.zeros((21, 3)), rh, 0.92, timestamp=t),
                occlusion_warning=False,
                timestamp=t,
                tracking_valid=True,
            )
            q_ref = ret_ep.retarget(obs_synth).q_controlled.copy()

            rec.append(
                timestamp=t,
                control_timestamp=t,
                frame_index=i,
                pose_3d=p3d,
                pose_2d=np.full((33, 3), 0.5, dtype=np.float32),
                left_hand_pts=lh,
                right_hand_pts=rh,
                pose_conf=np.full(33, 0.95, dtype=np.float32),
                pose_vis=np.full(33, 0.95, dtype=np.float32),
                left_hand_score=0.92,
                right_hand_score=0.92,
                q_target=q_ref,
                q_filtered=q_ref,
                v_ref=np.zeros(n_j),
                a_ref=np.zeros(n_j),
                j_ref=np.zeros(n_j),
                q_ctrl_cmd=q_ref,
                applied_torques_nm=np.zeros(n_j),
                q_actual=q_ref,
                q_dot_actual=np.zeros(n_j),
                ik_error_m=0.004,
                occlusion_flag=False,
            )
        rec.stop()
        rec.save(ds_dir / f"ep_bench_{ep_idx:02d}.npz")

    ckpt_path = tmp_path / "pretrained_bc.npz"
    run_bc_v1_experiment(
        ds_dir,
        scene_xml_path=DEFAULT_SCENE_XML,
        config=BCTrainingConfig(hidden_dims=(64, 32), max_epochs=50, seed=77),
        policy_out_path=ckpt_path,
    )
    assert ckpt_path.exists()

    # ------------------------------------------------------------------
    # (4) Perturbation generation verification & immutability check
    # ------------------------------------------------------------------
    raw_ep = dict(np.load(ds_dir / "ep_bench_00.npz", allow_pickle=False))
    orig_p3d = raw_ep["human_pose_3d"].copy()
    orig_pconf = raw_ep["pose_confidence"].copy()
    orig_lh = raw_ep["left_hand_3d"].copy()
    orig_rh = raw_ep["right_hand_3d"].copy()
    orig_hsc = raw_ep["hand_scores"].copy()
    orig_ts = raw_ep["timestamps"].copy()

    default_suite = build_default_perturbation_suite()
    assert len(default_suite) == 12
    assert default_suite[0].name == "00_nominal_baseline"
    assert default_suite[0].is_nominal is True

    for spec in default_suite:
        p3d_p, pconf_p, lh_p, rh_p, hsc_p, occ_p, ts_p, f_start, f_end = apply_controlled_perturbation(
            raw_ep["human_pose_3d"],
            raw_ep["pose_confidence"],
            raw_ep["left_hand_3d"],
            raw_ep["right_hand_3d"],
            raw_ep["hand_scores"],
            raw_ep["timestamps"],
            spec,
            seed=42,
        )
        # Ensure original arrays were never mutated
        assert np.array_equal(raw_ep["human_pose_3d"], orig_p3d)
        assert np.array_equal(raw_ep["pose_confidence"], orig_pconf)
        assert np.array_equal(raw_ep["left_hand_3d"], orig_lh)
        assert np.array_equal(raw_ep["right_hand_3d"], orig_rh)
        assert np.array_equal(raw_ep["hand_scores"], orig_hsc)
        assert np.array_equal(raw_ep["timestamps"], orig_ts)
        assert occ_p.shape == (n_frames,)
        if spec.is_nominal:
            assert f_end == 0
            assert not np.any(occ_p)
        else:
            assert f_end > f_start
        if spec.category == "numerical_fault":
            assert not np.all(np.isfinite(p3d_p))
        if spec.category == "missing_hands":
            assert np.all(hsc_p[f_start:f_end] == 0.0)

    # ------------------------------------------------------------------
    # (1, 2, 3, 5, 6) Comparative Benchmark Execution, Reproducibility & Serialization
    # ------------------------------------------------------------------
    test_scenarios = [
        default_suite[0],   # 00_nominal_baseline
        default_suite[1],   # 01_obs_noise_mild_1cm
        default_suite[5],   # 05_full_perception_blackout
        default_suite[8],   # 08_sudden_target_jump_glitch
        default_suite[11],  # 11_numerical_nan_inf_fault
    ]
    bench_cfg = PolicyEvalBenchmarkConfig(seed=42)

    out_json = tmp_path / "comp_bench.json"
    out_md = tmp_path / "comp_bench.md"
    out_plot = tmp_path / "comp_bench.png"

    rep_1 = run_policy_comparative_benchmark(
        ds_dir / "ep_bench_00.npz",
        bc_checkpoint_path=ckpt_path,
        scene_xml_path=DEFAULT_SCENE_XML,
        config=bench_cfg,
        perturbation_suite=test_scenarios,
        output_json=out_json,
        output_md=out_md,
        output_plot_png=out_plot,
    )
    rep_2 = run_policy_comparative_benchmark(
        ds_dir / "ep_bench_00.npz",
        bc_checkpoint_path=ckpt_path,
        scene_xml_path=DEFAULT_SCENE_XML,
        config=bench_cfg,
        perturbation_suite=test_scenarios,
    )

    # Verify all 3 systems evaluated
    expected_systems = ["demo_reference_baseline", "non_learning_ik_controller", "bc_v1_learned_policy"]
    assert list(rep_1.config.evaluate_systems) == expected_systems
    assert len(rep_1.nominal_results) == 3

    by_sys_scen = {(r.system_name, r.scenario_name): r for r in rep_1.perturbation_results}

    for sys_id in expected_systems:
        nom_1 = rep_1.nominal_results[sys_id]
        nom_2 = rep_2.nominal_results[sys_id]
        # (2) Exact evaluation reproducibility across runs
        assert abs(nom_1.fidelity.sim_vs_ref_rmse_rad - nom_2.fidelity.sim_vs_ref_rmse_rad) < 1e-12
        assert abs(nom_1.fidelity.upstream_vs_ref_rmse_rad - nom_2.fidelity.upstream_vs_ref_rmse_rad) < 1e-12
        assert abs(nom_1.quality.velocity_normalized_jerk_rad_s3 - nom_2.quality.velocity_normalized_jerk_rad_s3) < 1e-12
        assert (
            nom_1.safety_and_recovery.safety_supervisor_interventions
            == nom_2.safety_and_recovery.safety_supervisor_interventions
        )

        # (1) Fidelity & Quality metric sanity checks
        assert nom_1.total_frames == n_frames
        assert len(nom_1.fidelity.per_joint_sim_rmse_rad) == n_j
        assert nom_1.fidelity.arm_sim_rmse_rad >= 0.0
        assert nom_1.fidelity.hand_sim_rmse_rad >= 0.0
        assert nom_1.quality.active_motion_tracking_gain > 0.25
        assert nom_1.runtime.total_step_p95_ms > 0.0

        # (5) Safety verification across all scenarios: 0 limit violations, 0 unhandled failures
        for scen_spec in test_scenarios:
            res = by_sys_scen[(sys_id, scen_spec.name)]
            assert res.safety_and_recovery.position_limit_violations == 0
            assert res.safety_and_recovery.velocity_limit_violations == 0
            assert res.safety_and_recovery.acceleration_limit_violations == 0
            assert res.safety_and_recovery.unhandled_numerical_failures == 0
            assert res.safety_and_recovery.unsafe_state_transitions == 0

        # Verify blackout enters protective hold/relax or recovers cleanly
        blackout_res = by_sys_scen[(sys_id, "05_full_perception_blackout")]
        assert blackout_res.safety_and_recovery.recovery_outcome in ("recovered", "protective_hold_or_relax")

    # Verify NaN/Inf fault is intercepted without crashing on perception-driven systems
    for sys_id in ("non_learning_ik_controller", "bc_v1_learned_policy"):
        nan_res = by_sys_scen[(sys_id, "11_numerical_nan_inf_fault")]
        assert nan_res.safety_and_recovery.invalid_or_nan_upstream_outputs > 0
        assert nan_res.safety_and_recovery.unhandled_numerical_failures == 0

    # Demo reference baseline must have zero upstream error on nominal
    assert rep_1.nominal_results["demo_reference_baseline"].fidelity.upstream_vs_ref_rmse_rad == 0.0

    # (6) Verify top 3 failure modes, next milestone, JSON serialization, Markdown report & PNG plot
    assert len(rep_1.top_failure_modes) == 3
    assert [fm.rank for fm in rep_1.top_failure_modes] == [1, 2, 3]
    assert len(rep_1.next_engineering_milestone) > 20
    assert out_json.exists() and out_md.exists() and out_plot.exists()

    loaded_json = json.loads(out_json.read_text(encoding="utf-8"))
    assert list(loaded_json["config"]["evaluate_systems"]) == expected_systems
    assert len(loaded_json["top_failure_modes"]) == 3
    md_text = format_policy_benchmark_report_markdown(rep_1)
    assert "## 4. Top Three Failure Modes Identified" in md_text
    assert "## 5. Recommended Next Engineering Milestone" in md_text


def test_multi_episode_collection_protocol_curation_and_diversity_analytics(tmp_path: Path) -> None:
    """Phase 8 verification for Multi-Episode Demonstration Expansion & Dataset Diversity:
    1. Metadata integrity (EpisodeMotionCharacteristics, CollectionChecklistRecord, EpisodeMetadata sidecars)
    2. Collection workflow correctness (find_natural_pause_segment_boundaries, replay_and_curate_recorded_sessions_to_v2, reject/discard & HUD banner)
    3. Dataset analysis reproducibility (WorkspaceAndHandDiversitySummary, 3D workspace, arm config, hand articulation vs raw 3D hand visibility, speed tiers, protocol coverage)
    4. Split integrity & duplicate-group handling (deterministic 70/15/15 episode-level split, zero overlap, near-duplicate cluster grouping)
    5. Report generation (JSON, Markdown with Section 7 Extended Diversity & Temporal Imitation Readiness, Split Manifest JSON, 6-panel PNG)
    """
    import json
    from imitation.analytics import analyze_dataset_readiness, format_readiness_report_markdown
    from imitation.dataset import (
        COLLECTION_PROTOCOL_CATEGORIES,
        DemonstrationDatasetManager,
        DemonstrationQualityAssessor,
        EpisodeValidator,
        compute_episode_motion_characteristics,
        evaluate_collection_checklist,
        find_natural_pause_segment_boundaries,
        replay_and_curate_recorded_sessions_to_v2,
    )
    from imitation.metrics import TrajectoryRecorder
    from imitation.retargeting import UnitreeG1Retargeter
    from imitation.sim import UnitreeG1Simulator

    sim = UnitreeG1Simulator(DEFAULT_SCENE_XML, render_width=64, render_height=64)
    ret = UnitreeG1Retargeter(sim.model)
    joint_names = ret.joint_names
    n_j = len(joint_names)
    neutral_q = ret.neutral_controlled_q().copy()
    lower = ret.lower_limits.copy()
    upper = ret.upper_limits.copy()
    sim.close()

    # ------------------------------------------------------------------
    # (1 & 2) Build a synthetic continuous 300-frame multi-bout recording + 1 short v2 episode with raw 3D hands
    # ------------------------------------------------------------------
    raw_dir = tmp_path / "raw_sessions"
    raw_dir.mkdir(parents=True, exist_ok=True)

    # Session A: 300 frames (15.0s) continuous recording to test natural pause boundary segmentation into 3 bouts
    n_long = 300
    ts_long = np.arange(n_long, dtype=np.float64) / 20.0
    p3d_long = np.zeros((n_long, 33, 3), dtype=np.float32)
    p3d_long[:, 11] = [-0.18, 0.0, 0.0]
    p3d_long[:, 12] = [0.18, 0.0, 0.0]
    qt_long = np.tile(neutral_q[None, :], (n_long, 1)).astype(np.float32)
    occ_long = np.zeros(n_long, dtype=bool)
    occ_long[15:18] = True  # brief partial occlusion in bout 0

    for i, t in enumerate(ts_long):
        # Create 3 distinct bouts separated by pauses near frames 100 and 200
        env = float(np.sin(np.pi * (i % 100) / 100.0)) ** 2
        bout_id = i // 100
        freq = 0.45 + 0.35 * bout_id
        s = float(np.sin(2.0 * np.pi * freq * t + bout_id))
        c = float(np.cos(2.0 * np.pi * freq * t - 0.5 * bout_id))
        p3d_long[i, 15] = [-0.22 + 0.18 * env * s, 0.20 + 0.12 * env * c, -0.25 + 0.16 * env * s]
        p3d_long[i, 16] = [0.22 - 0.16 * env * c, 0.20 - 0.12 * env * s, -0.25 - 0.15 * env * c]
        qt_long[i, 3] = np.clip(neutral_q[3] + (0.45 + 0.15 * bout_id) * env * s, lower[3] + 0.02, upper[3] - 0.02)
        qt_long[i, 6] = np.clip(neutral_q[6] + 0.42 * env * c, lower[6] + 0.02, upper[6] - 0.02)
        qt_long[i, 21] = np.clip(
            neutral_q[21] - (0.45 if bout_id != 1 else 0.08) * env * s,
            lower[21] + 0.02,
            upper[21] - 0.02,
        )
        # Active 5-finger joints
        for hj in range(10, 21):
            qt_long[i, hj] = np.clip(lower[hj] + 0.55 * (upper[hj] - lower[hj]) * (0.5 + 0.45 * env * s), lower[hj], upper[hj])
        for hj in range(28, 39):
            qt_long[i, hj] = np.clip(lower[hj] + 0.55 * (upper[hj] - lower[hj]) * (0.5 + 0.45 * env * c), lower[hj], upper[hj])

    long_session_path = raw_dir / "long_session_v1.npz"
    np.savez_compressed(
        long_session_path,
        joint_names=np.array(joint_names),
        timestamps=ts_long,
        human_pose_3d=p3d_long,
        q_target=qt_long,
        q_actual=qt_long,
        ik_error_m=np.full(n_long, 0.012, dtype=np.float32),
        occlusion_flag=occ_long,
    )
    orig_long_sha = long_session_path.read_bytes()

    bounds = find_natural_pause_segment_boundaries(ts_long, qt_long, target_segments=3, min_frames_per_segment=80)
    assert len(bounds) == 3
    assert bounds[0][0] == 0 and bounds[-1][1] == n_long
    assert bounds[0][1] == bounds[1][0] and bounds[1][1] == bounds[2][0]

    # Session B: Short Schema v2.0 episode with raw 21-point 3D hand landmarks present
    rec_v2 = TrajectoryRecorder(joint_names=joint_names, task_label="hand_articulation_v2")
    rec_v2.episode_id = "ep_short_raw_hands"
    for i in range(45):
        t = i / 25.0
        s = float(np.sin(2.0 * np.pi * 0.8 * t))
        p3d = p3d_long[0].copy()
        p3d[15] = [-0.25 + 0.22 * s, 0.22, -0.25 + 0.18 * s]
        p3d[16] = [0.25 - 0.22 * s, 0.22, -0.25 - 0.18 * s]
        lh = np.full((21, 3), 0.04 * s, dtype=np.float32)
        rh = np.full((21, 3), -0.04 * s, dtype=np.float32)
        q_f = neutral_q.copy()
        q_f[3] = np.clip(neutral_q[3] + 0.50 * s, lower[3], upper[3])
        q_f[13] = np.clip(lower[13] + 0.7 * (upper[13] - lower[13]) * (0.5 + 0.5 * s), lower[13], upper[13])
        q_f[31] = np.clip(lower[31] + 0.7 * (upper[31] - lower[31]) * (0.5 - 0.5 * s), lower[31], upper[31])
        rec_v2.append(
            timestamp=t,
            control_timestamp=t + 0.001,
            frame_index=i,
            pose_3d=p3d,
            pose_2d=np.full((33, 3), 0.5, dtype=np.float32),
            left_hand_pts=lh,
            right_hand_pts=rh,
            pose_conf=np.full(33, 0.96, dtype=np.float32),
            pose_vis=np.full(33, 0.96, dtype=np.float32),
            left_hand_score=0.94,
            right_hand_score=0.94,
            q_target=q_f,
            q_filtered=q_f,
            v_ref=np.zeros(n_j),
            a_ref=np.zeros(n_j),
            j_ref=np.zeros(n_j),
            q_ctrl_cmd=q_f,
            applied_torques_nm=np.zeros(n_j),
            q_actual=q_f,
            q_dot_actual=np.zeros(n_j),
            ik_error_m=0.005,
            occlusion_flag=False,
        )
    rec_v2.stop()
    short_v2_path = raw_dir / "ep_short_raw_hands.npz"
    rec_v2.save(short_v2_path)

    # Curate both sessions into managed dataset + curated export
    ds_out = tmp_path / "managed_ds"
    exp_out = tmp_path / "curated_ds"
    cur_res = replay_and_curate_recorded_sessions_to_v2(
        [short_v2_path, long_session_path],
        dataset_dir=ds_out,
        export_dir=exp_out,
        scene_xml_path=DEFAULT_SCENE_XML,
        max_segment_duration_s=10.0,
        target_segments_for_long_session=3,
    )
    # Original long_session_v1.npz must be 100% untouched
    assert long_session_path.read_bytes() == orig_long_sha
    assert cur_res["registered_count"] == 4
    assert (ds_out / "manifest.json").exists()
    assert (exp_out / "export_manifest.json").exists()

    # Verify sidecar metadata contains motion_characteristics and collection_checklist
    manifest_data = json.loads((ds_out / "manifest.json").read_text(encoding="utf-8"))
    assert manifest_data["total_episodes"] == 4
    for ep_entry in manifest_data["episodes"]:
        assert "motion_characteristics" in ep_entry
        assert "collection_checklist" in ep_entry
        assert ep_entry["collection_checklist"]["schema_v2_compliant"] is True
        assert ep_entry["collection_checklist"]["validation_passed"] is True

    # ------------------------------------------------------------------
    # (3, 4, 5) Dataset diversity analysis, reproducibility, split integrity & report generation
    # ------------------------------------------------------------------
    r_json = tmp_path / "readiness.json"
    r_md = tmp_path / "readiness.md"
    r_split = tmp_path / "split.json"
    r_plot = tmp_path / "readiness.png"

    rep_a = analyze_dataset_readiness(
        exp_out,
        joint_names=joint_names,
        lower_limits=lower,
        upper_limits=upper,
        seed=42,
        output_json=r_json,
        output_md=r_md,
        output_split_json=r_split,
        output_plot_png=r_plot,
    )
    rep_b = analyze_dataset_readiness(
        exp_out,
        joint_names=joint_names,
        lower_limits=lower,
        upper_limits=upper,
        seed=42,
    )

    # Reproducibility check
    assert rep_a.split_manifest.train_episode_ids == rep_b.split_manifest.train_episode_ids
    assert rep_a.split_manifest.val_episode_ids == rep_b.split_manifest.val_episode_ids
    assert rep_a.split_manifest.test_episode_ids == rep_b.split_manifest.test_episode_ids
    assert rep_a.workspace_and_hand_diversity is not None
    wh = rep_a.workspace_and_hand_diversity
    assert wh.episodes_with_3d_pose_workspace == 4
    assert wh.episodes_with_active_retargeted_hand_joints >= 3
    # Distinguishes episodes with raw 21x3 3D hand landmarks (1) from legacy bouts without raw 3D hand tensors (3)
    assert wh.episodes_with_raw_3d_hand_landmarks == 1
    assert len(wh.protocol_category_episode_counts) == len(COLLECTION_PROTOCOL_CATEGORIES)

    # Same-session leakage protection check:
    # 3 bouts sliced from `long_session_v1.npz` + 1 short episode = only 2 independent recording sessions!
    # All 3 bouts MUST be grouped into a single indivisible cluster (`split_feasible=False`, zero cross-session leakage).
    sp = rep_a.split_manifest
    assert sp.total_unique_clusters == 2
    assert sp.split_feasible is False
    assert sp.leakage_free_verified is True
    assert len(rep_a.duplicate_analysis.same_source_session_groups) == 1
    assert len(rep_a.duplicate_analysis.same_source_session_groups[0]) == 3
    assert len(set(sp.train_episode_ids) & set(sp.val_episode_ids)) == 0
    assert len(set(sp.train_episode_ids) & set(sp.test_episode_ids)) == 0
    assert len(set(sp.val_episode_ids) & set(sp.test_episode_ids)) == 0

    # Adding a 3rd genuinely independent Schema v2.0 session makes a true 3-way split feasible
    rec_v2_indep = TrajectoryRecorder(joint_names=joint_names, task_label="hand_articulation_v2_indep")
    rec_v2_indep.episode_id = "ep_short_raw_hands_indep"
    for i in range(45):
        t = i / 25.0
        s = float(np.cos(2.0 * np.pi * 0.65 * t + 0.7))
        p3d = p3d_long[0].copy()
        p3d[15] = [-0.20 + 0.16 * s, 0.25, -0.22 - 0.14 * s]
        p3d[16] = [0.20 - 0.14 * s, 0.24, -0.22 + 0.14 * s]
        lh = np.full((21, 3), -0.035 * s, dtype=np.float32)
        rh = np.full((21, 3), 0.035 * s, dtype=np.float32)
        q_f = neutral_q.copy()
        q_f[21] = np.clip(neutral_q[21] - 0.45 * s, lower[21], upper[21])
        q_f[13] = np.clip(lower[13] + 0.6 * (upper[13] - lower[13]) * (0.5 - 0.5 * s), lower[13], upper[13])
        q_f[31] = np.clip(lower[31] + 0.6 * (upper[31] - lower[31]) * (0.5 + 0.5 * s), lower[31], upper[31])
        rec_v2_indep.append(
            timestamp=t,
            control_timestamp=t + 0.001,
            frame_index=i,
            pose_3d=p3d,
            pose_2d=np.full((33, 3), 0.5, dtype=np.float32),
            left_hand_pts=lh,
            right_hand_pts=rh,
            pose_conf=np.full(33, 0.95, dtype=np.float32),
            pose_vis=np.full(33, 0.95, dtype=np.float32),
            left_hand_score=0.92,
            right_hand_score=0.92,
            q_target=q_f,
            q_filtered=q_f,
            v_ref=np.zeros(n_j),
            a_ref=np.zeros(n_j),
            j_ref=np.zeros(n_j),
            q_ctrl_cmd=q_f,
            applied_torques_nm=np.zeros(n_j),
            q_actual=q_f,
            q_dot_actual=np.zeros(n_j),
            ik_error_m=0.005,
            occlusion_flag=False,
        )
    rec_v2_indep.stop()
    indep_path = raw_dir / "ep_short_raw_hands_indep.npz"
    rec_v2_indep.save(indep_path)

    replay_and_curate_recorded_sessions_to_v2(
        [indep_path],
        dataset_dir=ds_out,
        export_dir=exp_out,
        scene_xml_path=DEFAULT_SCENE_XML,
        max_segment_duration_s=10.0,
    )
    rep_3sess = analyze_dataset_readiness(
        exp_out,
        joint_names=joint_names,
        lower_limits=lower,
        upper_limits=upper,
        seed=42,
    )
    sp3 = rep_3sess.split_manifest
    assert sp3.total_unique_clusters == 3
    assert sp3.split_feasible is True
    assert sp3.leakage_free_verified is True
    assert (sp3.train_raw_hand_3d_frames + sp3.val_raw_hand_3d_frames + sp3.test_raw_hand_3d_frames) == 90

    assert r_json.exists() and r_md.exists() and r_split.exists() and r_plot.exists()
    md_out = format_readiness_report_markdown(rep_a)
    assert "## 7. Extended Diversity Audit" in md_out
    assert "Demonstration Collection Protocol Category Coverage" in md_out
    assert "Data Quantity vs. Data Diversity & Temporal Imitation Readiness Assessment" in md_out
    assert "Same Source-Session Lineage Groups:" in md_out


def test_analytics_excludes_policies_and_detects_subsequence_leakage(tmp_path: Path) -> None:
    """Verifies non-episode NPZ exclusion and contiguous sub-sequence containment clustering."""
    from imitation.analytics import _discover_episode_files, analyze_dataset_readiness
    from imitation.metrics import TrajectoryRecorder
    from imitation.retargeting import UnitreeG1Retargeter
    from imitation.sim import UnitreeG1Simulator

    sim = UnitreeG1Simulator(DEFAULT_SCENE_XML, render_width=64, render_height=64)
    ret = UnitreeG1Retargeter(sim.model)
    joint_names = ret.joint_names
    lower = ret.lower_limits.copy()
    upper = ret.upper_limits.copy()
    neutral_q = ret.neutral_controlled_q().copy()
    n_j = len(joint_names)
    sim.close()

    # Non-episode artifacts that must be ignored by `_discover_episode_files`
    for bad_name in (
        "bc_policy.npz",
        "bc_v1_policy.npz",
        "bc_v1_multiep_policy.npz",
        "bc_v2_temporal_policy.npz",
        "consolidated_dataset.npz",
        "validation_telemetry.npz",
    ):
        np.savez_compressed(tmp_path / bad_name, dummy=np.array([1.0]))

    # Create a 60-frame parent recording and a 25-frame contiguous sub-slice with NO shared camera_metadata
    qs = []
    for i in range(60):
        q = neutral_q.copy()
        q[3] = np.clip(neutral_q[3] + 0.35 * np.sin(2.0 * np.pi * i / 30.0), lower[3], upper[3])
        q[21] = np.clip(neutral_q[21] - 0.30 * np.cos(2.0 * np.pi * i / 25.0), lower[21], upper[21])
        qs.append(q)

    def _save_seq(ep_id: str, q_seq: list[np.ndarray]) -> Path:
        rec = TrajectoryRecorder(joint_names=joint_names, task_label="subseq_test")
        rec.episode_id = ep_id
        for idx, q in enumerate(q_seq):
            t = idx / 25.0
            rec.append(
                timestamp=t,
                control_timestamp=t + 0.002,
                frame_index=idx,
                pose_3d=np.zeros((33, 3), dtype=np.float32),
                pose_2d=np.full((33, 3), 0.5, dtype=np.float32),
                pose_conf=np.full(33, 0.95, dtype=np.float32),
                pose_vis=np.full(33, 0.95, dtype=np.float32),
                left_hand_pts=np.zeros((21, 3), dtype=np.float32),
                right_hand_pts=np.zeros((21, 3), dtype=np.float32),
                left_hand_score=0.95,
                right_hand_score=0.95,
                q_target=q,
                q_filtered=q,
                v_ref=np.zeros(n_j),
                a_ref=np.zeros(n_j),
                j_ref=np.zeros(n_j),
                q_ctrl_cmd=q,
                applied_torques_nm=np.zeros(n_j),
                q_actual=q,
                q_dot_actual=np.zeros(n_j),
                ik_error_m=0.005,
                occlusion_flag=False,
            )
        rec.stop()
        return rec.save(tmp_path / f"{ep_id}.npz")

    _save_seq("ep_parent_full", qs)
    _save_seq("ep_unlabeled_slice", qs[15:40])

    _, discovered = _discover_episode_files(tmp_path)
    discovered_names = sorted(p.name for p, _ in discovered)
    assert discovered_names == ["ep_parent_full.npz", "ep_unlabeled_slice.npz"]

    rep = analyze_dataset_readiness(
        tmp_path,
        joint_names=joint_names,
        lower_limits=lower,
        upper_limits=upper,
        seed=42,
    )
    assert rep.inventory.total_episode_files_found == 2
    assert rep.duplicate_analysis.unique_cluster_count == 1
    assert len(rep.duplicate_analysis.subsequence_groups) == 1
    assert rep.split_manifest.split_feasible is False
    assert rep.split_manifest.leakage_free_verified is True


def test_temporal_bc_v2_causality_boundaries_persistence_tcn_and_mujoco(tmp_path: Path) -> None:
    """Phase 10 verification for Temporal Behavior Cloning v2:
    1. Temporal window construction & causality (zero future leakage: mutating frames t' > t never alters window at t)
    2. Episode boundary isolation & buffer initialization/reset (edge-replicated init with 0 vel/dt; reset clears stale history)
    3. Missing observations, hand-state exponential persistence decay, and timestamp handling
    4. Training-only normalization, TCN model output shape/limit clipping, training reproducibility, and checkpoint save/load
    5. Controller & MuJoCo closed-loop integration, targeted hand-dropout experiments, and comparative evaluation metrics
    """
    import json
    from imitation.imitation_learning import BCTrainingConfig
    from imitation.metrics import TrajectoryRecorder
    from imitation.perception import HandObservation, PerceptionResult
    from imitation.retargeting import UnitreeG1Retargeter
    from imitation.sim import UnitreeG1Simulator
    from imitation.temporal_bc import (
        BCV2_FRAME_FEATURE_DIM,
        BCv2TrainingConfig,
        TemporalConvNetBCPolicy,
        TemporalObservationBuffer,
        extract_episode_temporal_windows,
        format_temporal_bc_v2_report_markdown,
        run_temporal_bc_v2_experiment,
        train_bc_v2_tcn_model,
    )

    sim = UnitreeG1Simulator(DEFAULT_SCENE_XML, render_width=64, render_height=64)
    ret = UnitreeG1Retargeter(sim.model)
    joint_names = ret.joint_names
    n_j = len(joint_names)
    lower = ret.lower_limits.copy()
    upper = ret.upper_limits.copy()
    sim.close()

    # ------------------------------------------------------------------
    # (1, 2, 3) TemporalObservationBuffer initialization, causality, hand persistence decay & reset
    # ------------------------------------------------------------------
    buf = TemporalObservationBuffer(window_size=4, hand_decay_tau_s=0.25, hand_max_hold_s=0.60)
    assert buf.num_buffered_frames == 0

    base_pose = np.zeros((33, 3), dtype=np.float64)
    base_pose[11] = [-0.18, 0.0, 0.0]
    base_pose[12] = [0.18, 0.0, 0.0]
    base_pose[23] = [-0.12, 0.45, 0.0]
    base_pose[24] = [0.12, 0.45, 0.0]
    base_pose[13] = [-0.22, 0.20, -0.15]
    base_pose[14] = [0.22, 0.20, -0.15]
    base_pose[15] = [-0.26, 0.15, -0.28]
    base_pose[16] = [0.26, 0.15, -0.28]

    lh_valid = np.zeros((21, 3), dtype=np.float64)
    rh_valid = np.zeros((21, 3), dtype=np.float64)
    for tip in (4, 8, 12, 16, 20):
        lh_valid[tip] = [0.03, 0.09, -0.02]
        rh_valid[tip] = [-0.03, 0.09, -0.02]

    # Frame 0 push: pre-episode slots [0, 1, 2] must be initialized with zero velocity and dt=0
    w0 = buf.push_frame(
        base_pose,
        np.full(33, 0.95),
        lh_valid,
        rh_valid,
        np.array([0.92, 0.92]),
        timestamp=0.0,
        tracking_valid=True,
    )
    assert w0.shape == (4, BCV2_FRAME_FEATURE_DIM)
    assert np.allclose(w0[0, 86:108], 0.0)
    assert w0[-1, 82] == 1.0 and w0[-1, 83] == 1.0  # lh_obs_now=1, rh_obs_now=1
    assert w0[-1, 84] == 1.0 and w0[-1, 85] == 1.0  # persistence weights = 1.0

    # Frame 1 push with hand dropout (left_hand_3d=None, score=0) at t=0.05s:
    # Verify exponential hand persistence decay: exp(-0.05 / 0.25) = exp(-0.2) ~= 0.81873
    w1 = buf.push_frame(
        base_pose + 0.01,
        np.full(33, 0.95),
        None,
        None,
        np.array([0.0, 0.0]),
        timestamp=0.05,
        tracking_valid=True,
    )
    expected_decay = float(np.exp(-0.05 / 0.25))
    assert w1[-1, 82] == 0.0 and w1[-1, 83] == 0.0  # currently unobserved
    assert abs(w1[-1, 84] - expected_decay) < 1e-6
    assert np.allclose(w1[-1, 52:67], w0[-1, 52:67] * expected_decay)
    # Fingertip radial velocity during dropout must be zero (no stale velocity extrapolation!)
    assert np.allclose(w1[-1, 98:108], 0.0)

    # Frame 2 push after max_hold_s (t=0.80s > 0.60s): hand persistence must decay completely to 0.0
    w2 = buf.push_frame(
        base_pose + 0.02,
        np.full(33, 0.95),
        None,
        None,
        np.array([0.0, 0.0]),
        timestamp=0.80,
        tracking_valid=True,
    )
    assert w2[-1, 84] == 0.0 and w2[-1, 85] == 0.0
    assert np.allclose(w2[-1, 52:82], 0.0)

    # Episode boundary reset must purge all history and hand persistence state
    buf.reset()
    assert buf.num_buffered_frames == 0
    w_after_reset = buf.push_frame(
        base_pose,
        np.full(33, 0.95),
        None,
        None,
        np.array([0.0, 0.0]),
        timestamp=0.0,
        tracking_valid=True,
    )
    assert w_after_reset[-1, 84] == 0.0  # zero stale hand bleed from previous episode!

    # ------------------------------------------------------------------
    # Build 4 synthetic multi-episode demonstrations & verify strict causality (zero future leakage)
    # ------------------------------------------------------------------
    ds_dir = tmp_path / "bcv2_ds"
    ds_dir.mkdir(parents=True, exist_ok=True)
    n_frames = 36

    for ep_idx in range(4):
        sim_ep = UnitreeG1Simulator(DEFAULT_SCENE_XML, render_width=64, render_height=64)
        ret_ep = UnitreeG1Retargeter(sim_ep.model)
        rec = TrajectoryRecorder(joint_names=joint_names, task_label=f"temporal_wave_{ep_idx}")
        rec.episode_id = f"ep_temp_{ep_idx:02d}"
        for i in range(n_frames):
            t = i / 25.0
            phase = 2.0 * np.pi * (0.60 * t) + 0.30 * ep_idx
            s1 = float(np.sin(phase))
            c1 = float(np.cos(phase))

            p3d = base_pose.astype(np.float32).copy()
            p3d[13] = [-0.22 + 0.09 * s1, 0.22 - 0.06 * c1, -0.14 + 0.06 * s1]
            p3d[15] = [-0.25 + 0.15 * s1, 0.15 - 0.12 * c1, -0.28 + 0.10 * s1]
            p3d[14] = [0.22 - 0.09 * c1, 0.22 - 0.06 * s1, -0.14 - 0.06 * c1]
            p3d[16] = [0.25 - 0.15 * c1, 0.15 - 0.12 * s1, -0.28 - 0.10 * c1]

            lh = np.zeros((21, 3), dtype=np.float32)
            rh = np.zeros((21, 3), dtype=np.float32)
            curl = 0.5 * (1.0 + s1)
            for tip in (4, 8, 12, 16, 20):
                lh[tip] = [0.02, 0.04 + 0.08 * (1.0 - curl), -0.02]
                rh[tip] = [0.02, 0.04 + 0.08 * curl, -0.02]

            obs_s = PerceptionResult(
                pose_detected=True,
                pose_2d=None,
                pose_3d=p3d,
                pose_visibility=np.full(33, 0.95, dtype=np.float32),
                pose_confidence=np.full(33, 0.95, dtype=np.float32),
                left_hand=HandObservation("left", np.zeros((21, 3)), lh, 0.92, timestamp=t),
                right_hand=HandObservation("right", np.zeros((21, 3)), rh, 0.92, timestamp=t),
                occlusion_warning=False,
                timestamp=t,
                tracking_valid=True,
            )
            q_ref = ret_ep.retarget(obs_s).q_controlled.copy()

            rec.append(
                timestamp=t,
                control_timestamp=t + 0.001,
                frame_index=i,
                pose_3d=p3d,
                pose_2d=np.full((33, 3), 0.5, dtype=np.float32),
                left_hand_pts=lh,
                right_hand_pts=rh,
                pose_conf=np.full(33, 0.95, dtype=np.float32),
                pose_vis=np.full(33, 0.95, dtype=np.float32),
                left_hand_score=0.92,
                right_hand_score=0.92,
                q_target=q_ref,
                q_filtered=q_ref,
                v_ref=np.zeros(n_j),
                a_ref=np.zeros(n_j),
                j_ref=np.zeros(n_j),
                q_ctrl_cmd=q_ref,
                applied_torques_nm=np.zeros(n_j),
                q_actual=q_ref,
                q_dot_actual=np.zeros(n_j),
                ik_error_m=0.004,
                occlusion_flag=False,
            )
        rec.stop()
        rec.save(ds_dir / f"ep_temp_{ep_idx:02d}.npz")
        sim_ep.close()

    # Strict causality verification: corrupting future frames (t > 12) in an episode must have ZERO effect on windows [0..12]
    ep0_path = ds_dir / "ep_temp_00.npz"
    xw_clean, y_clean, ts_clean, hmask_clean = extract_episode_temporal_windows(ep0_path, window_size=4)
    assert xw_clean.shape == (n_frames, 4, BCV2_FRAME_FEATURE_DIM)
    assert y_clean.shape == (n_frames, n_j)
    assert len(ts_clean) == n_frames
    assert np.all(hmask_clean)

    mut_path = tmp_path / "ep_future_mutated.npz"
    d_mut = dict(np.load(ep0_path, allow_pickle=False))
    p_mut = d_mut["human_pose_3d"].copy()
    p_mut[13:] += 9.99  # massively alter all future frames t >= 13
    d_mut["human_pose_3d"] = p_mut
    np.savez_compressed(mut_path, **d_mut)
    xw_mut, _, _, _ = extract_episode_temporal_windows(mut_path, window_size=4)
    assert np.array_equal(xw_clean[:13], xw_mut[:13])  # bit-identical for all t <= 12 (zero future leakage!)

    # ------------------------------------------------------------------
    # (4) TCN training reproducibility, normalization invertibility, output bounds & checkpoint round-trip
    # ------------------------------------------------------------------
    cfg_v2 = BCv2TrainingConfig(
        window_size=4,
        conv_channels=(48, 32),
        max_epochs=45,
        patience=15,
        landmark_noise_std_m=0.015,
        augmentation_copies=1,
        seed=99,
    )
    assert cfg_v2.receptive_field_frames == 4

    pol_1, hist_1 = train_bc_v2_tcn_model(
        xw_clean,
        y_clean,
        lower_limits=lower,
        upper_limits=upper,
        joint_names=joint_names,
        config=cfg_v2,
    )
    pol_2, hist_2 = train_bc_v2_tcn_model(
        xw_clean,
        y_clean,
        lower_limits=lower,
        upper_limits=upper,
        joint_names=joint_names,
        config=cfg_v2,
    )
    assert hist_1.train_losses_norm_mse == hist_2.train_losses_norm_mse
    assert np.allclose(pol_1.W_conv1, pol_2.W_conv1, atol=1e-12)
    assert np.allclose(pol_1.W_conv2, pol_2.W_conv2, atol=1e-12)
    assert np.allclose(pol_1.W_lin, pol_2.W_lin, atol=1e-12)

    # Target normalization invertibility & output joint limit clipping
    yn = pol_1.normalize_y(y_clean)
    assert np.allclose(pol_1.denormalize_y(yn), y_clean, atol=1e-10)
    q_single, fb_s = pol_1.predict_from_window(xw_clean[0])
    q_batch, fb_b = pol_1.predict_from_window(xw_clean)
    assert q_single.shape == (n_j,)
    assert q_batch.shape == (n_frames, n_j)
    assert fb_s is False and fb_b is False
    assert np.all(q_batch >= lower - 1e-7) and np.all(q_batch <= upper + 1e-7)

    # Checkpoint save & load equivalence
    ckpt_v2 = tmp_path / "bcv2_ckpt.npz"
    pol_1.save(ckpt_v2)
    pol_loaded = TemporalConvNetBCPolicy.load(ckpt_v2)
    q_loaded, _ = pol_loaded.predict_from_window(xw_clean)
    assert np.allclose(q_batch, q_loaded, atol=1e-5)

    # ------------------------------------------------------------------
    # (5) Full Multi-Episode BC v1 vs Temporal BC v2 Experiment, Hand-Dropout Suite & Closed-Loop MuJoCo Rollout
    # ------------------------------------------------------------------
    out_v1 = tmp_path / "v1_pol.npz"
    out_v2 = tmp_path / "v2_pol.npz"
    out_json = tmp_path / "v2_rep.json"
    out_md = tmp_path / "v2_rep.md"
    out_plot = tmp_path / "v2_plot.png"

    _, _, comp_rep = run_temporal_bc_v2_experiment(
        ds_dir,
        scene_xml_path=DEFAULT_SCENE_XML,
        v1_config=BCTrainingConfig(hidden_dims=(48, 32), max_epochs=45, seed=99),
        v2_config=cfg_v2,
        v1_policy_out_path=out_v1,
        v2_policy_out_path=out_v2,
        report_json_path=out_json,
        report_md_path=out_md,
        plot_png_path=out_plot,
    )

    assert comp_rep.split_mode == "episode_level_3way"
    assert len(comp_rep.train_episode_ids) == 2
    assert len(comp_rep.val_episode_ids) == 1
    assert len(comp_rep.test_episode_ids) == 1
    assert len(set(comp_rep.train_episode_ids) & set(comp_rep.test_episode_ids)) == 0
    assert len(comp_rep.hand_dropout_experiments) == 5
    for ro in comp_rep.bc_v2_simulation_rollouts:
        assert ro.rollout_succeeded is True
        assert ro.position_limit_violations == 0
        assert ro.velocity_limit_violations == 0
        assert ro.acceleration_limit_violations == 0

    assert out_v1.exists() and out_v2.exists() and out_json.exists() and out_md.exists() and out_plot.exists()
    md_str = format_temporal_bc_v2_report_markdown(comp_rep)
    assert "## 3. Phase-4 Targeted Hand-State Persistence & Dropout Experiments" in md_str
    assert "## 4. Phase-8 Closed-Loop MuJoCo Simulation Rollout Comparison" in md_str


def test_mujoco_simulator_reset_isolation_and_leakage_detection() -> None:
    """Detects simulator state leakage across runs by comparing a clean simulator against a heavily perturbed & reset simulator."""
    from imitation.controller import JointPDController
    from imitation.hand_diagnostics import _build_regime_sequence
    from imitation.retargeting import UnitreeG1Retargeter
    from imitation.sim import UnitreeG1Simulator
    from imitation.trajectory import AdaptiveTrajectoryGenerator

    sim_clean = UnitreeG1Simulator(DEFAULT_SCENE_XML, render_width=160, render_height=120)
    sim_dirty = UnitreeG1Simulator(DEFAULT_SCENE_XML, render_width=160, render_height=120)
    try:
        ret = UnitreeG1Retargeter(sim_clean.model, ik_iterations=12, mirror_robot=False)
        qpos_idx = ret.qpos_indices
        names = ret.joint_names
        lo, hi = ret.lower_limits, ret.upper_limits
        neutral = ret.neutral_controlled_q()

        # Contaminate sim_dirty with extreme joint positions, velocities, actuators, time, and grip counters
        extreme_q = np.clip(neutral + 0.55, lo, hi)
        extreme_v = np.full_like(neutral, 3.25)
        for _ in range(5):
            sim_dirty.apply_controlled_joints(
                qpos_idx,
                extreme_q,
                q_dot_values=extreme_v,
                ctrl_targets=extreme_q,
                left_grip_ratio=0.95,
                right_grip_ratio=0.95,
            )
        sim_dirty.data.time = 12.345
        sim_dirty.data.qacc[:] = 1.5

        # Reset both simulators to the exact same initial configuration
        clean_goals, obs_seq = _build_regime_sequence(sim_clean.model, "02_slow_finger_flexion_0_4hz", 1, seed=42, n_frames=20)
        init_q = clean_goals[0].copy()
        sim_clean.reset(initial_qpos_indices=qpos_idx, initial_q_values=init_q)
        sim_dirty.reset(initial_qpos_indices=qpos_idx, initial_q_values=init_q)

        snap_c = sim_clean.get_state_snapshot()
        snap_d = sim_dirty.get_state_snapshot()
        assert snap_c["time"] == 0.0 and snap_d["time"] == 0.0
        assert np.array_equal(snap_c["qpos"], snap_d["qpos"])
        assert np.array_equal(snap_c["qvel"], snap_d["qvel"])
        assert np.array_equal(snap_c["qacc"], snap_d["qacc"])
        assert np.array_equal(snap_c["ctrl"], snap_d["ctrl"])
        assert snap_c["prev_l_grip"] == 0.0 and snap_d["prev_l_grip"] == 0.0
        assert snap_c["l_stable_frames"] == 0 and snap_d["l_stable_frames"] == 0

        # Execute identical closed-loop rollout on both simulators and verify zero state leakage
        def run_rollout(sim_obj: UnitreeG1Simulator) -> np.ndarray:
            r_loc = UnitreeG1Retargeter(sim_obj.model, ik_iterations=12, mirror_robot=False)
            r_loc.reset()
            tg = AdaptiveTrajectoryGenerator(names, lo, hi, neutral_q=neutral, deadband_rad=0.0035)
            ct = JointPDController(names, lo, hi, natural_freq_hz=16.0, feedforward_vel_gain=0.82)
            tg.reset(init_q, initial_t=-1.0 / 30.0)
            ct.reset(init_q, initial_t=-1.0 / 30.0)
            traj = []
            for obs_i in obs_seq:
                ro = r_loc.retarget(obs_i)
                q_pre, v_pre = sim_obj.get_controlled_state(qpos_idx)
                tr = tg.step(ro.q_controlled, timestamp=obs_i.timestamp, confidence=ro.joint_confidence, q_actual=q_pre, v_actual=v_pre)
                cr = ct.step(tr.q_ref, timestamp=obs_i.timestamp, v_commanded=tr.v_ref, q_measured=q_pre, q_dot_measured=v_pre, q_raw_ik=ro.q_controlled)
                sim_obj.apply_controlled_joints(qpos_idx, cr.q_actual, q_dot_values=cr.q_dot_actual, ctrl_targets=cr.q_ctrl_target)
                q_post, _ = sim_obj.get_controlled_state(qpos_idx)
                traj.append(q_post)
            return np.stack(traj, axis=0)

        traj_clean = run_rollout(sim_clean)
        traj_dirty = run_rollout(sim_dirty)
        assert np.array_equal(traj_clean, traj_dirty)
    finally:
        sim_clean.close()
        sim_dirty.close()


def test_retargeter_and_legacy_temporal_buffer_regime_isolation() -> None:
    """Verifies that retargeters and legacy/stabilized temporal BC buffers reset cleanly with zero cross-regime leakage."""
    from imitation.hand_diagnostics import (
        _LegacyRetargeter74f25c5,
        _LegacyTemporalObservationBuffer74f25c5,
        _build_regime_sequence,
        _hash_observation_sequence,
    )
    from imitation.retargeting import UnitreeG1Retargeter
    from imitation.sim import UnitreeG1Simulator
    from imitation.temporal_bc import TemporalObservationBuffer

    sim = UnitreeG1Simulator(DEFAULT_SCENE_XML, render_width=160, render_height=120)
    try:
        _, obs_r1 = _build_regime_sequence(sim.model, "01_stationary_hand_pose", 0, seed=42, n_frames=15)
        _, obs_r3 = _build_regime_sequence(sim.model, "03_fast_agile_grasp_1_4hz", 2, seed=42, n_frames=15)
        _, obs_r1_repeat = _build_regime_sequence(sim.model, "01_stationary_hand_pose", 0, seed=42, n_frames=15)
        _, obs_r1_seed2 = _build_regime_sequence(sim.model, "01_stationary_hand_pose", 0, seed=101, n_frames=15)

        # Paired observation determinism & seed separation
        assert _hash_observation_sequence(obs_r1) == _hash_observation_sequence(obs_r1_repeat)
        assert _hash_observation_sequence(obs_r1) != _hash_observation_sequence(obs_r1_seed2)

        # Retargeter reset isolation (both stabilized and legacy 74f25c5)
        for cls in (UnitreeG1Retargeter, _LegacyRetargeter74f25c5):
            r_fresh = cls(sim.model, ik_iterations=12, mirror_robot=False)
            r_reused = cls(sim.model, ik_iterations=12, mirror_robot=False)
            for obs_i in obs_r3:
                r_reused.retarget(obs_i)
            r_reused.reset()
            r_fresh.reset()
            out_fresh = np.stack([r_fresh.retarget(o).q_controlled for o in obs_r1], axis=0)
            out_reused = np.stack([r_reused.retarget(o).q_controlled for o in obs_r1], axis=0)
            assert np.array_equal(out_fresh, out_reused)

        # Legacy 74f25c5 temporal buffer vs stabilized buffer: verify reset isolation and un-deadzoned right+left hand behavior
        buf_leg_a = _LegacyTemporalObservationBuffer74f25c5(window_size=8)
        buf_leg_b = _LegacyTemporalObservationBuffer74f25c5(window_size=8)
        buf_stab = TemporalObservationBuffer(window_size=8)

        for o in obs_r3:
            buf_leg_b.push_frame(
                o.pose_3d,
                o.pose_confidence,
                o.left_hand.landmarks_3d if o.left_hand else None,
                o.right_hand.landmarks_3d if o.right_hand else None,
                np.array([o.left_hand.score if o.left_hand else 0.0, o.right_hand.score if o.right_hand else 0.0]),
                timestamp=o.timestamp,
                tracking_valid=o.tracking_valid,
            )
        buf_leg_b.reset()

        win_a = win_b = win_s = None
        for o in obs_r1:
            lh = o.left_hand.landmarks_3d if o.left_hand else None
            rh = o.right_hand.landmarks_3d if o.right_hand else None
            sc = np.array([o.left_hand.score if o.left_hand else 0.0, o.right_hand.score if o.right_hand else 0.0])
            win_a = buf_leg_a.push_frame(o.pose_3d, o.pose_confidence, lh, rh, sc, timestamp=o.timestamp, tracking_valid=o.tracking_valid)
            win_b = buf_leg_b.push_frame(o.pose_3d, o.pose_confidence, lh, rh, sc, timestamp=o.timestamp, tracking_valid=o.tracking_valid)
            win_s = buf_stab.push_frame(o.pose_3d, o.pose_confidence, lh, rh, sc, timestamp=o.timestamp, tracking_valid=o.tracking_valid)
        assert win_a is not None and win_b is not None and win_s is not None
        assert np.array_equal(win_a, win_b)
        # Legacy buffer has no deadzone on left/right fingertip radial velocities, whereas stabilized buffer suppresses small jitter
        assert np.max(np.abs(win_a[:, 98:108])) >= np.max(np.abs(win_s[:, 98:108]))
    finally:
        sim.close()


def test_hand_jitter_diagnosis_instrumentation_and_stabilization(tmp_path: Path) -> None:
    """Audited verification for the Hand Jitter Diagnosis and Stabilization Benchmark:
    1. Multi-seed deterministic reproducibility & paired observation identity
    2. MuJoCo reset isolation and zero initial-state divergence between BEFORE and AFTER
    3. Baseline reconstruction audit against Git commit 74f25c5
    4. Valid per-regime and seed-level metrics (stationary vs dynamic distinction, dropout/recovery, synthetic scope disclosure)
    5. Tracking responsiveness & stability without enforcing arbitrary smoothing percentage thresholds
    """
    from imitation.hand_diagnostics import (
        format_hand_jitter_report_markdown,
        run_hand_jitter_diagnostic_and_stabilization_benchmark,
    )

    out_json = tmp_path / "hand_jitter.json"
    out_md = tmp_path / "hand_jitter.md"
    out_plot = tmp_path / "hand_jitter.png"

    eval_seeds = (42, 101)
    rep1 = run_hand_jitter_diagnostic_and_stabilization_benchmark(
        DEFAULT_SCENE_XML,
        seeds=eval_seeds,
        output_json=out_json,
        output_md=out_md,
        output_plot_png=out_plot,
    )
    rep2 = run_hand_jitter_diagnostic_and_stabilization_benchmark(
        DEFAULT_SCENE_XML,
        seeds=eval_seeds,
    )

    # 1. Synthetic evaluation disclosure & multi-seed structure
    assert rep1.is_synthetic_evaluation is True
    assert rep1.seeds_evaluated == list(eval_seeds)
    assert len(rep1.regime_comparisons) == 5
    assert len(rep1.seed_regime_results) == len(eval_seeds) * 5
    assert len(rep1.stationary_per_joint_before) == 28
    assert len(rep1.stationary_per_joint_after) == 28
    assert len(rep1.metric_definitions) >= 10

    # 2. Reset-isolation & paired observation verification
    rv = rep1.reset_isolation_verification
    assert rv is not None
    assert rv.all_initial_states_identical is True
    assert rv.all_initial_times_zero is True
    assert rv.all_paired_observations_identical is True
    assert rv.max_initial_qpos_diff_rad == 0.0
    assert rv.max_initial_qvel_diff_rad_s == 0.0
    assert rv.max_initial_ctrl_diff_rad == 0.0
    assert rv.total_variant_runs == len(eval_seeds) * 5 * 2

    # 3. Baseline reconstruction audit against 74f25c5
    bv = rep1.baseline_verification
    assert bv is not None
    assert bv.baseline_commit == "74f25c5"
    assert len(bv.component_audits) == 4
    assert all(ca.equivalence_status == "exact_match" for ca in bv.component_audits)

    # 4. Deterministic reproducibility across repeated runs (ignoring wall-clock latency fields)
    for s1, s2 in zip(rep1.seed_regime_results, rep2.seed_regime_results):
        assert s1.seed == s2.seed
        assert s1.regime_name == s2.regime_name
        assert s1.paired_observation_sha256 == s2.paired_observation_sha256
        assert s1.before_actual_rms_step_rad == s2.before_actual_rms_step_rad
        assert s1.after_actual_rms_step_rad == s2.after_actual_rms_step_rad
        assert s1.before_residual_jitter_rms_rad == s2.before_residual_jitter_rms_rad
        assert s1.after_residual_jitter_rms_rad == s2.after_residual_jitter_rms_rad
        assert s1.before_tracking_rmse_vs_clean_goal_rad == s2.before_tracking_rmse_vs_clean_goal_rad
        assert s1.after_tracking_rmse_vs_clean_goal_rad == s2.after_tracking_rmse_vs_clean_goal_rad
        assert s1.before_mean_jerk_rad_s3 == s2.before_mean_jerk_rad_s3
        assert s1.after_mean_jerk_rad_s3 == s2.after_mean_jerk_rad_s3

    # 5. Metric validity: stationary vs dynamic flags, dropout metrics populated only on regime 05
    stat_r = next(r for r in rep1.regime_comparisons if r.regime_name == "01_stationary_hand_pose")
    fast_r = next(r for r in rep1.regime_comparisons if r.regime_name == "03_fast_agile_grasp_1_4hz")
    drop_r = next(r for r in rep1.regime_comparisons if r.regime_name == "05_hand_dropout_and_reacquisition")
    assert stat_r.is_stationary_regime is True
    assert fast_r.is_stationary_regime is False
    assert stat_r.before_dropout_hold_drift_rad is None
    assert drop_r.before_dropout_hold_drift_rad is not None
    assert drop_r.after_dropout_hold_drift_rad is not None
    assert drop_r.after_reacquisition_spike_rad is not None

    # 6. Scientifically grounded stability & responsiveness assertions (no arbitrary smoothing % thresholds)
    assert stat_r.after_actual_joint_rms_fluctuation_rad < stat_r.before_actual_joint_rms_fluctuation_rad
    assert stat_r.after_wrist_rms_fluctuation_rad < stat_r.before_wrist_rms_fluctuation_rad
    assert stat_r.after_mean_jerk_rad_s3 < stat_r.before_mean_jerk_rad_s3
    assert fast_r.after_tracking_rmse_vs_clean_goal_rad < fast_r.before_tracking_rmse_vs_clean_goal_rad
    assert fast_r.after_residual_jitter_rms_rad < fast_r.before_residual_jitter_rms_rad
    assert fast_r.after_response_lag_ms <= fast_r.before_response_lag_ms + 33.4

    # 7. Report artifacts and required audited sections
    assert out_json.exists() and out_md.exists() and out_plot.exists()
    md_text = format_hand_jitter_report_markdown(rep1)
    assert "## 1. Root Causes Identified & Benchmark Methodology" in md_text
    assert "## 2. Reset-Isolation & Regime-Isolation Verification" in md_text
    assert "## 3. Baseline Reconstruction Verification (`74f25c5` Git History Audit)" in md_text
    assert "## 4. Before-and-After Stabilization Measurements Across All 5 Regimes" in md_text
    assert "## 5. Seed-Level Breakdown" in md_text
    assert "## 7. Computational Latency (Synthetic Scope), Limitations & Scientific Verdict" in md_text
    assert "do NOT constitute proof of end-to-end 30 Hz live webcam" in md_text










