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
from imitation.controller import JointPDController
from imitation.filters import JointSafetyFilter, OneEuroFilter
from imitation.imitation_learning import (
    BehavioralCloningPolicy,
    train_and_evaluate_bc_from_episodes,
)
from imitation.metrics import (
    MetricsTracker,
    TrajectoryRecorder,
    save_trajectory_comparison_plot,
)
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
