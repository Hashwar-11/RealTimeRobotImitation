"""Automated unit & integration tests for the HumanPlus (HST + HIT) 51-DoF Revo 5-Finger pipeline."""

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
from imitation.filters import JointSafetyFilter, OneEuroFilter
from imitation.metrics import MetricsTracker, TrajectoryRecorder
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
from imitation.policy import (
    HITActionChunkingPolicy,
    TemporalShadowingPolicy,
    train_hit_autonomous_policy_from_npz,
    train_temporal_policy_from_npz,
)
from imitation.retargeting import (
    LEFT_HAND_JOINTS,
    LOWER_BODY_BALANCE_JOINTS,
    RIGHT_HAND_JOINTS,
    UnitreeG1Retargeter,
)
from imitation.sim import UnitreeG1Simulator


def _make_test_hand(side: str, curl: float) -> HandObservation:
    """Builds a 21-point 3D hand observation with finger curl in [0, 1] for unit testing."""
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
) -> PerceptionResult:
    pose_3d = np.zeros((33, 3), dtype=np.float64)
    pose_3d[LEFT_HIP] = [0.11, 0.0, 0.0]
    pose_3d[RIGHT_HIP] = [-0.11, 0.0, 0.0]
    pose_3d[LEFT_SHOULDER] = [0.17, -0.48, 0.0]
    pose_3d[RIGHT_SHOULDER] = [-0.17, -0.48, 0.0]
    pose_3d[NOSE] = [0.0, -0.66, -0.05]

    pose_3d[LEFT_ELBOW] = pose_3d[LEFT_SHOULDER] + np.array(l_el_offset)
    pose_3d[LEFT_WRIST] = pose_3d[LEFT_ELBOW] + np.array(l_wr_offset)
    pose_3d[LEFT_INDEX] = pose_3d[LEFT_WRIST] + np.array([0.0, -0.05, -0.05])
    pose_3d[LEFT_PINKY] = pose_3d[LEFT_WRIST] + np.array([0.03, -0.05, -0.05])

    pose_3d[RIGHT_ELBOW] = pose_3d[RIGHT_SHOULDER] + np.array(r_el_offset)
    pose_3d[RIGHT_WRIST] = pose_3d[RIGHT_ELBOW] + np.array(r_wr_offset)
    pose_3d[RIGHT_INDEX] = pose_3d[RIGHT_WRIST] + np.array([0.0, -0.05, -0.05])
    pose_3d[RIGHT_PINKY] = pose_3d[RIGHT_WRIST] + np.array([-0.03, -0.05, -0.05])

    return PerceptionResult(
        pose_detected=True,
        pose_2d=np.zeros((33, 3), dtype=np.float64),
        pose_3d=pose_3d,
        pose_visibility=np.ones(33, dtype=np.float64),
        left_hand=_make_test_hand("left", left_curl),
        right_hand=_make_test_hand("right", right_curl),
        occlusion_warning=False,
    )


def test_one_euro_filter_reduces_jitter_and_tracks_step() -> None:
    filt = OneEuroFilter(min_cutoff=1.0, beta=0.1)
    rng = np.random.default_rng(42)
    raw = np.sin(np.linspace(0, 2 * np.pi, 100))[:, None] + rng.normal(0, 0.08, (100, 3))
    out = np.array([filt.filter(raw[i], i / 30.0) for i in range(100)])

    raw_jitter = float(np.mean(np.abs(np.diff(raw, n=2, axis=0))))
    out_jitter = float(np.mean(np.abs(np.diff(out, n=2, axis=0))))
    assert out_jitter < raw_jitter * 0.5


def test_safety_filter_clips_limits_and_velocity() -> None:
    safety = JointSafetyFilter(
        joint_names=["j0", "j1"],
        lower_limits=np.array([-1.0, -1.0]),
        upper_limits=np.array([1.0, 1.0]),
        max_velocity=2.0,
        max_acceleration=20.0,
        margin_rad=0.05,
    )
    rep0 = safety.apply(np.array([0.0, 0.0]), timestamp=0.0)
    assert not rep0.has_limit_warning

    rep1 = safety.apply(np.array([5.0, -5.0]), timestamp=0.1)
    assert rep1.clipped_joint_names == ["j0", "j1"]
    assert np.all(rep1.q_safe <= 0.95 + 1e-9)
    assert np.all(rep1.q_safe >= -0.95 - 1e-9)
    assert abs(rep1.q_safe[0] - rep0.q_safe[0]) <= 2.0 * 0.1 + 1e-6


def test_humanplus_hst_whole_body_retargeter_and_5finger_hands() -> None:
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
    )
    res_closed = retargeter.retarget(obs_closed)

    idx_l_index = retargeter.joint_names.index("left_hand_index_0_joint")
    idx_r_index = retargeter.joint_names.index("right_hand_index_0_joint")
    idx_l_ring = retargeter.joint_names.index("left_hand_ring_0_joint")
    idx_r_pinky = retargeter.joint_names.index("right_hand_pinky_0_joint")
    assert res_closed.q_controlled[idx_l_index] < res_open.q_controlled[idx_l_index] - 0.5
    assert res_closed.q_controlled[idx_r_index] > res_open.q_controlled[idx_r_index] + 0.5
    assert res_closed.q_controlled[idx_l_ring] < res_open.q_controlled[idx_l_ring] - 0.5
    assert res_closed.q_controlled[idx_r_pinky] > res_open.q_controlled[idx_r_pinky] + 0.5

    assert len(LEFT_HAND_JOINTS) == 11
    assert len(RIGHT_HAND_JOINTS) == 11
    assert len(LOWER_BODY_BALANCE_JOINTS) == 12
    sim.close()


def test_humanplus_hst_and_hit_policies_and_autonomous_cli(tmp_path: Path) -> None:
    os.environ.setdefault("MUJOCO_GL", "egl")
    out_npz = tmp_path / "demo_traj.npz"

    # Record a 12-frame synthetic trajectory with binocular ego visual embeddings
    rec = TrajectoryRecorder(joint_names=[f"j{i}" for i in range(39)])
    for i in range(12):
        pose = np.zeros((33, 3), dtype=np.float32)
        pose[11] = [0.17, -0.48, 0.0]
        pose[12] = [-0.17, -0.48, 0.0]
        pose[23] = [0.11, 0.0, 0.0]
        pose[24] = [-0.11, 0.0, 0.0]
        q_t = np.sin(np.linspace(0, 1, 39) + i * 0.1).astype(np.float32) * 0.2
        q_a = q_t * 0.95
        ego = np.cos(np.linspace(0, 1, 48) + i * 0.05).astype(np.float32)
        rec.append(i / 30.0, pose, q_t, q_a, 0.005, False, ego_visual_feat=ego)
    rec.save(out_npz)

    # 1. Train HST TemporalShadowingPolicy
    hst_path = tmp_path / "hst_policy.npz"
    hst_pol, hst_stats = train_temporal_policy_from_npz([out_npz], window_size=3)
    assert hst_stats["num_samples"] == 12.0
    hst_pol.save(hst_path)
    loaded_hst = TemporalShadowingPolicy.load(hst_path)
    assert loaded_hst.predict( np.zeros((33, 3)), np.zeros(39)).shape == (39,)

    # 2. Train HIT Action-Chunking Transformer Policy
    hit_path = tmp_path / "hit_policy.npz"
    hit_pol, hit_stats = train_hit_autonomous_policy_from_npz([out_npz], history_len=4, chunk_size=5)
    assert hit_stats["num_samples"] == 12.0
    assert hit_stats["chunk_size"] == 5.0
    hit_pol.save(hit_path)
    loaded_hit = HITActionChunkingPolicy.load(hit_path)
    assert loaded_hit.step_autonomous(np.zeros(39), np.zeros(48)).shape == (39,)

    # 3. Verify CLI autonomous HIT rollout with binocular egocentric vision
    auto_mp4 = tmp_path / "hit_auto.mp4"
    rc_auto = app_main([
        "--autonomous-hit",
        "--hit-policy", str(hit_path),
        "--headless",
        "--max-frames", "8",
        "--width", "320",
        "--height", "240",
        "--output-video", str(auto_mp4),
    ])
    assert rc_auto == 0
    assert auto_mp4.exists() and auto_mp4.stat().st_size > 1000


def test_mediapipe_models_load_and_run_on_blank_frame() -> None:
    with PoseHandTracker(DEFAULT_POSE_MODEL, DEFAULT_HAND_MODEL, enable_hands=True) as tracker:
        blank = np.zeros((240, 320, 3), dtype=np.uint8)
        res = tracker.process(blank, timestamp_ms=33)
        assert res.pose_detected is False
        assert res.occlusion_warning is True
        assert res.left_hand is None
        assert res.right_hand is None


def test_metrics_tracker_and_recorder(tmp_path: Path) -> None:
    tracker = MetricsTracker()
    rec = TrajectoryRecorder(joint_names=["j0", "j1"])
    for i in range(5):
        q = np.array([0.1 * i, -0.05 * i])
        fm = tracker.update(
            timestamp=i / 30.0,
            q_actual=q,
            capture_ms=2.0,
            perception_ms=15.0,
            retarget_ms=1.5,
            sim_render_ms=4.0,
            ik_position_error_m=0.015,
            joint_limit_warnings=[],
            pose_detected=True,
            left_hand_detected=True,
            right_hand_detected=False,
            occlusion_warning=False,
        )
        rec.append(fm.timestamp, None, q, q, 0.015, False)
    summary = tracker.summary()
    assert summary["total_frames"] == 5.0
    assert summary["feasibility_pct"] == 100.0
    saved = rec.save(tmp_path / "traj.npz")
    assert saved.exists()
