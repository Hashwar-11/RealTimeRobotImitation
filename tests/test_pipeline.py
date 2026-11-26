"""Automated unit & integration tests for the Unitree G1 imitation pipeline."""

from __future__ import annotations

import os
from pathlib import Path
import numpy as np
import pytest

from imitation.app import (
    DEFAULT_HAND_MODEL,
    DEFAULT_POSE_MODEL,
    DEFAULT_SCENE_XML,
    _make_synthetic_frame,
    _make_synthetic_hand,
    main as app_main,
)
from imitation.filters import JointSafetyFilter, OneEuroFilter
from imitation.metrics import MetricsTracker, TrajectoryRecorder
from imitation.perception import (
    LEFT_ELBOW,
    LEFT_HIP,
    LEFT_INDEX,
    LEFT_PINKY,
    LEFT_SHOULDER,
    LEFT_WRIST,
    NOSE,
    RIGHT_ELBOW,
    RIGHT_HIP,
    RIGHT_INDEX,
    RIGHT_PINKY,
    RIGHT_SHOULDER,
    RIGHT_WRIST,
    PerceptionResult,
    PoseHandTracker,
)
from imitation.retargeting import LEFT_HAND_JOINTS, RIGHT_HAND_JOINTS, UnitreeG1Retargeter
from imitation.sim import UnitreeG1Simulator


def test_one_euro_filter_reduces_jitter_and_tracks_step() -> None:
    filt = OneEuroFilter(min_cutoff=1.0, beta=0.1)
    rng = np.random.default_rng(42)
    raw = np.sin(np.linspace(0, 2 * np.pi, 100))[:, None] + rng.normal(0, 0.08, (100, 3))
    out = np.array([filt.filter(raw[i], i / 30.0) for i in range(100)])

    # Second-order difference (jitter) should be significantly lower after filtering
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

    # Request way outside limit -> should warn and stay within safe bounds + velocity cap
    rep1 = safety.apply(np.array([5.0, -5.0]), timestamp=0.1)
    assert rep1.clipped_joint_names == ["j0", "j1"]
    assert np.all(rep1.q_safe <= 0.95 + 1e-9)
    assert np.all(rep1.q_safe >= -0.95 - 1e-9)
    assert abs(rep1.q_safe[0] - rep0.q_safe[0]) <= 2.0 * 0.1 + 1e-6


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
        left_hand=_make_synthetic_hand("left", left_curl),
        right_hand=_make_synthetic_hand("right", right_curl),
        occlusion_warning=False,
    )


def test_g1_retargeter_ik_and_hand_curl() -> None:
    sim = UnitreeG1Simulator(DEFAULT_SCENE_XML, render_width=320, render_height=240)
    retargeter = UnitreeG1Retargeter(sim.model, ik_iterations=18, mirror_robot=True)

    # Pose 1: arms extended forward with open hands
    obs_open = _build_pose_obs(
        l_el_offset=[0.05, 0.10, -0.25],
        l_wr_offset=[0.0, -0.05, -0.25],
        r_el_offset=[-0.05, 0.10, -0.25],
        r_wr_offset=[0.0, -0.05, -0.25],
        left_curl=0.0,
        right_curl=0.0,
    )
    # Warm-start a few iterations (like live video frames)
    for _ in range(3):
        res_open = retargeter.retarget(obs_open)

    assert res_open.ik_position_error_m < 0.04, f"IK error too large: {res_open.ik_position_error_m}"
    assert np.all(res_open.q_controlled >= retargeter.lower_limits - 1e-6)
    assert np.all(res_open.q_controlled <= retargeter.upper_limits + 1e-6)

    # Pose 2: same arm pose with closed fists -> verify Dex3 finger joints move strongly toward closed bounds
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
    # Left fingers curl negative; right fingers curl positive
    assert res_closed.q_controlled[idx_l_index] < res_open.q_controlled[idx_l_index] - 0.5
    assert res_closed.q_controlled[idx_r_index] > res_open.q_controlled[idx_r_index] + 0.5
    assert res_closed.q_controlled[idx_l_ring] < res_open.q_controlled[idx_l_ring] - 0.5
    assert res_closed.q_controlled[idx_r_pinky] > res_open.q_controlled[idx_r_pinky] + 0.5

    assert len(LEFT_HAND_JOINTS) == 11
    assert len(RIGHT_HAND_JOINTS) == 11
    sim.close()


def test_g1_offscreen_render_and_synthetic_cli(tmp_path: Path) -> None:
    os.environ.setdefault("MUJOCO_GL", "egl")
    out_mp4 = tmp_path / "synthetic_smoke.mp4"
    out_npz = tmp_path / "synthetic_traj.npz"

    rc = app_main([
        "--synthetic",
        "--headless",
        "--max-frames", "12",
        "--width", "320",
        "--height", "240",
        "--output-video", str(out_mp4),
        "--save-trajectory", str(out_npz),
    ])
    assert rc == 0
    assert out_mp4.exists() and out_mp4.stat().st_size > 1000
    assert out_npz.exists()

    data = np.load(out_npz, allow_pickle=False)
    assert data["q_actual"].shape == (12, 39)
    assert data["human_pose_3d"].shape == (12, 33, 3)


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
