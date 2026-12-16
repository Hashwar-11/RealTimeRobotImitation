"""Tests for live performance optimizations, separated in-frame hand diagnostics, and explicit IK failure auditing."""

from __future__ import annotations

from pathlib import Path

import cv2
import numpy as np

from imitation.app import _AsyncVideoWriter
from imitation.perception import (
    LEFT_ELBOW,
    LEFT_HIP,
    LEFT_SHOULDER,
    LEFT_WRIST,
    RIGHT_ELBOW,
    RIGHT_HIP,
    RIGHT_SHOULDER,
    RIGHT_WRIST,
    HandObservation,
    PerceptionResult,
    PoseHandTracker,
)
from imitation.retargeting import IKFailureRecord, UnitreeG1Retargeter, evaluate_heart_gesture_pose
from imitation.robust_diagnostics import HandTrackingDiagnostics, RobotFeasibilityDiagnostics
from imitation.sim import UnitreeG1Simulator

_PROJECT_ROOT = Path(__file__).resolve().parents[1]
_SCENE_XML = _PROJECT_ROOT / "assets" / "unitree_g1" / "scene_with_revo_hands.xml"
_POSE_MODEL = _PROJECT_ROOT / "assets" / "models" / "pose_landmarker_lite.task"
_HAND_MODEL = _PROJECT_ROOT / "assets" / "models" / "hand_landmarker.task"
_VIDEO = _PROJECT_ROOT / "Videos" / "input1.mp4"


def test_async_video_writer_and_sim_warmup(tmp_path: Path) -> None:
    """Verifies non-blocking _AsyncVideoWriter flushes valid MP4 and UnitreeG1Simulator.warmup_renderer runs cleanly."""
    sim = UnitreeG1Simulator(_SCENE_XML, render_width=320, render_height=240)
    sim.warmup_renderer()
    img = sim.render_bgr()
    assert img.shape == (240, 320, 3)

    out_mp4 = tmp_path / "async_test.mp4"
    writer = _AsyncVideoWriter(out_mp4, 30.0, (320, 240))
    for _ in range(5):
        writer.write(img)
    writer.release()
    sim.close()

    assert out_mp4.exists() and out_mp4.stat().st_size > 100
    assert writer.dropped_writes == 0


def test_perception_timing_and_left_right_in_frame_reporting() -> None:
    """Verifies PoseHandTracker stage timers and separate left/right in-frame vs out-of-frame diagnostics."""
    diag = HandTrackingDiagnostics()

    # Frame 1: Right hand cleanly in-frame & detected; Left hand outside left image border & undetected
    obs_out = PerceptionResult(
        pose_detected=True,
        pose_2d=np.full((33, 3), 0.5, dtype=np.float64),
        pose_3d=np.zeros((33, 3), dtype=np.float64),
        pose_visibility=np.full(33, 0.95, dtype=np.float64),
        left_hand=None,
        right_hand=HandObservation("right", np.full((21, 3), 0.65), np.zeros((21, 3)), 0.9, timestamp=0.0),
        occlusion_warning=False,
        timestamp=0.0,
        tracking_valid=True,
        left_hand_in_frame=False,
        right_hand_in_frame=True,
    )
    # Frame 2: Both hands in-frame, both detected
    obs_both = PerceptionResult(
        pose_detected=True,
        pose_2d=np.full((33, 3), 0.5, dtype=np.float64),
        pose_3d=np.zeros((33, 3), dtype=np.float64),
        pose_visibility=np.full(33, 0.95, dtype=np.float64),
        left_hand=HandObservation("left", np.full((21, 3), 0.35), np.zeros((21, 3)), 0.9, timestamp=0.033),
        right_hand=HandObservation("right", np.full((21, 3), 0.65), np.zeros((21, 3)), 0.9, timestamp=0.033),
        occlusion_warning=False,
        timestamp=0.033,
        tracking_valid=True,
        left_hand_in_frame=True,
        right_hand_in_frame=True,
    )
    diag.update(obs_out)
    diag.update(obs_both)
    s = diag.summary()
    assert s.left_in_frame_frames == 1
    assert s.left_out_of_frame_frames == 1
    assert s.right_in_frame_frames == 2
    assert s.right_out_of_frame_frames == 0
    assert s.left_in_frame_detection_rate == 1.0  # 100% when actually in-frame!
    assert s.left_detection_rate == 0.5  # vs 50% across all frames
    assert s.right_in_frame_detection_rate == 1.0

    # Real video frame check for timing hooks + single-RGB resize path
    cap = cv2.VideoCapture(str(_VIDEO))
    ok, frame = cap.read()
    cap.release()
    assert ok
    tracker = PoseHandTracker(_POSE_MODEL, _HAND_MODEL, enable_hands=True, hand_stride=1, async_hands=False)
    res = tracker.process(frame, 33)
    assert tracker.last_pose_infer_ms > 0.0
    assert tracker.last_hand_infer_ms > 0.0
    assert tracker.last_preprocess_ms >= 0.0
    assert isinstance(res.left_hand_in_frame, bool)
    assert isinstance(res.right_hand_in_frame, bool)
    tracker.close()


def test_ik_failure_records_classify_out_of_frame_and_unreachable_targets() -> None:
    """Verifies explicit IKFailureRecord logging for both held off-screen wrists and unreachable targets."""
    sim = UnitreeG1Simulator(_SCENE_XML)
    ret = UnitreeG1Retargeter(sim.model, mirror_robot=True)
    r_diag = RobotFeasibilityDiagnostics()

    p3 = np.zeros((33, 3), dtype=np.float64)
    p3[LEFT_HIP] = [0.11, 0.0, 0.0]
    p3[RIGHT_HIP] = [-0.11, 0.0, 0.0]
    p3[LEFT_SHOULDER] = [0.18, -0.45, 0.0]
    p3[RIGHT_SHOULDER] = [-0.18, -0.45, 0.0]
    p3[LEFT_ELBOW] = [0.24, -0.24, -0.18]
    p3[RIGHT_ELBOW] = [-0.24, -0.24, -0.18]
    p3[LEFT_WRIST] = [0.16, -0.30, -0.40]
    p3[RIGHT_WRIST] = [-0.16, -0.30, -0.40]
    p2 = np.full((33, 3), 0.5, dtype=np.float64)

    # First settle on valid pose
    vis_ok = np.full(33, 0.95, dtype=np.float64)
    for i in range(5):
        ret.retarget(PerceptionResult(True, p2, p3, vis_ok, None, None, False, timestamp=i / 30.0, tracking_valid=True))

    # Case 1: Left wrist occluded/out-of-frame (< 0.38) while elbow visible -> must hold safely & log IKFailureRecord
    vis_occ = vis_ok.copy()
    vis_occ[RIGHT_WRIST] = 0.15  # Note mirror_robot=True maps human RIGHT_WRIST to robot LEFT arm
    res_occ = ret.retarget(
        PerceptionResult(True, p2, p3, vis_occ, None, None, True, timestamp=0.25, tracking_valid=True, hand_result_age_s=0.04)
    )
    assert res_occ.feasibility is not None
    recs_occ = res_occ.feasibility.ik_failure_records
    assert len(recs_occ) >= 1
    assert isinstance(recs_occ[0], IKFailureRecord)
    assert recs_occ[0].failure_cause == "out_of_frame_or_occluded_wrist"
    assert recs_occ[0].held_previous_safe_pose is True
    assert abs(recs_occ[0].observation_age_s - 0.04) < 1e-6
    r_diag.update(res_occ)

    # Case 2: Physically unreachable target -> must log unreachable_target with reach_excess > 0
    p3_far = p3.copy()
    p3_far[LEFT_ELBOW] = [0.55, -0.25, -0.75]
    p3_far[LEFT_WRIST] = [0.85, -0.25, -1.35]
    res_far = None
    for i in range(9, 18):
        res_far = ret.retarget(
            PerceptionResult(True, p2, p3_far, vis_ok, None, None, False, timestamp=float(i) / 30.0, tracking_valid=True)
        )
    assert res_far is not None and res_far.feasibility is not None
    recs_far = res_far.feasibility.ik_failure_records
    assert res_far.feasibility.left_arm_reach_excess_m > 0.0
    assert any(r.failure_cause == "unreachable_target" for r in recs_far)
    r_diag.update(res_far)

    summary = r_diag.summary()
    assert summary.ik_failure_count >= 2
    assert "out_of_frame_or_occluded_wrist" in summary.ik_failure_cause_counts
    assert "unreachable_target" in summary.ik_failure_cause_counts
    sim.close()


def test_fast_path_fingertip_clearance_respects_bimanual_heart_non_regression() -> None:
    """Verifies the wide-wrist fast-path does not affect close bimanual heart-gesture coordination."""
    sim = UnitreeG1Simulator(_SCENE_XML)
    ret = UnitreeG1Retargeter(sim.model, mirror_robot=True)
    p3 = np.zeros((33, 3), dtype=np.float64)
    p3[LEFT_HIP] = [0.11, 0.0, 0.0]
    p3[RIGHT_HIP] = [-0.11, 0.0, 0.0]
    p3[LEFT_SHOULDER] = [0.18, -0.45, 0.0]
    p3[RIGHT_SHOULDER] = [-0.18, -0.45, 0.0]
    p3[LEFT_ELBOW] = [0.35, -0.25, -0.15]
    p3[RIGHT_ELBOW] = [-0.35, -0.25, -0.15]
    p3[LEFT_WRIST] = [0.45, -0.25, -0.35]
    p3[RIGHT_WRIST] = [-0.45, -0.25, -0.35]
    p2 = np.full((33, 3), 0.5, dtype=np.float64)
    vis = np.full(33, 0.95, dtype=np.float64)

    res_wide = ret.retarget(PerceptionResult(True, p2, p3, vis, None, None, False, timestamp=0.03, tracking_valid=True))
    assert res_wide.bimanual is not None
    assert res_wide.bimanual.bimanual_active is False
    assert res_wide.bimanual.min_interhand_finger_distance_m >= ret.MIN_FINGERTIP_CLEARANCE_M
    hm = evaluate_heart_gesture_pose(sim.model, sim.data, ret, res_wide.q_controlled)
    assert bool(hm["finger_penetration"]) is False
    sim.close()
