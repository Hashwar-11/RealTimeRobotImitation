"""Unit tests for Webcam Pipeline Performance & Hand Detection Fixes (Stages 1-4)."""

from __future__ import annotations

from pathlib import Path
from types import SimpleNamespace

import cv2
import numpy as np

from imitation.app import should_render_visuals
from imitation.dataset import ALWAYS_FINITE_NUMERIC_SIGNALS, EpisodeValidator
from imitation.metrics import TrajectoryRecorder
from imitation.perception import (
    HAND_WRIST,
    LEFT_WRIST,
    RIGHT_WRIST,
    HandObservation,
    PoseHandTracker,
    _AsyncHandWorker,
    _SynchronousHandStabilizer,
)
from imitation.retargeting import UnitreeG1Retargeter
from imitation.sim import UnitreeG1Simulator
from imitation.webcam_validation import AsyncVideoWriter


PROJECT_ROOT = Path(__file__).resolve().parents[1]
SCENE_XML = PROJECT_ROOT / "assets" / "unitree_g1" / "scene_with_revo_hands.xml"


def _make_lm_list(coords: np.ndarray, *, vis: float = 0.95) -> list[SimpleNamespace]:
    return [
        SimpleNamespace(x=float(p[0]), y=float(p[1]), z=float(p[2]), visibility=vis, presence=vis)
        for p in coords
    ]


def _make_fake_tracker(*, pose_results: list[object], hand_results: list[object], hand_stride: int = 2) -> PoseHandTracker:
    """Constructs a PoseHandTracker with deterministic stub landmarkers (no MediaPipe model load)."""
    tracker = PoseHandTracker.__new__(PoseHandTracker)
    tracker.visibility_threshold = 0.50
    tracker.enable_hands = True
    tracker.hand_stride = hand_stride
    tracker.inference_width = 256
    tracker.hand_inference_width = 384
    tracker._last_timestamp_ms = -1
    tracker._last_t_sec = None
    tracker._frame_count = 0
    tracker._hand_executor = None

    from imitation.filters import OneEuroFilter
    from imitation.perception import _SynchronousHandStabilizer

    tracker._left_stabilizer = _SynchronousHandStabilizer("left")
    tracker._right_stabilizer = _SynchronousHandStabilizer("right")
    tracker._pose_3d_filter = OneEuroFilter(min_cutoff=1.0, beta=0.35, d_cutoff=1.2)
    tracker._pose_2d_filter = OneEuroFilter(min_cutoff=1.3, beta=0.35, d_cutoff=1.2)
    tracker._last_valid_3d = None
    tracker._pose_uncertainty_m = np.full(33, 0.02, dtype=np.float64)
    tracker._bone_len_ema = {}

    pose_iter = iter(pose_results)
    hand_iter = iter(hand_results)

    class _StubPose:
        def detect_for_video(self, img: object, ts_ms: int) -> object:
            return next(pose_iter)

        def close(self) -> None:
            pass

    class _StubHand:
        def __init__(self) -> None:
            self.received_widths: list[int] = []

        def detect_for_video(self, img: object, ts_ms: int) -> object:
            self.received_widths.append(int(img.width))
            return next(hand_iter)

        def close(self) -> None:
            pass

    tracker._pose_landmarker = _StubPose()
    tracker._hand_landmarker = _StubHand()
    return tracker


def test_hand_detection_persists_when_pose_temporarily_fails() -> None:
    """HandLandmarker must still run at higher resolution and return genuine 3D landmarks when pose fails."""
    empty_pose = SimpleNamespace(pose_landmarks=[], pose_world_landmarks=[])

    pts_2d = np.full((21, 3), 0.5, dtype=np.float64)
    pts_3d = np.zeros((21, 3), dtype=np.float64)
    for k in range(1, 21):
        pts_3d[k] = np.array([0.01 * k, 0.015 * (k % 5), 0.005 * k], dtype=np.float64)

    valid_hand = SimpleNamespace(
        hand_landmarks=[_make_lm_list(pts_2d)],
        hand_world_landmarks=[_make_lm_list(pts_3d)],
        handedness=[[SimpleNamespace(category_name="Left", score=0.91)]],
    )

    tracker = _make_fake_tracker(
        pose_results=[empty_pose, empty_pose],
        hand_results=[valid_hand],
        hand_stride=2,
    )
    frame = np.zeros((480, 640, 3), dtype=np.uint8)

    # Frame 0: pose fails, hand runs at 384px and detects right hand (mirrored Left -> right)
    obs0 = tracker.process(frame, timestamp_ms=100, mirrored=True)
    assert obs0.pose_detected is False
    assert obs0.pose_3d is None
    assert obs0.right_hand is not None
    assert obs0.right_hand.is_held is False
    assert obs0.right_hand.handedness == "right"
    assert obs0.right_hand.score == 0.91
    assert np.all(np.isfinite(obs0.right_hand.landmarks_3d))
    assert obs0.left_hand is None
    assert tracker._hand_landmarker.received_widths == [384]

    # Frame 1 (stride skip): pose still absent, right hand held cleanly without crashing
    obs1 = tracker.process(frame, timestamp_ms=133, mirrored=True)
    assert obs1.pose_detected is False
    assert obs1.right_hand is not None
    assert obs1.right_hand.is_held is True
    assert np.all(np.isfinite(obs1.right_hand.landmarks_3d))
    tracker.close()


def test_left_right_hand_identity_resolution() -> None:
    """Tests pose-wrist proximity assignment vs MediaPipe handedness fallback."""
    pose_2d = np.zeros((33, 3), dtype=np.float64)
    pose_2d[LEFT_WRIST, :2] = [0.25, 0.60]
    pose_2d[RIGHT_WRIST, :2] = [0.75, 0.60]
    high_vis = np.full(33, 0.90, dtype=np.float64)
    low_vis = np.full(33, 0.15, dtype=np.float64)

    hand_near_left = np.zeros((21, 3), dtype=np.float64)
    hand_near_left[HAND_WRIST, :2] = [0.26, 0.61]
    hand_near_right = np.zeros((21, 3), dtype=np.float64)
    hand_near_right[HAND_WRIST, :2] = [0.74, 0.59]
    hand_far = np.zeros((21, 3), dtype=np.float64)
    hand_far[HAND_WRIST, :2] = [0.50, 0.10]

    # High-confidence pose wrists -> proximity wins
    assert PoseHandTracker._resolve_hand_side("right", hand_near_left, pose_2d, high_vis, mirrored=True) == "left"
    assert PoseHandTracker._resolve_hand_side("left", hand_near_right, pose_2d, high_vis, mirrored=True) == "right"

    # Low-confidence pose wrists -> fallback to MediaPipe handedness
    assert PoseHandTracker._resolve_hand_side("left", hand_near_left, pose_2d, low_vis, mirrored=True) == "right"
    assert PoseHandTracker._resolve_hand_side("left", hand_near_left, pose_2d, low_vis, mirrored=False) == "left"

    # Missing pose -> fallback to MediaPipe handedness
    assert PoseHandTracker._resolve_hand_side("right", hand_near_right, None, None, mirrored=True) == "left"
    assert PoseHandTracker._resolve_hand_side("right", hand_near_right, None, None, mirrored=False) == "right"

    # Hand far from both wrists (> 0.25) -> fallback to MediaPipe handedness
    assert PoseHandTracker._resolve_hand_side("left", hand_far, pose_2d, high_vis, mirrored=False) == "left"


def test_timestamp_monotonicity_under_duplicate_or_regressing_inputs() -> None:
    """PoseHandTracker must enforce strictly monotonic timestamps even on duplicate/out-of-order inputs."""
    empty_pose = SimpleNamespace(pose_landmarks=[], pose_world_landmarks=[])
    empty_hand = SimpleNamespace(hand_landmarks=[], hand_world_landmarks=[], handedness=[])
    tracker = _make_fake_tracker(
        pose_results=[empty_pose] * 5,
        hand_results=[empty_hand] * 5,
        hand_stride=1,
    )
    frame = np.zeros((240, 320, 3), dtype=np.uint8)
    raw_ms = [100, 100, 95, 130, 130]
    out_ts = [tracker.process(frame, timestamp_ms=m, mirrored=True).timestamp for m in raw_ms]
    assert all(out_ts[i] > out_ts[i - 1] for i in range(1, len(out_ts)))
    tracker.close()


def test_missing_landmark_masks_and_no_nan_inf_contamination(tmp_path: Path) -> None:
    """Schema v2.0 serialization must preserve NaN missing-landmark masks and keep all numeric signals finite."""
    sim = UnitreeG1Simulator(SCENE_XML, render_width=160, render_height=120)
    ret = UnitreeG1Retargeter(sim.model, ik_iterations=4, mirror_robot=True)
    joint_names = list(ret.joint_names)
    q0 = ret.neutral_controlled_q()
    sim.close()

    rec = TrajectoryRecorder(joint_names=joint_names, episode_id="ep_mask_test_01")
    for i in range(12):
        t = i * 0.033
        pose_ok = i != 4
        lh_ok = i % 2 == 0
        rh_ok = i % 3 == 0
        pose_3d = np.zeros((33, 3), dtype=np.float64) if pose_ok else None
        lh_3d = np.ones((21, 3), dtype=np.float64) * 0.05 if lh_ok else None
        rh_3d = np.ones((21, 3), dtype=np.float64) * 0.04 if rh_ok else None
        rec.append(
            timestamp=t,
            frame_index=i,
            control_timestamp=t + 0.01,
            pose_3d=pose_3d,
            pose_2d=np.zeros((33, 3), dtype=np.float64) if pose_ok else None,
            pose_conf=np.full(33, 0.9 if pose_ok else 0.0),
            pose_vis=np.full(33, 0.9 if pose_ok else 0.0),
            left_hand_pts=lh_3d,
            right_hand_pts=rh_3d,
            left_hand_score=0.88 if lh_ok else 0.0,
            right_hand_score=0.85 if rh_ok else 0.0,
            q_target=q0,
            q_actual=q0,
            ik_error_m=0.01,
            occlusion_flag=not pose_ok,
            tracking_valid=pose_ok,
        )

    rec.stop()
    ep_path = rec.save(tmp_path / "ep_mask_test_01.npz")
    val_rep = EpisodeValidator(expected_joint_names=joint_names).validate(ep_path)
    assert val_rep.is_valid is True, f"Validation errors: {val_rep.errors}"
    assert val_rep.timestamps_monotonic is True
    assert val_rep.numerical_integrity_ok is True

    d = dict(np.load(ep_path, allow_pickle=False))
    # Missing-data masks preserved accurately
    assert np.all(np.isnan(d["human_pose_3d"][4]))
    assert bool(d["sample_valid"][4]) is False
    assert np.all(np.isnan(d["left_hand_3d"][1]))
    assert float(d["hand_scores"][1, 0]) == 0.0
    assert np.all(np.isfinite(d["left_hand_3d"][0]))
    assert np.all(np.isnan(d["right_hand_3d"][1]))
    assert np.all(np.isfinite(d["right_hand_3d"][0]))

    # Zero NaN/Inf contamination across all always-finite Schema v2.0 signals
    for sig in ALWAYS_FINITE_NUMERIC_SIGNALS:
        assert np.all(np.isfinite(d[sig])), f"Non-finite values in signal '{sig}'"


def test_async_video_writer_preserves_frame_count_and_order(tmp_path: Path) -> None:
    """AsyncVideoWriter must flush every enqueued frame in exact original capture order."""
    out_mp4 = tmp_path / "async_test.mp4"
    writer = AsyncVideoWriter(out_mp4, fps=30.0)
    n_frames = 20
    for i in range(n_frames):
        # Encode monotonically increasing brightness to verify ordering after codec round-trip
        val = int(10 + i * 10)
        frame = np.full((64, 96, 3), val, dtype=np.uint8)
        writer.write(frame)
        # Mutate buffer immediately after enqueue to ensure writer copied the frame
        frame[:] = 0
    writer.close()

    assert writer.error is None
    assert writer.is_opened is True
    assert writer.enqueued_frames == n_frames
    assert writer.written_frames == n_frames
    assert out_mp4.exists()

    cap = cv2.VideoCapture(str(out_mp4))
    means: list[float] = []
    while True:
        ok, fr = cap.read()
        if not ok:
            break
        means.append(float(np.mean(fr)))
    cap.release()

    assert len(means) == n_frames
    # Encoded brightness must remain strictly increasing (preserving capture order)
    assert all(means[i] > means[i - 1] for i in range(1, len(means)))


def test_headless_rendering_behavior() -> None:
    """Headless capture without video output must skip rendering while keeping MuJoCo state updates active."""
    assert should_render_visuals(headless=True, output_video=None) is False
    assert should_render_visuals(headless=True, output_video=Path("out.mp4")) is True
    assert should_render_visuals(headless=False, output_video=None) is True
    assert should_render_visuals(headless=False, output_video=Path("out.mp4")) is True

    sim = UnitreeG1Simulator(SCENE_XML, render_width=160, render_height=120)
    ret = UnitreeG1Retargeter(sim.model, ik_iterations=4, mirror_robot=True)
    q0 = ret.neutral_controlled_q()
    sim.apply_controlled_joints(ret.qpos_indices, q0)
    q_cur, q_dot_cur = sim.get_controlled_state(ret.qpos_indices)
    assert sim._renderer is None  # Offscreen EGL renderer never created in headless capture
    assert np.all(np.isfinite(q_cur))
    assert np.all(np.isfinite(q_dot_cur))
    sim.close()


def test_stabilizer_survives_temporary_wrist_occlusion_and_recovers() -> None:
    """Regression test: low pose wrist_vis (< 0.45) must not wipe out a fresh hand detection, and recovery must restore fresh state."""
    stab = _SynchronousHandStabilizer("right")
    pts_2d = np.full((21, 3), 0.50, dtype=np.float64)
    pts_3d = np.zeros((21, 3), dtype=np.float64)
    for k in range(1, 21):
        pts_3d[k] = np.array([0.008 * k, 0.01 * (k % 5), 0.004 * k], dtype=np.float64)

    fresh = HandObservation(
        handedness="right",
        landmarks_2d=pts_2d.copy(),
        landmarks_3d=pts_3d.copy(),
        score=0.92,
        timestamp=1.00,
    )
    obs0 = stab.update_observed(fresh, t_sec=1.00)
    assert obs0.is_held is False
    assert obs0.handedness == "right"

    # Temporary pose wrist occlusion (wrist_vis=0.10) with noisy pose_2d wrist far away
    noisy_pose_2d = np.zeros((33, 3), dtype=np.float64)
    noisy_pose_2d[RIGHT_WRIST, :2] = [0.99, 0.99]
    held = stab.hold_current(noisy_pose_2d, t_sec=1.067, wrist_vis=0.10, active_miss=False)
    assert held is not None
    assert held.is_held is True  # Never misreported as freshly detected
    assert held.handedness == "right"
    assert held.score < obs0.score
    assert np.allclose(held.landmarks_2d[HAND_WRIST, :2], [0.50, 0.50])  # Did not jump to noisy wrist

    # Tracking recovery on next fresh detection
    recovered_in = HandObservation(
        handedness="right",
        landmarks_2d=pts_2d + 0.01,
        landmarks_3d=pts_3d,
        score=0.95,
        timestamp=1.133,
    )
    obs_rec = stab.update_observed(recovered_in, t_sec=1.133)
    assert obs_rec.is_held is False
    assert obs_rec.score == 0.95
    assert stab._missing_count == 0


def test_stabilizer_expires_stale_landmarks_by_age_and_frame_count() -> None:
    """Stabilizer must expire held landmarks after MAX_HOLD_AGE_S or MAX_HOLD_FRAMES to prevent indefinite reuse."""
    stab = _SynchronousHandStabilizer("left")
    pts_2d = np.full((21, 3), 0.4, dtype=np.float64)
    pts_3d = np.zeros((21, 3), dtype=np.float64)
    fresh = HandObservation(handedness="left", landmarks_2d=pts_2d, landmarks_3d=pts_3d, score=0.88, timestamp=2.0)
    stab.update_observed(fresh, t_sec=2.0)

    # Exceed MAX_HOLD_AGE_S (0.35s) -> must reset and return None
    expired_by_age = stab.hold_current(None, t_sec=2.50, wrist_vis=1.0)
    assert expired_by_age is None
    assert stab._pos_3d is None

    # Exceed MAX_HOLD_FRAMES (6) -> must reset and return None
    stab.update_observed(fresh, t_sec=3.0)
    last_held = None
    for k in range(1, 8):
        last_held = stab.hold_current(None, t_sec=3.0 + k * 0.03, wrist_vis=1.0, active_miss=False)
    assert last_held is None
    assert stab._pos_3d is None

    # Low-confidence detection (< MIN_HOLD_CONFIDENCE=0.40) must not be held
    low_conf = HandObservation(handedness="left", landmarks_2d=pts_2d, landmarks_3d=pts_3d, score=0.30, timestamp=4.0)
    stab.update_observed(low_conf, t_sec=4.0)
    assert stab.hold_current(None, t_sec=4.03, wrist_vis=1.0) is None


def test_async_hand_worker_ordering_staleness_and_shutdown() -> None:
    """AsyncHandWorker must enforce monotonic ordering, reject stale results, and shut down cleanly."""
    import time

    seen_ts: list[int] = []

    class _StubHandLM:
        def detect_for_video(self, mp_img: object, ts_ms: int) -> object:
            seen_ts.append(ts_ms)
            return SimpleNamespace(hand_landmarks=[], hand_world_landmarks=[], handedness=[], tag_ts=ts_ms)

    worker = _AsyncHandWorker(_StubHandLM(), max_result_age_s=0.20)
    rgb = np.zeros((64, 64, 3), dtype=np.uint8)

    worker.submit(rgb, 1000)
    # Out-of-order / duplicate timestamp must be ignored
    worker.submit(rgb, 900)
    worker.submit(rgb, 1000)

    # Wait briefly for worker to process ts=1000
    deadline = time.perf_counter() + 2.0
    res = None
    res_t = None
    while time.perf_counter() < deadline:
        res, res_t = worker.poll_latest(current_t_sec=1.05)
        if res is not None:
            break
        time.sleep(0.01)

    assert res is not None
    assert res_t == 1.0
    assert seen_ts == [1000]
    # Polling again without a new frame must return (None, None) (never double-consume as fresh)
    assert worker.poll_latest(current_t_sec=1.06) == (None, None)

    # Submit ts=2000, wait for completion, then poll at t=2.50 (> max_result_age_s=0.20) -> rejected as stale
    worker.submit(rgb, 2000)
    deadline = time.perf_counter() + 2.0
    while time.perf_counter() < deadline and 2000 not in seen_ts:
        time.sleep(0.01)
    time.sleep(0.02)
    assert worker.poll_latest(current_t_sec=2.50) == (None, None)

    worker.close()
    assert worker.error is None
    assert not worker._thread.is_alive()

