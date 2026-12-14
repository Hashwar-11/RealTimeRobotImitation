"""Comprehensive synthetic & real-video tests for Robust Hand Tracking (Part A),
Robot-Feasible Retargeting (Part B), and Separated Diagnostics (Part C).

Covers all 10 required edge-case scenarios plus real MediaPipe video perception validation:
  1. Hands approaching each other.
  2. Hands partially overlapping (with raw handedness flip & palm/finger spikes).
  3. Hands completely occluding one another (no fabricated landmarks, bounded hold).
  4. Hands separating after occlusion (smooth recovery & recovery time).
  5. Temporary wrist landmark loss.
  6. Ambiguous left/right identity (explicit detection, never forced).
  7. Human arm poses beyond robot reach.
  8. Human wrist orientations outside robot limits.
  9. Impossible finger configurations (hyper-extension, splay, uncoupled DIP).
 10. Smooth adaptation to a reachable alternative (with hand-to-hand collision & SafetySupervisor).
 11. Real video perception & feasibility diagnostics on `Videos/input1.mp4`.
"""

from __future__ import annotations

from pathlib import Path
from types import SimpleNamespace

import cv2
import numpy as np
import pytest

from imitation.filters import OneEuroFilter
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
    _HandIdentityTracker,
    _SynchronousHandStabilizer,
    compute_palm_basis_3d,
)
from imitation.retargeting import UnitreeG1Retargeter
from imitation.robust_diagnostics import HandTrackingDiagnostics, RobotFeasibilityDiagnostics
from imitation.sim import UnitreeG1Simulator
from imitation.trajectory import AdaptiveTrajectoryGenerator


PROJECT_ROOT = Path(__file__).resolve().parents[1]
SCENE_XML = PROJECT_ROOT / "assets" / "unitree_g1" / "scene_with_revo_hands.xml"
POSE_MODEL = PROJECT_ROOT / "assets" / "models" / "pose_landmarker_lite.task"
HAND_MODEL = PROJECT_ROOT / "assets" / "models" / "hand_landmarker.task"
SAMPLE_VIDEO = PROJECT_ROOT / "Videos" / "input1.mp4"


def _make_lm_list(coords: np.ndarray, *, vis: float = 0.95) -> list[SimpleNamespace]:
    return [
        SimpleNamespace(x=float(p[0]), y=float(p[1]), z=float(p[2]), visibility=vis, presence=vis)
        for p in coords
    ]


def _make_realistic_hand_3d(
    *,
    side: str = "left",
    curl: float = 0.15,
    palm_flip: bool = False,
    hyper_extend: bool = False,
    extreme_splay: bool = False,
    uncoupled_dip: bool = False,
    collapsed: bool = False,
) -> np.ndarray:
    """Builds an anatomically plausible 21-landmark 3D hand in wrist-centered meters."""
    pts = np.zeros((21, 3), dtype=np.float64)
    if collapsed:
        pts[:] = np.random.default_rng(0).normal(0.0, 0.002, size=(21, 3))
        pts[HAND_WRIST] = 0.0
        return pts

    s = 1.0 if side == "left" else -1.0
    # Palm MCPs: +y forward (away from wrist), +x lateral (index -> pinky), +z palm normal
    mcp_x = {"index": 0.035 * s, "middle": 0.012 * s, "ring": -0.012 * s, "pinky": -0.035 * s}
    chains = [
        ("index", INDEX_MCP, INDEX_PIP, INDEX_DIP, INDEX_TIP, 0.085),
        ("middle", MIDDLE_MCP, MIDDLE_PIP, MIDDLE_DIP, MIDDLE_TIP, 0.090),
        ("ring", RING_MCP, RING_PIP, RING_DIP, RING_TIP, 0.085),
        ("pinky", PINKY_MCP, PINKY_PIP, PINKY_DIP, PINKY_TIP, 0.075),
    ]
    splay_angles = {"index": 0.65 * s, "middle": 0.10 * s, "ring": -0.25 * s, "pinky": -0.75 * s}

    # Thumb
    pts[THUMB_CMC] = np.array([0.030 * s, 0.025, 0.005])
    pts[THUMB_MCP] = np.array([0.048 * s, 0.048, 0.010])
    pts[THUMB_IP] = np.array([0.055 * s, 0.068, 0.015 + 0.02 * curl])
    pts[THUMB_TIP] = np.array([0.052 * s, 0.082 - 0.02 * curl, 0.022 + 0.03 * curl])

    bend_sign = -1.0 if hyper_extend else 1.0
    for name, mcp, pip, dip, tip, palm_l in chains:
        pts[mcp] = np.array([mcp_x[name], palm_l, 0.0])
        splay = splay_angles[name] if extreme_splay else 0.0
        dir_prox = np.array([np.sin(splay), np.cos(splay), 0.0], dtype=np.float64)

        if hyper_extend:
            # Bend dorsally (negative z, opposite palm normal for left hand; positive z for right)
            a1 = 0.75
            p_vec = np.array([0.0, np.cos(a1), -s * np.sin(a1)]) * 0.035
            pts[pip] = pts[mcp] + p_vec
            pts[dip] = pts[pip] + np.array([0.0, np.cos(a1 + 0.3), -s * np.sin(a1 + 0.3)]) * 0.025
            pts[tip] = pts[dip] + np.array([0.0, np.cos(a1 + 0.4), -s * np.sin(a1 + 0.4)]) * 0.020
        elif uncoupled_dip:
            pts[pip] = pts[mcp] + dir_prox * 0.035
            pts[dip] = pts[pip] + dir_prox * 0.025
            # Bend DIP sharply by 1.2 rad while PIP is straight
            pts[tip] = pts[dip] + np.array([0.0, 0.020 * np.cos(1.2), 0.020 * s * np.sin(1.2)])
        else:
            a1 = curl * 1.15 * bend_sign
            a2 = curl * 1.35 * bend_sign
            pts[pip] = pts[mcp] + np.array([dir_prox[0] * 0.035, dir_prox[1] * 0.035 * np.cos(a1), 0.035 * s * np.sin(a1)])
            pts[dip] = pts[pip] + np.array([dir_prox[0] * 0.025, dir_prox[1] * 0.025 * np.cos(a2), 0.025 * s * np.sin(a2)])
            pts[tip] = pts[dip] + np.array([dir_prox[0] * 0.020, dir_prox[1] * 0.020 * np.cos(a2 + 0.2), 0.020 * s * np.sin(a2 + 0.2)])

    if palm_flip:
        # 180-degree flip around wrist-to-middle axis (inverts palm normal & lateral axis)
        pts[:, 0] = -pts[:, 0]
        pts[:, 2] = -pts[:, 2]
    return pts


def _make_hand_2d(wrist_xy: tuple[float, float], size: float = 0.08) -> np.ndarray:
    pts = np.zeros((21, 3), dtype=np.float64)
    wx, wy = wrist_xy
    pts[HAND_WRIST, :2] = [wx, wy]
    for k in range(1, 21):
        ang = (k / 20.0) * np.pi - 0.5 * np.pi
        rad = size * (0.35 + 0.65 * ((k % 4) / 3.0))
        pts[k, 0] = wx + rad * np.sin(ang)
        pts[k, 1] = wy - rad * np.cos(ang)
    return pts


def _make_pose_2d_3d(
    l_wrist_xy: tuple[float, float] = (0.30, 0.55),
    r_wrist_xy: tuple[float, float] = (0.70, 0.55),
    *,
    l_el_offset: list[float] | None = None,
    l_wr_offset: list[float] | None = None,
    r_el_offset: list[float] | None = None,
    r_wr_offset: list[float] | None = None,
    l_wrist_vis: float = 0.95,
    r_wrist_vis: float = 0.95,
    wrist_pitch_rad: float = 0.0,
    wrist_roll_rad: float = 0.0,
) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    pose_2d = np.full((33, 3), 0.5, dtype=np.float64)
    pose_2d[LEFT_SHOULDER, :2] = [0.38, 0.35]
    pose_2d[RIGHT_SHOULDER, :2] = [0.62, 0.35]
    pose_2d[LEFT_ELBOW, :2] = [0.34, 0.48]
    pose_2d[RIGHT_ELBOW, :2] = [0.66, 0.48]
    pose_2d[LEFT_WRIST, :2] = list(l_wrist_xy)
    pose_2d[RIGHT_WRIST, :2] = list(r_wrist_xy)

    pose_3d = np.zeros((33, 3), dtype=np.float64)
    pose_3d[LEFT_HIP] = [0.10, 0.0, 0.0]
    pose_3d[RIGHT_HIP] = [-0.10, 0.0, 0.0]
    pose_3d[LEFT_SHOULDER] = [0.18, -0.45, 0.0]
    pose_3d[RIGHT_SHOULDER] = [-0.18, -0.45, 0.0]

    l_el_off = np.array(l_el_offset if l_el_offset is not None else [0.05, 0.14, -0.22], dtype=np.float64)
    l_wr_off = np.array(l_wr_offset if l_wr_offset is not None else [0.0, -0.04, -0.24], dtype=np.float64)
    r_el_off = np.array(r_el_offset if r_el_offset is not None else [-0.05, 0.14, -0.22], dtype=np.float64)
    r_wr_off = np.array(r_wr_offset if r_wr_offset is not None else [0.0, -0.04, -0.24], dtype=np.float64)

    pose_3d[LEFT_ELBOW] = pose_3d[LEFT_SHOULDER] + l_el_off
    pose_3d[LEFT_WRIST] = pose_3d[LEFT_ELBOW] + l_wr_off
    pose_3d[RIGHT_ELBOW] = pose_3d[RIGHT_SHOULDER] + r_el_off
    pose_3d[RIGHT_WRIST] = pose_3d[RIGHT_ELBOW] + r_wr_off

    # Build hand index/pinky in pose_3d with optional extreme wrist pitch/roll
    def _set_pose_hand(wr_i: int, el_i: int, idx_i: int, pnk_i: int, side_sign: float) -> None:
        fa = pose_3d[wr_i] - pose_3d[el_i]
        fa_u = fa / max(float(np.linalg.norm(fa)), 1e-6)
        up = np.array([0.0, -1.0, 0.0], dtype=np.float64)
        lat = np.cross(up, fa_u)
        lat = lat / max(float(np.linalg.norm(lat)), 1e-6)
        up_o = np.cross(fa_u, lat)
        # Rotate hand forward by wrist_pitch_rad around lat
        h_fwd = np.cos(wrist_pitch_rad) * fa_u - np.sin(wrist_pitch_rad) * up_o
        # Rotate lateral vector by wrist_roll_rad around h_fwd
        h_lat = np.cos(wrist_roll_rad) * (side_sign * lat) + np.sin(wrist_roll_rad) * up_o
        pose_3d[idx_i] = pose_3d[wr_i] + 0.08 * h_fwd + 0.03 * h_lat
        pose_3d[pnk_i] = pose_3d[wr_i] + 0.08 * h_fwd - 0.03 * h_lat

    _set_pose_hand(LEFT_WRIST, LEFT_ELBOW, LEFT_INDEX, LEFT_PINKY, 1.0)
    _set_pose_hand(RIGHT_WRIST, RIGHT_ELBOW, RIGHT_INDEX, RIGHT_PINKY, -1.0)

    vis = np.full(33, 0.95, dtype=np.float64)
    vis[LEFT_WRIST] = l_wrist_vis
    vis[RIGHT_WRIST] = r_wrist_vis
    return pose_2d, pose_3d, vis


def _make_stub_tracker(pose_results: list[object], hand_results: list[object], hand_stride: int = 1) -> PoseHandTracker:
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
    tracker._async_hand_worker = None
    tracker._left_stabilizer = _SynchronousHandStabilizer("left")
    tracker._right_stabilizer = _SynchronousHandStabilizer("right")
    tracker._identity_tracker = _HandIdentityTracker()
    tracker._pose_3d_filter = OneEuroFilter(min_cutoff=1.0, beta=0.35, d_cutoff=1.2)
    tracker._pose_2d_filter = OneEuroFilter(min_cutoff=1.3, beta=0.35, d_cutoff=1.2)
    tracker._last_valid_3d = None
    tracker._pose_uncertainty_m = np.full(33, 0.02, dtype=np.float64)
    tracker._bone_len_ema = {}

    p_iter = iter(pose_results)
    h_iter = iter(hand_results)

    class _StubPose:
        def detect_for_video(self, img: object, ts_ms: int) -> object:
            return next(p_iter)

        def close(self) -> None:
            pass

    class _StubHand:
        def detect_for_video(self, img: object, ts_ms: int) -> object:
            return next(h_iter)

        def close(self) -> None:
            pass

    tracker._pose_landmarker = _StubPose()
    tracker._hand_landmarker = _StubHand()
    return tracker


def _make_pose_res(pose_2d: np.ndarray, pose_3d: np.ndarray, vis: np.ndarray) -> SimpleNamespace:
    lm2 = [
        SimpleNamespace(x=float(p[0]), y=float(p[1]), z=float(p[2]), visibility=float(v), presence=float(v))
        for p, v in zip(pose_2d, vis)
    ]
    lm3 = [
        SimpleNamespace(x=float(p[0]), y=float(p[1]), z=float(p[2]), visibility=float(v), presence=float(v))
        for p, v in zip(pose_3d, vis)
    ]
    return SimpleNamespace(pose_landmarks=[lm2], pose_world_landmarks=[lm3])


def _make_hand_res(entries: list[tuple[np.ndarray, np.ndarray, str, float]]) -> SimpleNamespace:
    return SimpleNamespace(
        hand_landmarks=[_make_lm_list(p2) for p2, _, _, _ in entries],
        hand_world_landmarks=[_make_lm_list(p3) for _, p3, _, _ in entries],
        handedness=[[SimpleNamespace(category_name=lbl, score=sc)] for _, _, lbl, sc in entries],
    )


# ---------------------------------------------------------------------------
# Part A Tests (Scenarios 1 - 6)
# ---------------------------------------------------------------------------


def test_1_hands_approaching_each_other_preserves_identity() -> None:
    """Scenario 1: Two hands approaching each other maintain persistent L/R identity with zero swaps."""
    n = 12
    pose_results = []
    hand_results = []
    lh_3d = _make_realistic_hand_3d(side="left", curl=0.2)
    rh_3d = _make_realistic_hand_3d(side="right", curl=0.2)
    for i in range(n):
        frac = i / (n - 1)
        lx = 0.25 + 0.18 * frac  # 0.25 -> 0.43
        rx = 0.75 - 0.18 * frac  # 0.75 -> 0.57
        p2, p3, vis = _make_pose_2d_3d((lx, 0.55), (rx, 0.55))
        pose_results.append(_make_pose_res(p2, p3, vis))
        # In mirrored=True, MediaPipe "Right" -> anatomical left, "Left" -> anatomical right
        hand_results.append(
            _make_hand_res([
                (_make_hand_2d((lx, 0.55)), lh_3d, "Right", 0.92),
                (_make_hand_2d((rx, 0.55)), rh_3d, "Left", 0.92),
            ])
        )

    tracker = _make_stub_tracker(pose_results, hand_results, hand_stride=1)
    diag = HandTrackingDiagnostics()
    frame = np.zeros((240, 320, 3), dtype=np.uint8)
    for i in range(n):
        obs = tracker.process(frame, timestamp_ms=100 + i * 33, mirrored=True)
        diag.update(obs)
        assert obs.left_hand is not None and obs.right_hand is not None
        assert obs.left_hand.is_fresh and obs.right_hand.is_fresh
        assert obs.left_hand.landmarks_2d[HAND_WRIST, 0] < obs.right_hand.landmarks_2d[HAND_WRIST, 0]
        assert np.all(obs.left_hand.landmark_valid_mask)
        assert np.all(obs.right_hand.landmark_valid_mask)

    summary = diag.summary()
    assert summary.left_right_identity_switches == 0
    assert summary.hand_detection_loss_frames == 0
    assert summary.mean_landmark_confidence > 0.75


def test_2_hands_partially_overlapping_prevents_flip_and_swap() -> None:
    """Scenario 2: Partial overlap with MediaPipe label flip + palm flip + finger spike stays stable."""
    pose_results = []
    hand_results = []
    lh_clean = _make_realistic_hand_3d(side="left", curl=0.25)
    rh_clean = _make_realistic_hand_3d(side="right", curl=0.25)
    lh_flipped = _make_realistic_hand_3d(side="left", curl=0.25, palm_flip=True)

    # 4 clean warm-up frames, then 4 overlapping frames with flipped MediaPipe labels & palm flip
    xs = [
        (0.30, 0.70, False),
        (0.35, 0.65, False),
        (0.40, 0.60, False),
        (0.44, 0.56, False),
        (0.47, 0.53, True),
        (0.48, 0.52, True),
        (0.48, 0.52, True),
        (0.47, 0.53, True),
    ]
    for lx, rx, is_ov in xs:
        p2, p3, vis = _make_pose_2d_3d((lx, 0.55), (rx, 0.55))
        pose_results.append(_make_pose_res(p2, p3, vis))
        if not is_ov:
            hand_results.append(
                _make_hand_res([
                    (_make_hand_2d((lx, 0.55)), lh_clean, "Right", 0.90),
                    (_make_hand_2d((rx, 0.55)), rh_clean, "Left", 0.90),
                ])
            )
        else:
            # MediaPipe erroneously swaps raw labels ("Left" on left hand, "Right" on right hand)
            # AND flips the left hand palm 180 degrees!
            hand_results.append(
                _make_hand_res([
                    (_make_hand_2d((lx, 0.55)), lh_flipped, "Left", 0.72),
                    (_make_hand_2d((rx, 0.55)), rh_clean, "Right", 0.72),
                ])
            )

    tracker = _make_stub_tracker(pose_results, hand_results, hand_stride=1)
    diag = HandTrackingDiagnostics()
    frame = np.zeros((240, 320, 3), dtype=np.uint8)
    prev_l_basis = None
    overlap_seen = False

    for i in range(len(xs)):
        obs = tracker.process(frame, timestamp_ms=100 + i * 33, mirrored=True)
        diag.update(obs)
        if xs[i][2]:
            overlap_seen = overlap_seen or obs.hands_overlapping
            assert obs.left_hand is not None and obs.right_hand is not None
            # Temporal tracker must keep left on the left despite MediaPipe label flip!
            assert obs.left_hand.landmarks_2d[HAND_WRIST, 0] < obs.right_hand.landmarks_2d[HAND_WRIST, 0]
            # Confidence must be discounted during overlap
            assert float(np.mean(obs.left_hand.landmark_confidence)) < 0.75
            # Stabilized palm basis must NOT undergo a 180-deg flip
            cur_basis, _ = compute_palm_basis_3d(obs.left_hand.landmarks_3d, "left")
            if prev_l_basis is not None and cur_basis is not None:
                cos_ang = float(np.clip(0.5 * (np.trace(prev_l_basis.T @ cur_basis) - 1.0), -1.0, 1.0))
                assert float(np.arccos(cos_ang)) < 1.2
        elif obs.left_hand is not None:
            prev_l_basis = obs.left_hand.palm_basis

    assert overlap_seen is True
    assert diag.summary().overlap_frames >= 3


def test_3_hands_completely_occluding_bounded_hold_and_no_fabrication() -> None:
    """Scenario 3: Complete occlusion never fabricates fresh landmarks and never holds indefinitely."""
    lh_clean = _make_realistic_hand_3d(side="left", curl=0.3)
    rh_clean = _make_realistic_hand_3d(side="right", curl=0.3)

    pose_results = []
    hand_results = []
    # 3 clean frames -> 12 complete-occlusion frames (0 hand detections)
    for i in range(15):
        p2, p3, vis = _make_pose_2d_3d((0.49, 0.55), (0.51, 0.55))
        pose_results.append(_make_pose_res(p2, p3, vis))
        if i < 3:
            hand_results.append(
                _make_hand_res([
                    (_make_hand_2d((0.35, 0.55)), lh_clean, "Right", 0.90),
                    (_make_hand_2d((0.65, 0.55)), rh_clean, "Left", 0.90),
                ])
            )
        else:
            hand_results.append(_make_hand_res([]))

    tracker = _make_stub_tracker(pose_results, hand_results, hand_stride=1)
    frame = np.zeros((240, 320, 3), dtype=np.uint8)
    expired_left = False
    expired_right = False

    for i in range(15):
        obs = tracker.process(frame, timestamp_ms=100 + i * 33, mirrored=True)
        if i >= 3:
            # Must NEVER report stale held landmarks as fresh
            if obs.left_hand is not None:
                assert obs.left_hand.is_held is True
                assert obs.left_hand.is_fresh is False
            else:
                expired_left = True
            if obs.right_hand is not None:
                assert obs.right_hand.is_held is True
                assert obs.right_hand.is_fresh is False
            else:
                expired_right = True

    # Must expire cleanly within bounded hold window (never held indefinitely)
    assert expired_left is True
    assert expired_right is True


def test_4_hands_separating_after_occlusion_smooth_recovery() -> None:
    """Scenario 4: Separating after occlusion triggers smooth recovery ramp and reports recovery time."""
    lh_open = _make_realistic_hand_3d(side="left", curl=0.10)
    lh_closed = _make_realistic_hand_3d(side="left", curl=0.85)
    rh_open = _make_realistic_hand_3d(side="right", curl=0.10)

    pose_results = []
    hand_results = []
    # 3 clean -> 2 occluded/missing -> 6 separated clean frames with new pose
    for i in range(11):
        if i < 3:
            p2, p3, vis = _make_pose_2d_3d((0.35, 0.55), (0.65, 0.55))
            hand_results.append(
                _make_hand_res([
                    (_make_hand_2d((0.35, 0.55)), lh_open, "Right", 0.92),
                    (_make_hand_2d((0.65, 0.55)), rh_open, "Left", 0.92),
                ])
            )
        elif i < 5:
            p2, p3, vis = _make_pose_2d_3d((0.49, 0.55), (0.51, 0.55))
            hand_results.append(_make_hand_res([]))
        else:
            p2, p3, vis = _make_pose_2d_3d((0.30, 0.55), (0.70, 0.55))
            hand_results.append(
                _make_hand_res([
                    (_make_hand_2d((0.30, 0.55)), lh_closed, "Right", 0.93),
                    (_make_hand_2d((0.70, 0.55)), rh_open, "Left", 0.93),
                ])
            )
        pose_results.append(_make_pose_res(p2, p3, vis))

    tracker = _make_stub_tracker(pose_results, hand_results, hand_stride=1)
    diag = HandTrackingDiagnostics()
    frame = np.zeros((240, 320, 3), dtype=np.uint8)
    prev_l_3d = None
    first_recovery_step = None
    raw_jump = float(np.mean(np.linalg.norm(lh_closed - lh_open, axis=-1)))

    for i in range(11):
        obs = tracker.process(frame, timestamp_ms=100 + i * 33, mirrored=True)
        diag.update(obs)
        if i == 5:
            assert obs.left_hand is not None and obs.left_hand.is_fresh is True
            assert obs.left_hand_recovery_time_s > 0.0
            if prev_l_3d is not None:
                first_recovery_step = float(np.mean(np.linalg.norm(obs.left_hand.landmarks_3d - prev_l_3d, axis=-1)))
        if obs.left_hand is not None:
            prev_l_3d = obs.left_hand.landmarks_3d.copy()

    # Smooth recovery ramp must damp the initial re-acquisition jump compared to raw step
    assert first_recovery_step is not None
    assert first_recovery_step < raw_jump * 0.65
    assert diag.summary().occlusion_recovery_events >= 1
    assert diag.summary().mean_recovery_time_after_occlusion_s > 0.0


def test_5_temporary_wrist_landmark_loss_remains_stable() -> None:
    """Scenario 5: Temporary pose wrist landmark loss keeps hand tracking alive and finite."""
    lh = _make_realistic_hand_3d(side="left", curl=0.35)
    rh = _make_realistic_hand_3d(side="right", curl=0.35)
    pose_results = []
    hand_results = []
    for i in range(8):
        l_vis = 0.05 if 2 <= i <= 4 else 0.95
        p2, p3, vis = _make_pose_2d_3d((0.32, 0.55), (0.68, 0.55), l_wrist_vis=l_vis)
        pose_results.append(_make_pose_res(p2, p3, vis))
        hand_results.append(
            _make_hand_res([
                (_make_hand_2d((0.32, 0.55)), lh, "Right", 0.90),
                (_make_hand_2d((0.68, 0.55)), rh, "Left", 0.90),
            ])
        )

    tracker = _make_stub_tracker(pose_results, hand_results, hand_stride=1)
    frame = np.zeros((240, 320, 3), dtype=np.uint8)
    for i in range(8):
        obs = tracker.process(frame, timestamp_ms=100 + i * 33, mirrored=True)
        assert obs.left_hand is not None
        assert obs.left_hand.is_fresh is True
        assert obs.left_hand.handedness == "left"
        assert np.all(np.isfinite(obs.left_hand.landmarks_3d))


def test_6_ambiguous_left_right_identity_explicitly_detected_not_forced() -> None:
    """Scenario 6: Ambiguous left/right evidence is explicitly flagged and NOT forced."""
    empty_pose = SimpleNamespace(pose_landmarks=[], pose_world_landmarks=[])
    hand_3d = _make_realistic_hand_3d(side="left", curl=0.2)

    # Case A: Single hand with low handedness score (0.51) and no pose/track context
    ambig_single = _make_hand_res([(_make_hand_2d((0.50, 0.50)), hand_3d, "Left", 0.51)])
    # Case B: Two completely overlapping hands at identical position with identical raw label and no prior tracks
    ambig_pair = _make_hand_res([
        (_make_hand_2d((0.50, 0.50)), hand_3d, "Left", 0.65),
        (_make_hand_2d((0.50, 0.50)), hand_3d, "Left", 0.65),
    ])

    tracker_a = _make_stub_tracker([empty_pose], [ambig_single], hand_stride=1)
    frame = np.zeros((240, 320, 3), dtype=np.uint8)
    obs_a = tracker_a.process(frame, timestamp_ms=100, mirrored=True)
    assert obs_a.hand_identity_ambiguous is True
    assert obs_a.ambiguous_hand_count == 1
    assert obs_a.left_hand is None and obs_a.right_hand is None  # Never forced!

    tracker_b = _make_stub_tracker([empty_pose], [ambig_pair], hand_stride=1)
    obs_b = tracker_b.process(frame, timestamp_ms=100, mirrored=True)
    assert obs_b.hand_identity_ambiguous is True
    assert obs_b.ambiguous_hand_count == 2
    assert obs_b.left_hand is None and obs_b.right_hand is None  # Never forced!


# ---------------------------------------------------------------------------
# Part B Tests (Scenarios 7 - 10)
# ---------------------------------------------------------------------------


def test_7_human_arm_pose_beyond_robot_reach_reports_residual_and_adapts() -> None:
    """Scenario 7: Arm poses beyond robot reach are detected, adapted to reachable boundary, and report residual."""
    sim = UnitreeG1Simulator(SCENE_XML, render_width=160, render_height=120)
    ret = UnitreeG1Retargeter(sim.model, ik_iterations=16, mirror_robot=True)
    diag = RobotFeasibilityDiagnostics()

    # Extreme behind-the-back + over-extended arm target (unreachable on Unitree G1)
    _, pose_3d, vis = _make_pose_2d_3d(
        l_el_offset=[-0.15, 0.02, 0.35],
        l_wr_offset=[-0.25, 0.02, 0.55],  # > 0.90m behind back!
        r_el_offset=[-0.05, 0.14, -0.22],
        r_wr_offset=[0.0, -0.04, -0.24],
    )
    obs = PerceptionResult(
        pose_detected=True,
        pose_2d=np.full((33, 3), 0.5),
        pose_3d=pose_3d,
        pose_visibility=vis,
        left_hand=None,
        right_hand=None,
        occlusion_warning=False,
        timestamp=0.1,
        tracking_valid=True,
    )
    res = ret.retarget(obs)
    diag.update(res)
    sim.close()

    assert res.feasibility is not None
    assert res.feasibility.pose_achievable is False
    assert res.feasibility.left_arm_reachable is False
    assert res.feasibility.left_arm_reach_excess_m > 0.05
    assert res.feasibility.left_arm_residual_m > 0.05
    assert "left_arm_unreachable" in res.feasibility.reasons
    assert np.all(res.q_controlled >= ret.lower_limits - 1e-6)
    assert np.all(res.q_controlled <= ret.upper_limits + 1e-6)
    assert diag.summary().unreachable_target_frames == 1


def test_8_human_wrist_orientations_outside_robot_limits_not_silently_clipped() -> None:
    """Scenario 8: Extreme human wrist orientation outside robot limits is explicitly reported with adaptation error."""
    sim = UnitreeG1Simulator(SCENE_XML, render_width=160, render_height=120)
    ret = UnitreeG1Retargeter(sim.model, ik_iterations=14, mirror_robot=True)

    # Extreme 135-deg wrist flexion (2.35 rad > G1 wrist_pitch limit 1.614 rad)
    _, pose_3d, vis = _make_pose_2d_3d(wrist_pitch_rad=2.35, wrist_roll_rad=2.40)
    obs = PerceptionResult(
        pose_detected=True,
        pose_2d=np.full((33, 3), 0.5),
        pose_3d=pose_3d,
        pose_visibility=vis,
        left_hand=None,
        right_hand=None,
        occlusion_warning=False,
        timestamp=0.1,
        tracking_valid=True,
    )
    res = ret.retarget(obs)
    sim.close()

    assert res.feasibility is not None
    assert res.feasibility.pose_achievable is False
    assert res.feasibility.left_wrist_within_limits is False
    assert res.feasibility.left_wrist_adaptation_rad > 0.2
    assert any("wrist" in j for j in res.feasibility.joint_limit_violations)
    assert np.all(res.q_controlled >= ret.lower_limits - 1e-6)
    assert np.all(res.q_controlled <= ret.upper_limits + 1e-6)


def test_9_impossible_finger_configurations_detected_and_adapted() -> None:
    """Scenario 9: Hyper-extension, excessive finger splay, and uncoupled DIP are detected as infeasible on Revo."""
    sim = UnitreeG1Simulator(SCENE_XML, render_width=160, render_height=120)
    ret = UnitreeG1Retargeter(sim.model, ik_iterations=12, mirror_robot=True)
    _, pose_3d, vis = _make_pose_2d_3d()

    for label, kwargs, expected_reason in [
        ("hyper_extend", {"hyper_extend": True}, "left_hand_finger_hyperextension"),
        ("extreme_splay", {"extreme_splay": True}, "left_hand_excessive_finger_splay"),
        ("uncoupled_dip", {"uncoupled_dip": True}, "left_hand_uncoupled_dip_flexion"),
    ]:
        ret.reset()
        bad_hand = HandObservation(
            handedness="left",
            landmarks_2d=_make_hand_2d((0.35, 0.55)),
            landmarks_3d=_make_realistic_hand_3d(side="left", **kwargs),
            score=0.95,
            timestamp=0.1,
        )
        obs = PerceptionResult(
            pose_detected=True,
            pose_2d=np.full((33, 3), 0.5),
            pose_3d=pose_3d,
            pose_visibility=vis,
            left_hand=bad_hand,
            right_hand=None,
            occlusion_warning=False,
            timestamp=0.1,
            tracking_valid=True,
        )
        res = ret.retarget(obs)
        assert res.feasibility is not None, f"Missing feasibility for {label}"
        assert res.feasibility.left_hand_feasible is False, f"Expected infeasible hand for {label}"
        assert res.feasibility.pose_achievable is False
        assert res.feasibility.left_hand_adaptation_rad > 0.05
        assert expected_reason in res.feasibility.reasons
        assert np.all(res.q_controlled >= ret.lower_limits - 1e-6)
        assert np.all(res.q_controlled <= ret.upper_limits + 1e-6)

    sim.close()


def test_10_smooth_adaptation_to_reachable_alternative_and_safety_supervisor() -> None:
    """Scenario 10: Smooth transition through unreachable & hand-to-hand collision poses without joint jumps."""
    sim = UnitreeG1Simulator(SCENE_XML, render_width=160, render_height=120)
    ret = UnitreeG1Retargeter(sim.model, ik_iterations=14, mirror_robot=True)
    traj = AdaptiveTrajectoryGenerator(
        joint_names=ret.joint_names,
        lower_limits=ret.lower_limits,
        upper_limits=ret.upper_limits,
        neutral_q=ret.neutral_controlled_q(),
    )
    feas_diag = RobotFeasibilityDiagnostics()

    # Sequence: 5 reachable -> 6 crossing/hand-to-hand collision + overreach -> 6 reachable
    q_history = []
    h2h_avoided_any = False
    for i in range(17):
        t = 0.033 * (i + 1)
        if 5 <= i < 11:
            # Both wrists cross to the exact same center point in front of chest
            _, pose_3d, vis = _make_pose_2d_3d(
                l_el_offset=[-0.05, 0.12, -0.20],
                l_wr_offset=[-0.13, -0.02, -0.15],
                r_el_offset=[0.05, 0.12, -0.20],
                r_wr_offset=[0.13, -0.02, -0.15],
            )
        else:
            _, pose_3d, vis = _make_pose_2d_3d(
                l_el_offset=[0.06, 0.14, -0.22],
                l_wr_offset=[0.02, -0.04, -0.22],
                r_el_offset=[-0.06, 0.14, -0.22],
                r_wr_offset=[-0.02, -0.04, -0.22],
            )
        obs = PerceptionResult(
            pose_detected=True,
            pose_2d=np.full((33, 3), 0.5),
            pose_3d=pose_3d,
            pose_visibility=vis,
            left_hand=None,
            right_hand=None,
            occlusion_warning=False,
            timestamp=t,
            tracking_valid=True,
        )
        res = ret.retarget(obs)
        feas_diag.update(res)
        if res.feasibility is not None and res.feasibility.hand_to_hand_collision_avoided:
            h2h_avoided_any = True
        assert res.left_wrist_target is not None and res.right_wrist_target is not None
        assert float(np.linalg.norm(res.left_wrist_target - res.right_wrist_target)) >= ret.MIN_HAND_SEPARATION_M - 1e-4

        step = traj.step(res.q_controlled, t, confidence=res.joint_confidence, ik_error_m=res.ik_position_error_m)
        assert np.all(np.isfinite(step.q_ref))
        assert np.all(step.q_ref >= ret.lower_limits - 1e-6)
        assert np.all(step.q_ref <= ret.upper_limits + 1e-6)
        q_history.append(res.q_controlled.copy())

    sim.close()
    assert h2h_avoided_any is True
    # Verify no sudden joint jumps across consecutive frames (all steps bounded by max_vel * dt + small tol)
    q_arr = np.stack(q_history, axis=0)
    max_step = np.max(np.abs(np.diff(q_arr, axis=0)), axis=0)
    assert np.all(max_step <= ret._max_joint_vel * 0.033 + 0.05)
    summary = feas_diag.summary()
    assert summary.hand_to_hand_collision_avoidance_events >= 1
    assert summary.self_collision_events >= 1


# ---------------------------------------------------------------------------
# Real Video Perception & Feasibility Integration Test
# ---------------------------------------------------------------------------


@pytest.mark.skipif(
    not (POSE_MODEL.exists() and HAND_MODEL.exists() and SAMPLE_VIDEO.exists()),
    reason="Real MediaPipe models or sample video not present",
)
def test_11_real_video_perception_and_feasibility_diagnostics() -> None:
    """Runs real MediaPipe PoseLandmarker + HandLandmarker + UnitreeG1Retargeter on Videos/input1.mp4."""
    cap = cv2.VideoCapture(str(SAMPLE_VIDEO))
    assert cap.isOpened()

    sim = UnitreeG1Simulator(SCENE_XML, render_width=160, render_height=120)
    ret = UnitreeG1Retargeter(sim.model, ik_iterations=12, mirror_robot=True)
    hand_diag = HandTrackingDiagnostics()
    feas_diag = RobotFeasibilityDiagnostics()

    with PoseHandTracker(POSE_MODEL, HAND_MODEL, hand_stride=1) as tracker:
        frames_processed = 0
        while frames_processed < 25:
            ok, frame = cap.read()
            if not ok:
                break
            obs = tracker.process(frame, timestamp_ms=int(frames_processed * 33), mirrored=True)
            hand_diag.update(obs)
            res = ret.retarget(obs)
            feas_diag.update(res)
            assert np.all(np.isfinite(res.q_controlled))
            assert np.all(res.q_controlled >= ret.lower_limits - 1e-6)
            assert np.all(res.q_controlled <= ret.upper_limits + 1e-6)
            if obs.left_hand is not None:
                assert obs.left_hand.landmark_confidence.shape == (21,)
                assert obs.left_hand.landmark_valid_mask.shape == (21,)
                assert obs.left_hand.is_fresh == (not obs.left_hand.is_held)
            frames_processed += 1

    cap.release()
    sim.close()
    assert frames_processed >= 10
    h_sum = hand_diag.summary()
    f_sum = feas_diag.summary()
    assert h_sum.total_frames == frames_processed
    assert f_sum.total_frames == frames_processed
    assert 0.0 <= f_sum.ik_success_rate <= 1.0
