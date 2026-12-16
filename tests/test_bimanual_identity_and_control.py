"""Tests for Bimanual Left/Right Identity Stability and Independent Arm Control."""

from __future__ import annotations

from pathlib import Path
from types import SimpleNamespace

import cv2
import mujoco
import numpy as np
import pytest

from imitation.controller import JointPDController
from imitation.filters import OneEuroFilter
from imitation.perception import (
    HAND_WRIST,
    INDEX_DIP,
    INDEX_MCP,
    INDEX_PIP,
    INDEX_TIP,
    LEFT_EAR,
    LEFT_ELBOW,
    LEFT_EYE,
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
    RIGHT_EAR,
    RIGHT_ELBOW,
    RIGHT_EYE,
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
)
from imitation.retargeting import UnitreeG1Retargeter
from imitation.robust_diagnostics import HandTrackingDiagnostics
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


def _make_hand_2d(wrist_xy: tuple[float, float], scale: float = 0.06) -> np.ndarray:
    pts = np.zeros((21, 3), dtype=np.float64)
    wx, wy = wrist_xy
    pts[HAND_WRIST, :2] = [wx, wy]
    for k in range(1, 21):
        ang = (k / 20.0) * np.pi - 0.5 * np.pi
        rad = scale * (0.35 + 0.65 * ((k % 4) / 3.0))
        pts[k, 0] = wx + rad * np.sin(ang)
        pts[k, 1] = wy - rad * np.cos(ang)
    return pts


def _make_hand_3d(side: str = "left", curl: float = 0.2) -> np.ndarray:
    pts = np.zeros((21, 3), dtype=np.float64)
    s = 1.0 if side == "left" else -1.0
    mcp_x = {"index": 0.035 * s, "middle": 0.012 * s, "ring": -0.012 * s, "pinky": -0.035 * s}
    chains = [
        ("index", INDEX_MCP, INDEX_PIP, INDEX_DIP, INDEX_TIP, 0.085),
        ("middle", MIDDLE_MCP, MIDDLE_PIP, MIDDLE_DIP, MIDDLE_TIP, 0.090),
        ("ring", RING_MCP, RING_PIP, RING_DIP, RING_TIP, 0.085),
        ("pinky", PINKY_MCP, PINKY_PIP, PINKY_DIP, PINKY_TIP, 0.075),
    ]
    pts[THUMB_CMC] = np.array([0.030 * s, 0.025, 0.005])
    pts[THUMB_MCP] = np.array([0.048 * s, 0.048, 0.010])
    pts[THUMB_IP] = np.array([0.055 * s, 0.068, 0.015 + 0.02 * curl])
    pts[THUMB_TIP] = np.array([0.052 * s, 0.082 - 0.02 * curl, 0.022 + 0.03 * curl])
    a1, a2, a3 = curl * 1.15, curl * 1.35, curl * 1.0
    for name, mcp, pip, dip, tip, palm_l in chains:
        pts[mcp] = np.array([mcp_x[name], palm_l, 0.0])
        pts[pip] = pts[mcp] + np.array([0.0, 0.035 * np.cos(a1), 0.035 * s * np.sin(a1)])
        pts[dip] = pts[pip] + np.array([0.0, 0.025 * np.cos(a2), 0.025 * s * np.sin(a2)])
        pts[tip] = pts[dip] + np.array([0.0, 0.020 * np.cos(a3), 0.020 * s * np.sin(a3)])
    return pts


def _make_pose_2d_3d(
    l_wrist_xy: tuple[float, float],
    r_wrist_xy: tuple[float, float],
    *,
    l_vis: float = 0.95,
    r_vis: float = 0.95,
) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    pose_2d = np.full((33, 3), 0.5, dtype=np.float64)
    pose_2d[LEFT_SHOULDER, :2] = [0.35, 0.35]
    pose_2d[RIGHT_SHOULDER, :2] = [0.65, 0.35]
    pose_2d[LEFT_ELBOW, :2] = [0.30, 0.48]
    pose_2d[RIGHT_ELBOW, :2] = [0.70, 0.48]
    pose_2d[LEFT_WRIST, :2] = list(l_wrist_xy)
    pose_2d[RIGHT_WRIST, :2] = list(r_wrist_xy)
    pose_2d[LEFT_HIP, :2] = [0.40, 0.72]
    pose_2d[RIGHT_HIP, :2] = [0.60, 0.72]

    pose_3d = np.zeros((33, 3), dtype=np.float64)
    pose_3d[LEFT_HIP] = np.array([0.11, 0.0, 0.0])
    pose_3d[RIGHT_HIP] = np.array([-0.11, 0.0, 0.0])
    pose_3d[LEFT_SHOULDER] = np.array([0.18, -0.45, 0.0])
    pose_3d[RIGHT_SHOULDER] = np.array([-0.18, -0.45, 0.0])
    pose_3d[LEFT_ELBOW] = np.array([0.24, -0.24, -0.18])
    pose_3d[RIGHT_ELBOW] = np.array([-0.24, -0.24, -0.18])
    pose_3d[LEFT_WRIST] = np.array([0.18, -0.26, -0.36])
    pose_3d[RIGHT_WRIST] = np.array([-0.18, -0.26, -0.36])
    vis = np.full(33, 0.95, dtype=np.float64)
    vis[LEFT_WRIST] = l_vis
    vis[RIGHT_WRIST] = r_vis
    return pose_2d, pose_3d, vis


def _make_stub_tracker(pose_results: list[object], hand_results: list[object]) -> PoseHandTracker:
    tracker = PoseHandTracker.__new__(PoseHandTracker)
    tracker.visibility_threshold = 0.50
    tracker.enable_hands = True
    tracker.hand_stride = 1
    tracker.inference_width = 256
    tracker.hand_inference_width = 384
    tracker._last_timestamp_ms = -1
    tracker._last_t_sec = None
    tracker._frame_count = 0
    tracker._hand_executor = None
    tracker._async_hand_worker = None
    tracker._last_rgb_pair = None
    tracker.last_preprocess_ms = 0.0
    tracker.last_pose_infer_ms = 0.0
    tracker.last_hand_infer_ms = 0.0
    tracker.last_stabilize_ms = 0.0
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


def _make_pose_res(p2: np.ndarray, p3: np.ndarray, vis: np.ndarray) -> SimpleNamespace:
    return SimpleNamespace(
        pose_landmarks=[_make_lm_list(p2, vis=1.0)],
        pose_world_landmarks=[_make_lm_list(p3, vis=1.0)],
    )


def _patch_vis(pose_res: SimpleNamespace, vis: np.ndarray) -> SimpleNamespace:
    for idx, lm in enumerate(pose_res.pose_landmarks[0]):
        lm.visibility = float(vis[idx])
        lm.presence = float(vis[idx])
    return pose_res


def _make_hand_res(items: list[tuple[np.ndarray, np.ndarray, str, float]]) -> SimpleNamespace:
    return SimpleNamespace(
        hand_landmarks=[_make_lm_list(lm2, vis=0.95) for lm2, _, _, _ in items],
        hand_world_landmarks=[_make_lm_list(lm3, vis=0.95) for _, lm3, _, _ in items],
        handedness=[[SimpleNamespace(category_name=lbl, score=sc)] for _, _, lbl, sc in items],
    )


def _synth_body_obs(
    t: float,
    *,
    l_elbow_mp: np.ndarray = np.array([0.24, -0.24, -0.18]),
    r_elbow_mp: np.ndarray = np.array([-0.24, -0.24, -0.18]),
    l_wrist_mp: np.ndarray = np.array([0.18, -0.26, -0.36]),
    r_wrist_mp: np.ndarray = np.array([-0.18, -0.26, -0.36]),
    l_curl: float = 0.10,
    r_curl: float = 0.10,
) -> PerceptionResult:
    p3 = np.zeros((33, 3), dtype=np.float64)
    p3[LEFT_HIP] = np.array([0.11, 0.0, 0.0])
    p3[RIGHT_HIP] = np.array([-0.11, 0.0, 0.0])
    p3[LEFT_SHOULDER] = np.array([0.18, -0.45, 0.0])
    p3[RIGHT_SHOULDER] = np.array([-0.18, -0.45, 0.0])
    p3[LEFT_ELBOW] = np.asarray(l_elbow_mp, dtype=np.float64)
    p3[RIGHT_ELBOW] = np.asarray(r_elbow_mp, dtype=np.float64)
    p3[LEFT_WRIST] = np.asarray(l_wrist_mp, dtype=np.float64)
    p3[RIGHT_WRIST] = np.asarray(r_wrist_mp, dtype=np.float64)
    p3[LEFT_EAR] = np.array([0.08, -0.60, 0.0])
    p3[RIGHT_EAR] = np.array([-0.08, -0.60, 0.0])
    p3[LEFT_EYE] = np.array([0.04, -0.625, -0.08])
    p3[RIGHT_EYE] = np.array([-0.04, -0.625, -0.08])
    p3[NOSE] = np.array([0.0, -0.568, -0.12])

    p2 = np.full((33, 3), 0.5, dtype=np.float64)
    vis = np.full(33, 0.95, dtype=np.float64)

    def _build_hand(side: str, s: float, wr_i: int, idx_i: int, pnk_i: int, curl_v: float) -> HandObservation:
        pts3 = np.zeros((21, 3), dtype=np.float64)
        x_fwd = np.array([0.0, -0.35, -0.94], dtype=np.float64)
        z_raw = np.array([0.0, -0.94, 0.35], dtype=np.float64)
        x_fwd /= np.linalg.norm(x_fwd)
        z_raw -= np.dot(z_raw, x_fwd) * x_fwd
        z_lat = z_raw / np.linalg.norm(z_raw)
        palmar_in = np.array([-s, 0.0, 0.0], dtype=np.float64)
        palmar_in -= np.dot(palmar_in, x_fwd) * x_fwd + np.dot(palmar_in, z_lat) * z_lat
        palmar_in /= np.linalg.norm(palmar_in)
        p3[idx_i] = p3[wr_i] + 0.08 * x_fwd + 0.03 * z_lat
        p3[pnk_i] = p3[wr_i] + 0.08 * x_fwd - 0.03 * z_lat

        pts3[THUMB_CMC] = 0.025 * x_fwd + 0.030 * z_lat + 0.008 * palmar_in
        pts3[THUMB_MCP] = 0.048 * x_fwd + 0.045 * z_lat + 0.015 * palmar_in
        th1 = 0.35 + 0.55 * curl_v
        pts3[THUMB_IP] = pts3[THUMB_MCP] + 0.024 * (np.cos(th1) * x_fwd + np.sin(th1) * palmar_in)
        pts3[THUMB_TIP] = pts3[THUMB_IP] + 0.022 * (np.cos(th1 * 1.4) * x_fwd + np.sin(th1 * 1.4) * palmar_in)
        mcp_z = {"index": 0.033, "middle": 0.011, "ring": -0.011, "pinky": -0.033}
        for fname, mcp, pip, dip, tip, pl in (
            ("index", INDEX_MCP, INDEX_PIP, INDEX_DIP, INDEX_TIP, 0.085),
            ("middle", MIDDLE_MCP, MIDDLE_PIP, MIDDLE_DIP, MIDDLE_TIP, 0.090),
            ("ring", RING_MCP, RING_PIP, RING_DIP, RING_TIP, 0.085),
            ("pinky", PINKY_MCP, PINKY_PIP, PINKY_DIP, PINKY_TIP, 0.075),
        ):
            pts3[mcp] = pl * x_fwd + mcp_z[fname] * z_lat
            a1, a2, a3 = curl_v * 1.15, curl_v * 1.35, curl_v * 1.0
            pts3[pip] = pts3[mcp] + 0.035 * (np.cos(a1) * x_fwd + np.sin(a1) * palmar_in)
            pts3[dip] = pts3[pip] + 0.025 * (np.cos(a2) * x_fwd + np.sin(a2) * palmar_in)
            pts3[tip] = pts3[dip] + 0.020 * (np.cos(a3) * x_fwd + np.sin(a3) * palmar_in)
        return HandObservation(
            handedness=side.lower(),
            landmarks_2d=_make_hand_2d((0.35 if side == "Left" else 0.65, 0.5)),
            landmarks_3d=pts3,
            score=0.95,
            timestamp=t,
            landmark_confidence=np.full(21, 0.95),
            landmark_valid_mask=np.ones(21, dtype=bool),
            is_fresh=True,
            tracking_valid=True,
        )

    return PerceptionResult(
        pose_detected=True,
        pose_2d=p2,
        pose_3d=p3,
        pose_visibility=vis,
        left_hand=_build_hand("Left", 1.0, LEFT_WRIST, LEFT_INDEX, LEFT_PINKY, l_curl),
        right_hand=_build_hand("Right", -1.0, RIGHT_WRIST, RIGHT_INDEX, RIGHT_PINKY, r_curl),
        occlusion_warning=False,
        timestamp=t,
        tracking_valid=True,
    )


def _closed_loop_step_counts_collisions(
    sim: UnitreeG1Simulator,
    ret: UnitreeG1Retargeter,
    traj: AdaptiveTrajectoryGenerator,
    ctrl: JointPDController,
    obs: PerceptionResult,
    step_idx: int,
):
    res = ret.retarget(obs)
    ts = obs.timestamp
    if step_idx == 0:
        traj.reset(res.q_controlled, initial_t=ts)
        ctrl.reset(res.q_controlled, initial_t=ts)
        sim.apply_controlled_joints(ret.qpos_indices, res.q_controlled)
    qm, qdm = sim.get_controlled_state(ret.qpos_indices)
    tr = traj.step(res.q_controlled, ts, confidence=res.joint_confidence, q_actual=qm, v_actual=qdm, ik_error_m=res.ik_position_error_m)
    cr = ctrl.step(tr.q_ref, timestamp=ts, v_commanded=tr.v_ref, q_measured=qm, q_dot_measured=qdm, q_raw_ik=res.q_controlled)
    sim.apply_controlled_joints(ret.qpos_indices, cr.q_actual, q_dot_values=cr.q_dot_actual, ctrl_targets=cr.q_ctrl_target, enforce_collision_guard=True)
    q_after, _ = sim.get_controlled_state(ret.qpos_indices)
    lim_viol = int(np.any(q_after < ret.lower_limits - 0.03) or np.any(q_after > ret.upper_limits + 0.03))
    sc_cnt = 0
    for ci in range(int(sim.data.ncon)):
        con = sim.data.contact[ci]
        if con.dist >= 0.0:
            continue
        b1, b2 = int(sim.model.geom_bodyid[con.geom1]), int(sim.model.geom_bodyid[con.geom2])
        if b1 <= 0 or b2 <= 0 or sim.model.body_parentid[b1] == b2 or sim.model.body_parentid[b2] == b1:
            continue
        n1 = mujoco.mj_id2name(sim.model, mujoco.mjtObj.mjOBJ_BODY, b1) or ""
        n2 = mujoco.mj_id2name(sim.model, mujoco.mjtObj.mjOBJ_BODY, b2) or ""
        if any(k in f"{n1}--{n2}" for k in ("wrist", "elbow", "shoulder", "hand")):
            sc_cnt += 1
    return res, q_after, lim_viol, sc_cnt


# ---------------------------------------------------------------------------
# Identity Tracker & Metric Separation Tests (1 - 6)
# ---------------------------------------------------------------------------


def test_identity_1_rapid_hand_crossing_and_return_zero_switches() -> None:
    """Rapid hand crossing across midline preserves true anatomical left/right without switches."""
    lh3, rh3 = _make_hand_3d("left"), _make_hand_3d("right")
    poses, hands = [], []
    # Smoothly cross: left goes 0.30 -> 0.68 -> 0.30; right stays 0.70 -> 0.32 -> 0.70 with slight vertical offset
    for i in range(18):
        u = np.sin(np.pi * i / 17.0)
        lx, ly = 0.30 + 0.38 * u, 0.52 - 0.05 * u
        rx, ry = 0.70 - 0.38 * u, 0.52 + 0.05 * u
        p2, p3, vis = _make_pose_2d_3d((lx, ly), (rx, ry))
        poses.append(_patch_vis(_make_pose_res(p2, p3, vis), vis))
        hands.append(_make_hand_res([(_make_hand_2d((lx, ly)), lh3, "Right", 0.9), (_make_hand_2d((rx, ry)), rh3, "Left", 0.9)]))

    tr = _make_stub_tracker(poses, hands)
    diag = HandTrackingDiagnostics()
    fr = np.zeros((240, 320, 3), dtype=np.uint8)
    for i in range(18):
        obs = tr.process(fr, timestamp_ms=100 + i * 33, mirrored=True)
        diag.update(obs)
        if i in (8, 9):
            assert obs.left_hand is not None and obs.right_hand is not None
            assert obs.left_hand.landmarks_2d[HAND_WRIST, 0] > obs.right_hand.landmarks_2d[HAND_WRIST, 0]
        if i >= 15:
            assert obs.left_hand is not None and obs.right_hand is not None
            assert obs.left_hand.landmarks_2d[HAND_WRIST, 0] < obs.right_hand.landmarks_2d[HAND_WRIST, 0]

    s = diag.summary()
    assert s.left_right_identity_switches == 0


def test_identity_2_chest_overlap_flipped_labels_logs_overrides_not_switches() -> None:
    """Overlapping chest hands with flipped MediaPipe labels log overrides, NOT identity switches."""
    lh3, rh3 = _make_hand_3d("left"), _make_hand_3d("right")
    poses, hands = [], []
    seq = [
        (0.32, 0.68, False),
        (0.38, 0.62, False),
        (0.44, 0.56, False),
        (0.47, 0.53, True),
        (0.475, 0.525, True),
        (0.47, 0.53, True),
        (0.36, 0.64, False),
    ]
    for lx, rx, ov in seq:
        p2, p3, vis = _make_pose_2d_3d((lx, 0.52), (rx, 0.52))
        poses.append(_patch_vis(_make_pose_res(p2, p3, vis), vis))
        # Flip MediaPipe raw handedness during chest overlap
        lbl_l = "Left" if ov else "Right"
        lbl_r = "Right" if ov else "Left"
        hands.append(_make_hand_res([(_make_hand_2d((lx, 0.52)), lh3, lbl_l, 0.85), (_make_hand_2d((rx, 0.52)), rh3, lbl_r, 0.85)]))

    tr = _make_stub_tracker(poses, hands)
    diag = HandTrackingDiagnostics()
    fr = np.zeros((240, 320, 3), dtype=np.uint8)
    for i in range(len(seq)):
        obs = tr.process(fr, timestamp_ms=100 + i * 33, mirrored=True)
        diag.update(obs)

    s = diag.summary()
    assert s.handedness_override_events >= 1
    assert s.left_right_identity_switches == 0


def test_identity_3_disappearing_hand_with_distractor_filtered() -> None:
    """One disappearing hand plus a far background distractor filters the distractor cleanly."""
    lh3, rh3 = _make_hand_3d("left"), _make_hand_3d("right")
    poses, hands = [], []
    for i in range(8):
        p2, p3, vis = _make_pose_2d_3d((0.35, 0.55), (0.65, 0.55), r_vis=(0.95 if i < 3 else 0.45))
        poses.append(_patch_vis(_make_pose_res(p2, p3, vis), vis))
        if i < 3:
            hands.append(_make_hand_res([(_make_hand_2d((0.35, 0.55)), lh3, "Right", 0.92), (_make_hand_2d((0.65, 0.55)), rh3, "Left", 0.92)]))
        else:
            # Right hand vanishes; far distractor appears at (0.95, 0.12)
            hands.append(_make_hand_res([(_make_hand_2d((0.35, 0.55)), lh3, "Right", 0.92), (_make_hand_2d((0.95, 0.12)), rh3, "Left", 0.90)]))

    tr = _make_stub_tracker(poses, hands)
    diag = HandTrackingDiagnostics()
    fr = np.zeros((240, 320, 3), dtype=np.uint8)
    for i in range(8):
        obs = tr.process(fr, timestamp_ms=100 + i * 33, mirrored=True)
        diag.update(obs)
        assert obs.left_hand is not None
        assert float(np.linalg.norm(obs.left_hand.landmarks_2d[HAND_WRIST, :2] - np.array([0.35, 0.55]))) < 0.05
        if i >= 3 and obs.right_hand is not None:
            # Must NEVER snap to distractor (0.95, 0.12)
            assert float(obs.right_hand.landmarks_2d[HAND_WRIST, 0]) < 0.75

    assert diag.summary().left_right_identity_switches == 0


def test_identity_4_identical_wrist_approach_marks_ambiguous_zero_switches() -> None:
    """When both hands collapse to identical wrist coords, mark ambiguous and count 0 switches."""
    lh3 = _make_hand_3d("left")
    poses, hands = [], []
    # 3 normal warmup frames, then 3 indistinguishable single-blob overlapping frames
    for i in range(6):
        if i < 3:
            p2, p3, vis = _make_pose_2d_3d((0.40, 0.55), (0.60, 0.55))
            poses.append(_patch_vis(_make_pose_res(p2, p3, vis), vis))
            hands.append(_make_hand_res([(_make_hand_2d((0.40, 0.55)), lh3, "Right", 0.92), (_make_hand_2d((0.60, 0.55)), lh3, "Left", 0.92)]))
        else:
            p2, p3, vis = _make_pose_2d_3d((0.50, 0.55), (0.50, 0.55))
            poses.append(_patch_vis(_make_pose_res(p2, p3, vis), vis))
            hands.append(_make_hand_res([(_make_hand_2d((0.50, 0.55)), lh3, "Right", 0.55), (_make_hand_2d((0.50, 0.55)), lh3, "Left", 0.55)]))

    tr = _make_stub_tracker(poses, hands)
    diag = HandTrackingDiagnostics()
    fr = np.zeros((240, 320, 3), dtype=np.uint8)
    for i in range(6):
        obs = tr.process(fr, timestamp_ms=100 + i * 33, mirrored=True)
        diag.update(obs)

    s = diag.summary()
    assert s.ambiguous_identity_frames >= 1
    assert s.left_right_identity_switches == 0


def test_identity_5_reacquisition_after_occlusion_zero_switches() -> None:
    """Hands recover onto correct anatomical sides after temporary total occlusion without swapping."""
    lh3, rh3 = _make_hand_3d("left"), _make_hand_3d("right")
    poses, hands = [], []
    for i in range(10):
        p2, p3, vis = _make_pose_2d_3d((0.35, 0.55), (0.65, 0.55))
        poses.append(_patch_vis(_make_pose_res(p2, p3, vis), vis))
        if 3 <= i <= 5:
            hands.append(SimpleNamespace(hand_landmarks=[], hand_world_landmarks=[], handedness=[]))
        else:
            hands.append(_make_hand_res([(_make_hand_2d((0.35, 0.55)), lh3, "Right", 0.93), (_make_hand_2d((0.65, 0.55)), rh3, "Left", 0.93)]))

    tr = _make_stub_tracker(poses, hands)
    diag = HandTrackingDiagnostics()
    fr = np.zeros((240, 320, 3), dtype=np.uint8)
    for i in range(10):
        obs = tr.process(fr, timestamp_ms=100 + i * 33, mirrored=True)
        diag.update(obs)
        if i >= 6:
            assert obs.left_hand is not None and obs.right_hand is not None
            assert obs.left_hand.landmarks_2d[HAND_WRIST, 0] < 0.45
            assert obs.right_hand.landmarks_2d[HAND_WRIST, 0] > 0.55

    assert diag.summary().left_right_identity_switches == 0


def test_identity_6_real_video_unmirrored_dramatic_switch_reduction() -> None:
    """Real video `Videos/input1.mp4` with mirrored=False keeps identity switches <= 2 and reports L/R rates."""
    if not (SAMPLE_VIDEO.exists() and POSE_MODEL.exists() and HAND_MODEL.exists()):
        pytest.skip("Sample video or MediaPipe models unavailable")

    tr = PoseHandTracker(POSE_MODEL, HAND_MODEL, enable_hands=True, hand_stride=1, async_hands=False)
    diag = HandTrackingDiagnostics()
    vc = cv2.VideoCapture(str(SAMPLE_VIDEO))
    assert vc.isOpened()
    try:
        idx = 0
        while True:
            ok, fr = vc.read()
            if not ok:
                break
            obs = tr.process(fr, timestamp_ms=int(idx * 33.33), mirrored=False)
            diag.update(obs)
            idx += 1
    finally:
        vc.release()
        tr.close()

    s = diag.summary()
    assert s.total_frames >= 120
    assert s.left_right_identity_switches <= 2
    assert s.handedness_override_events >= 1
    assert s.right_in_frame_detection_rate >= 0.80


# ---------------------------------------------------------------------------
# Independent Arm Control Closed-Loop Tests (7a - 7e)
# ---------------------------------------------------------------------------


def _run_independent_sweep(move_fn, *, frames: int = 24, warmup: int = 22):
    sim = UnitreeG1Simulator(SCENE_XML, render_width=160, render_height=120)
    ret = UnitreeG1Retargeter(sim.model, mirror_robot=True)
    traj = AdaptiveTrajectoryGenerator(ret.joint_names, ret.lower_limits, ret.upper_limits)
    ctrl = JointPDController(ret.joint_names, ret.lower_limits, ret.upper_limits)
    lim_viols = 0
    sc_viols = 0
    q_base = None
    q_fin = None
    try:
        for i in range(warmup + frames):
            t = i / 30.0
            if i < warmup:
                obs = _synth_body_obs(t)
            else:
                u = min(1.0, (i - warmup + 1) / max(1, frames - 6))
                obs = move_fn(t, u)
            _, q_after, lv, sc = _closed_loop_step_counts_collisions(sim, ret, traj, ctrl, obs, i)
            lim_viols += lv
            sc_viols += sc
            if i == warmup - 1:
                q_base = q_after.copy()
            q_fin = q_after.copy()
    finally:
        sim.close()

    assert q_base is not None and q_fin is not None
    return {
        "dL_arm": float(np.linalg.norm(q_fin[3:10] - q_base[3:10])),
        "dR_arm": float(np.linalg.norm(q_fin[21:28] - q_base[21:28])),
        "dL_hand": float(np.linalg.norm(q_fin[10:21] - q_base[10:21])),
        "dR_hand": float(np.linalg.norm(q_fin[28:39] - q_base[28:39])),
        "dL_sh_pitch": float(q_fin[3] - q_base[3]),
        "dR_sh_pitch": float(q_fin[21] - q_base[21]),
        "lim_viols": lim_viols,
        "sc_viols": sc_viols,
    }


def test_independent_control_left_only_right_only_opposite_cross_hold() -> None:
    """Validates all 5 independent bimanual control cases in closed-loop MuJoCo."""
    # 1. Left only + Right stationary
    res_l = _run_independent_sweep(
        lambda t, u: _synth_body_obs(
            t,
            l_elbow_mp=np.array([0.24, -0.32 - 0.14 * u, -0.26]),
            l_wrist_mp=np.array([0.18, -0.26 - 0.24 * u, -0.44]),
            l_curl=0.10 + 0.70 * u,
            r_curl=0.10,
        )
    )
    assert res_l["dL_arm"] > 0.25 and res_l["dL_hand"] > 0.50
    assert res_l["dR_arm"] <= 0.03 and res_l["dR_hand"] <= 0.02
    assert res_l["lim_viols"] == 0 and res_l["sc_viols"] == 0

    # 2. Right only + Left stationary
    res_r = _run_independent_sweep(
        lambda t, u: _synth_body_obs(
            t,
            r_elbow_mp=np.array([-0.24, -0.32 - 0.14 * u, -0.26]),
            r_wrist_mp=np.array([-0.18, -0.26 - 0.24 * u, -0.44]),
            l_curl=0.10,
            r_curl=0.10 + 0.70 * u,
        )
    )
    assert res_r["dR_arm"] > 0.25 and res_r["dR_hand"] > 0.50
    assert res_r["dL_arm"] <= 0.03 and res_r["dL_hand"] <= 0.02
    assert res_r["lim_viols"] == 0 and res_r["sc_viols"] == 0

    # 3. Both hands in opposite directions (left up, right down/back)
    res_opp = _run_independent_sweep(
        lambda t, u: _synth_body_obs(
            t,
            l_elbow_mp=np.array([0.24, -0.24 - 0.18 * u, -0.18]),
            l_wrist_mp=np.array([0.18, -0.26 - 0.24 * u, -0.38]),
            r_elbow_mp=np.array([-0.24, -0.24 + 0.16 * u, -0.10]),
            r_wrist_mp=np.array([-0.18, -0.26 + 0.22 * u, -0.16]),
        )
    )
    assert res_opp["dL_arm"] > 0.25 and res_opp["dR_arm"] > 0.25
    assert res_opp["dL_sh_pitch"] < 0.0 and res_opp["dR_sh_pitch"] > 0.0
    assert res_opp["lim_viols"] == 0 and res_opp["sc_viols"] == 0

    # 4. Crossing hands in front of chest (safe zero violations)
    res_cross = _run_independent_sweep(
        lambda t, u: _synth_body_obs(
            t,
            l_wrist_mp=np.array([0.18 - 0.28 * u, -0.28, -0.38]),
            r_wrist_mp=np.array([-0.18 + 0.28 * u, -0.28, -0.34]),
        )
    )
    assert res_cross["dL_arm"] > 0.25 and res_cross["dR_arm"] > 0.25
    assert res_cross["lim_viols"] == 0 and res_cross["sc_viols"] == 0
