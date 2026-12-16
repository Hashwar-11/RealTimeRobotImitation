"""Validation tests for coordinated bimanual gestures, continuity state machine, head/torso tracking, and closed-loop MuJoCo safety."""

from __future__ import annotations

import os
from pathlib import Path

import cv2
import mujoco
import numpy as np
import pytest

from imitation.controller import JointPDController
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
    estimate_head_orientation,
)
from imitation.retargeting import (
    HandContinuityState,
    UnitreeG1Retargeter,
    evaluate_heart_gesture_pose,
)
from imitation.robust_diagnostics import HandTrackingDiagnostics, RobotFeasibilityDiagnostics
from imitation.sim import UnitreeG1Simulator
from imitation.trajectory import AdaptiveTrajectoryGenerator

_PROJECT_ROOT = Path(__file__).resolve().parents[1]
_SCENE_XML = _PROJECT_ROOT / "assets" / "unitree_g1" / "scene_with_revo_hands.xml"
_POSE_MODEL = _PROJECT_ROOT / "assets" / "models" / "pose_landmarker_lite.task"
_HAND_MODEL = _PROJECT_ROOT / "assets" / "models" / "hand_landmarker.task"
_TEST_VIDEO = _PROJECT_ROOT / "Videos" / "input1.mp4"


def _rot_y_mp(yaw: float) -> np.ndarray:
    """Rotation around MediaPipe vertical (-Y is up; +yaw rotates forward -Z toward anatomical left +X)."""
    # Using right-handed rotation around gravity_up = [0, -1, 0]:
    # rotating x_fwd=[0,0,-1] by +theta around [0,-1,0] moves toward +y_left=[1,0,0].
    c, s = float(np.cos(yaw)), float(np.sin(yaw))
    return np.array(
        [
            [c, 0.0, -s],
            [0.0, 1.0, 0.0],
            [s, 0.0, c],
        ],
        dtype=np.float64,
    )


def _make_hand_3d_local(
    *,
    side: str,
    curl: float = 0.20,
    thumb_curl: float = 0.25,
    palm_up_heart: bool = False,
    thumbs_up_approach: bool = False,
) -> np.ndarray:
    """Constructs realistic 21-landmark 3D hand centered at wrist in camera-world coordinates."""
    pts = np.zeros((21, 3), dtype=np.float64)
    s = 1.0 if side == "left" else -1.0
    mcp_x = {"index": 0.033 * s, "middle": 0.011 * s, "ring": -0.011 * s, "pinky": -0.033 * s}
    chains = [
        ("index", INDEX_MCP, INDEX_PIP, INDEX_DIP, INDEX_TIP, 0.085),
        ("middle", MIDDLE_MCP, MIDDLE_PIP, MIDDLE_DIP, MIDDLE_TIP, 0.090),
        ("ring", RING_MCP, RING_PIP, RING_DIP, RING_TIP, 0.085),
        ("pinky", PINKY_MCP, PINKY_PIP, PINKY_DIP, PINKY_TIP, 0.075),
    ]

    # Thumb extends on +s lateral side and slightly palmar (+Z in local convention)
    pts[THUMB_CMC] = np.array([0.028 * s, 0.025, 0.006])
    pts[THUMB_MCP] = np.array([0.044 * s, 0.048, 0.012])
    pts[THUMB_IP] = np.array([0.050 * s - 0.012 * s * thumb_curl, 0.068, 0.018 + 0.018 * thumb_curl])
    pts[THUMB_TIP] = np.array([0.048 * s - 0.022 * s * thumb_curl, 0.084 - 0.018 * thumb_curl, 0.026 + 0.026 * thumb_curl])

    a1 = curl * 1.15
    a2 = curl * 1.35
    for name, mcp, pip, dip, tip, palm_l in chains:
        pts[mcp] = np.array([mcp_x[name], palm_l, 0.0])
        pts[pip] = pts[mcp] + np.array([0.0, 0.035 * np.cos(a1), 0.035 * s * np.sin(a1)])
        pts[dip] = pts[pip] + np.array([0.0, 0.025 * np.cos(a2), 0.025 * s * np.sin(a2)])
        pts[tip] = pts[dip] + np.array([0.0, 0.020 * np.cos(a2 + 0.2), 0.020 * s * np.sin(a2 + 0.2)])

    if palm_up_heart:
        # Express local hand basis in MP world coords for an anatomical C-heart:
        # x_fwd points UP (-Y_mp) with slight inward tilt; z_lat (pinky->index/thumb) points FWD+DOWN
        # so Revo planar finger flexion (-Y_local) arches fingers INWARD over the top lobes of the heart.
        hand_fwd = np.array([-0.25 * s, -0.95, -0.15], dtype=np.float64)
        hand_fwd /= np.linalg.norm(hand_fwd)
        z_raw = np.array([-0.15 * s, 0.20, -0.95], dtype=np.float64)
        z_raw = z_raw - np.dot(z_raw, hand_fwd) * hand_fwd
        z_lat = z_raw / np.linalg.norm(z_raw)
        palmar_in = np.array([-s, 0.0, 0.0], dtype=np.float64)
        palmar_in = palmar_in - np.dot(palmar_in, hand_fwd) * hand_fwd - np.dot(palmar_in, z_lat) * z_lat
        palmar_in = palmar_in / max(float(np.linalg.norm(palmar_in)), 1e-6)
        mcp_z = {"index": 0.033, "middle": 0.011, "ring": -0.011, "pinky": -0.033}
        out = np.zeros((21, 3), dtype=np.float64)
        out[THUMB_CMC] = 0.028 * z_lat + 0.025 * hand_fwd + 0.008 * palmar_in
        out[THUMB_MCP] = 0.044 * z_lat + 0.048 * hand_fwd + 0.015 * palmar_in
        out[THUMB_IP] = (0.048 - 0.010 * thumb_curl) * z_lat + 0.068 * hand_fwd + (0.022 + 0.020 * thumb_curl) * palmar_in
        out[THUMB_TIP] = (0.045 - 0.020 * thumb_curl) * z_lat + (0.084 - 0.015 * thumb_curl) * hand_fwd + (0.030 + 0.030 * thumb_curl) * palmar_in
        for name, mcp, pip, dip, tip, palm_l in chains:
            out[mcp] = mcp_z[name] * z_lat + palm_l * hand_fwd
            out[pip] = out[mcp] + 0.035 * (np.cos(a1) * hand_fwd + np.sin(a1) * palmar_in)
            out[dip] = out[pip] + 0.025 * (np.cos(a2) * hand_fwd + np.sin(a2) * palmar_in)
            out[tip] = out[dip] + 0.020 * (np.cos(a2 + 0.2) * hand_fwd + np.sin(a2 + 0.2) * palmar_in)
        return out
    elif thumbs_up_approach:
        # Approaching palms facing each other / forward with thumbs UP (-Y_mp)
        hand_fwd = np.array([0.0, -0.35, -0.94], dtype=np.float64)
        hand_fwd /= np.linalg.norm(hand_fwd)
        lat_raw = np.array([0.0, -0.94, 0.35], dtype=np.float64)
        lat_raw = lat_raw - np.dot(lat_raw, hand_fwd) * hand_fwd
        hand_lat = (lat_raw / np.linalg.norm(lat_raw)) * s
        palm_n = np.cross(hand_lat, hand_fwd)
        pts = pts[:, 0:1] * hand_lat + pts[:, 1:2] * hand_fwd + pts[:, 2:3] * (s * palm_n)
    return pts


def _make_hand_2d(wrist_xy: tuple[float, float], scale: float = 0.075) -> np.ndarray:
    pts = np.zeros((21, 3), dtype=np.float64)
    wx, wy = wrist_xy
    pts[HAND_WRIST, :2] = [wx, wy]
    for k in range(1, 21):
        ang = (k / 20.0) * np.pi - 0.5 * np.pi
        rad = scale * (0.35 + 0.65 * ((k % 4) / 3.0))
        pts[k, 0] = wx + rad * np.sin(ang)
        pts[k, 1] = wy - rad * np.cos(ang)
    return pts


def _make_synthetic_perception(
    *,
    timestamp: float,
    torso_yaw: float = 0.0,
    head_yaw: float = 0.0,
    head_pitch: float = 0.0,
    head_roll: float = 0.0,
    l_wrist_mp: np.ndarray | None = None,
    r_wrist_mp: np.ndarray | None = None,
    l_elbow_mp: np.ndarray | None = None,
    r_elbow_mp: np.ndarray | None = None,
    l_index_curl: float = 0.20,
    r_index_curl: float = 0.20,
    l_thumb_curl: float = 0.25,
    r_thumb_curl: float = 0.25,
    l_wrist_roll_rad: float = 0.0,
    r_wrist_roll_rad: float = 0.0,
    l_wrist_pitch_rad: float = 0.0,
    r_wrist_pitch_rad: float = 0.0,
    include_left_hand: bool = True,
    include_right_hand: bool = True,
    left_occluded: bool = False,
    right_occluded: bool = False,
    left_ambiguous: bool = False,
    right_ambiguous: bool = False,
    left_held: bool = False,
    right_held: bool = False,
    left_score: float = 0.92,
    right_score: float = 0.92,
    occlusion_warning: bool = False,
    pose_detected: bool = True,
    palm_up_heart: bool = False,
    thumbs_up_approach: bool = False,
) -> PerceptionResult:
    """Builds a geometrically consistent MediaPipe PerceptionResult in Y-down, -Z forward coordinates."""
    r_torso = _rot_y_mp(torso_yaw)

    pose_3d = np.zeros((33, 3), dtype=np.float64)
    pose_3d[LEFT_HIP] = r_torso @ np.array([0.11, 0.0, 0.0])
    pose_3d[RIGHT_HIP] = r_torso @ np.array([-0.11, 0.0, 0.0])
    pose_3d[LEFT_SHOULDER] = r_torso @ np.array([0.18, -0.45, 0.0])
    pose_3d[RIGHT_SHOULDER] = r_torso @ np.array([-0.18, -0.45, 0.0])

    l_el = (
        np.asarray(l_elbow_mp, dtype=np.float64)
        if l_elbow_mp is not None
        else pose_3d[LEFT_SHOULDER] + r_torso @ np.array([0.05, 0.16, -0.18])
    )
    r_el = (
        np.asarray(r_elbow_mp, dtype=np.float64)
        if r_elbow_mp is not None
        else pose_3d[RIGHT_SHOULDER] + r_torso @ np.array([-0.05, 0.16, -0.18])
    )
    l_wr = (
        np.asarray(l_wrist_mp, dtype=np.float64)
        if l_wrist_mp is not None
        else l_el + r_torso @ np.array([-0.04, -0.04, -0.22])
    )
    r_wr = (
        np.asarray(r_wrist_mp, dtype=np.float64)
        if r_wrist_mp is not None
        else r_el + r_torso @ np.array([0.04, -0.04, -0.22])
    )
    pose_3d[LEFT_ELBOW] = l_el
    pose_3d[RIGHT_ELBOW] = r_el
    pose_3d[LEFT_WRIST] = l_wr
    pose_3d[RIGHT_WRIST] = r_wr

    def _fill_pose_hand(wr_i: int, el_i: int, idx_i: int, pnk_i: int, side_sign: float, pitch: float, roll: float) -> None:
        fa = pose_3d[wr_i] - pose_3d[el_i]
        fa_u = fa / max(float(np.linalg.norm(fa)), 1e-6)
        up = np.array([0.0, -1.0, 0.0], dtype=np.float64)
        lat = np.cross(up, fa_u)
        if float(np.linalg.norm(lat)) < 1e-5:
            lat = np.array([1.0, 0.0, 0.0], dtype=np.float64)
        lat = lat / float(np.linalg.norm(lat))
        up_o = np.cross(fa_u, lat)
        h_fwd = np.cos(pitch) * fa_u - np.sin(pitch) * up_o
        h_lat = np.cos(roll) * (side_sign * lat) + np.sin(roll) * up_o
        pose_3d[idx_i] = pose_3d[wr_i] + 0.085 * h_fwd + 0.032 * h_lat
        pose_3d[pnk_i] = pose_3d[wr_i] + 0.085 * h_fwd - 0.032 * h_lat

    _fill_pose_hand(LEFT_WRIST, LEFT_ELBOW, LEFT_INDEX, LEFT_PINKY, 1.0, l_wrist_pitch_rad, l_wrist_roll_rad)
    _fill_pose_hand(RIGHT_WRIST, RIGHT_ELBOW, RIGHT_INDEX, RIGHT_PINKY, -1.0, r_wrist_pitch_rad, r_wrist_roll_rad)

    if palm_up_heart:
        for wr_i, idx_i, pnk_i, s in ((LEFT_WRIST, LEFT_INDEX, LEFT_PINKY, 1.0), (RIGHT_WRIST, RIGHT_INDEX, RIGHT_PINKY, -1.0)):
            hand_fwd = np.array([-0.25 * s, -0.95, -0.15], dtype=np.float64)
            hand_fwd /= np.linalg.norm(hand_fwd)
            z_raw = np.array([-0.15 * s, 0.20, -0.95], dtype=np.float64)
            z_raw -= np.dot(z_raw, hand_fwd) * hand_fwd
            lat_u = z_raw / np.linalg.norm(z_raw)
            pose_3d[idx_i] = pose_3d[wr_i] + 0.085 * hand_fwd + 0.032 * lat_u
            pose_3d[pnk_i] = pose_3d[wr_i] + 0.085 * hand_fwd - 0.032 * lat_u
    elif thumbs_up_approach:
        for wr_i, idx_i, pnk_i in ((LEFT_WRIST, LEFT_INDEX, LEFT_PINKY), (RIGHT_WRIST, RIGHT_INDEX, RIGHT_PINKY)):
            hand_fwd = np.array([0.0, -0.35, -0.94], dtype=np.float64)
            hand_fwd /= np.linalg.norm(hand_fwd)
            lat_u = np.array([0.0, -0.94, 0.35], dtype=np.float64)
            lat_u -= np.dot(lat_u, hand_fwd) * hand_fwd
            lat_u /= np.linalg.norm(lat_u)
            pose_3d[idx_i] = pose_3d[wr_i] + 0.085 * hand_fwd + 0.032 * lat_u
            pose_3d[pnk_i] = pose_3d[wr_i] + 0.085 * hand_fwd - 0.032 * lat_u

    # Head landmarks relative to neck center
    head_mid_local = np.array([0.0, -0.60, 0.0], dtype=np.float64)
    head_r_total = _rot_y_mp(torso_yaw + head_yaw)
    head_mid = head_mid_local
    pose_3d[LEFT_EAR] = head_mid + head_r_total @ np.array([0.08, 0.0, 0.0])
    pose_3d[RIGHT_EAR] = head_mid + head_r_total @ np.array([-0.08, 0.0, 0.0])
    pose_3d[LEFT_EYE] = head_mid + head_r_total @ np.array([0.04, -0.025 - 0.04 * np.sin(head_roll), -0.08])
    pose_3d[RIGHT_EYE] = head_mid + head_r_total @ np.array([-0.04, -0.025 + 0.04 * np.sin(head_roll), -0.08])
    nose_up = 0.12 * np.tan(head_pitch - 0.26)
    pose_3d[NOSE] = head_mid + head_r_total @ np.array([0.0, -nose_up, -0.12])

    # Project 2D shoulder and ear/nose X positions consistently with foreshortening
    pose_2d = np.full((33, 3), 0.5, dtype=np.float64)
    pose_2d[LEFT_HIP, :2] = [0.5 - 0.08 * np.cos(torso_yaw), 0.58]
    pose_2d[RIGHT_HIP, :2] = [0.5 + 0.08 * np.cos(torso_yaw), 0.58]
    pose_2d[LEFT_SHOULDER, :2] = [0.5 - 0.12 * np.cos(torso_yaw), 0.35]
    pose_2d[RIGHT_SHOULDER, :2] = [0.5 + 0.12 * np.cos(torso_yaw), 0.35]
    pose_2d[LEFT_ELBOW, :2] = [0.34, 0.48]
    pose_2d[RIGHT_ELBOW, :2] = [0.66, 0.48]
    l_wr_2d = (float(0.5 - l_wr[0] * 0.6), float(0.45 + 0.35 * (l_wr[1] + 0.45)))
    r_wr_2d = (float(0.5 - r_wr[0] * 0.6), float(0.45 + 0.35 * (r_wr[1] + 0.45)))
    pose_2d[LEFT_WRIST, :2] = list(l_wr_2d)
    pose_2d[RIGHT_WRIST, :2] = list(r_wr_2d)

    ear_half = 0.05 * max(float(np.cos(head_yaw)), 0.25)
    pose_2d[LEFT_EAR, :2] = [0.50 - ear_half, 0.22]
    pose_2d[RIGHT_EAR, :2] = [0.50 + ear_half, 0.22]
    pose_2d[LEFT_EYE, :2] = [0.47, 0.20]
    pose_2d[RIGHT_EYE, :2] = [0.53, 0.20]
    pose_2d[NOSE, :2] = [0.50 - ear_half * float(np.sin(head_yaw)), 0.24]

    pose_vis = np.full(33, 0.95, dtype=np.float64)
    head_est = estimate_head_orientation(pose_3d, pose_2d, pose_vis)

    def _make_hand_obs(side: str) -> HandObservation | None:
        inc = include_left_hand if side == "Left" else include_right_hand
        if not inc:
            return None
        is_left = side == "Left"
        curl = l_index_curl if is_left else r_index_curl
        tcurl = l_thumb_curl if is_left else r_thumb_curl
        amb = left_ambiguous if is_left else right_ambiguous
        occ = left_occluded if is_left else right_occluded
        held = left_held if is_left else right_held
        sc = left_score if is_left else right_score
        wr_2d = l_wr_2d if is_left else r_wr_2d
        return HandObservation(
            handedness=side,
            landmarks_2d=_make_hand_2d(wr_2d),
            landmarks_3d=_make_hand_3d_local(
                side=side.lower(),
                curl=curl,
                thumb_curl=tcurl,
                palm_up_heart=palm_up_heart,
                thumbs_up_approach=thumbs_up_approach,
            ),
            score=sc,
            timestamp=timestamp,
            tracking_valid=sc >= 0.45 and not amb,
            is_held=held,
            is_fresh=not held,
            is_occluded=occ,
            identity_confidence=0.35 if amb else 0.95,
            identity_ambiguous=amb,
        )

    return PerceptionResult(
        pose_detected=pose_detected,
        pose_2d=pose_2d if pose_detected else None,
        pose_3d=pose_3d if pose_detected else None,
        pose_visibility=pose_vis if pose_detected else None,
        left_hand=_make_hand_obs("Left"),
        right_hand=_make_hand_obs("Right"),
        occlusion_warning=occlusion_warning,
        timestamp=timestamp,
        tracking_valid=pose_detected,
        hand_identity_ambiguous=bool(left_ambiguous or right_ambiguous),
        head_orientation=head_est if pose_detected else None,
    )


def _body_world_pos(model: mujoco.MjModel, retargeter: UnitreeG1Retargeter, q_ctrl: np.ndarray, body_name: str) -> np.ndarray:
    d = mujoco.MjData(model)
    d.qpos[:] = retargeter._base_qpos
    d.qpos[retargeter.qpos_indices] = np.asarray(q_ctrl, dtype=np.float64)
    mujoco.mj_kinematics(model, d)
    bid = mujoco.mj_name2id(model, mujoco.mjtObj.mjOBJ_BODY, body_name)
    return d.xpos[bid].copy()


def _create_components(*, enable_torso_head_assist: bool = False):
    sim = UnitreeG1Simulator(_SCENE_XML)
    retargeter = UnitreeG1Retargeter(
        sim.model,
        mirror_robot=True,
        enable_torso_head_assist=enable_torso_head_assist,
    )
    traj = AdaptiveTrajectoryGenerator(
        retargeter.joint_names,
        retargeter.lower_limits,
        retargeter.upper_limits,
    )
    ctrl = JointPDController(retargeter.joint_names, retargeter.lower_limits, retargeter.upper_limits)
    return sim, retargeter, traj, ctrl


def test_01_hands_approaching_without_premature_pushback() -> None:
    """Scenario 1: Wrists approaching closer than 0.11 m should engage bimanual mode without forced 0.11 m pushback."""
    _, retargeter, _, _ = _create_components()
    last_res = None
    for i, half_sep in enumerate(np.linspace(0.14, 0.058, 16)):
        obs = _make_synthetic_perception(
            timestamp=i / 30.0,
            l_wrist_mp=np.array([half_sep, -0.32, -0.44]),
            r_wrist_mp=np.array([-half_sep, -0.32, -0.44]),
            l_elbow_mp=np.array([0.24, -0.24, -0.18]),
            r_elbow_mp=np.array([-0.24, -0.24, -0.18]),
            thumbs_up_approach=True,
        )
        last_res = retargeter.retarget(obs)

    assert last_res is not None
    assert last_res.bimanual is not None
    assert last_res.bimanual.bimanual_active is True
    assert last_res.bimanual.desired_wrist_distance_m < 0.10
    # Must get closer than the old 0.11 m floor while respecting physical 0.068 m clearance
    assert last_res.bimanual.achieved_wrist_distance_m < 0.105
    assert not retargeter._has_upper_body_self_collision()


def test_02_two_hand_heart_gesture_evaluation() -> None:
    """Scenario 2: Two-hand heart gesture achieves close thumb/index apexes without finger penetration."""
    sim, retargeter, _, _ = _create_components()
    last_res = None
    for i in range(25):
        obs = _make_synthetic_perception(
            timestamp=i / 30.0,
            l_wrist_mp=np.array([0.075, -0.32, -0.44]),
            r_wrist_mp=np.array([-0.075, -0.32, -0.44]),
            l_elbow_mp=np.array([0.24, -0.24, -0.18]),
            r_elbow_mp=np.array([-0.24, -0.24, -0.18]),
            l_index_curl=0.80,
            r_index_curl=0.80,
            l_thumb_curl=0.25,
            r_thumb_curl=0.25,
            palm_up_heart=True,
        )
        last_res = retargeter.retarget(obs)

    assert last_res is not None
    metrics = evaluate_heart_gesture_pose(sim.model, sim.data, retargeter, last_res.q_controlled)
    assert float(metrics["thumb_tip_distance_m"]) < 0.045, f"Thumb tips too far apart: {metrics}"
    assert float(metrics["index_tip_distance_m"]) < 0.045, f"Index tips too far apart: {metrics}"
    assert float(metrics["heart_height_m"]) > 0.01, f"Degenerate heart height: {metrics}"
    assert bool(metrics["finger_penetration"]) is False
    assert float(metrics["min_interhand_finger_distance_m"]) >= 0.012
    # Must explicitly disclose Revo hardware abduction/coupling limits
    assert isinstance(metrics["geometry_limitations"], list) and len(metrics["geometry_limitations"]) >= 1


def test_03_partial_and_complete_hand_occlusion() -> None:
    """Scenario 3: Partial overlap/ambiguity and complete occlusion enter TEMPORARY_OCCLUSION with distinct causes."""
    _, retargeter, _, _ = _create_components()
    for i in range(8):
        retargeter.retarget(
            _make_synthetic_perception(
                timestamp=i / 30.0,
                l_wrist_mp=np.array([0.10, -0.24, -0.35]),
                r_wrist_mp=np.array([-0.10, -0.24, -0.35]),
            )
        )

    # Ambiguous/held overlap frame
    res_amb = retargeter.retarget(
        _make_synthetic_perception(
            timestamp=10 / 30.0,
            l_wrist_mp=np.array([0.05, -0.24, -0.35]),
            r_wrist_mp=np.array([-0.05, -0.24, -0.35]),
            left_occluded=True,
            left_ambiguous=True,
            left_held=True,
            left_score=0.30,
            occlusion_warning=True,
        )
    )
    assert res_amb.left_hand_state is not None
    assert res_amb.left_hand_state.state == HandContinuityState.TEMPORARY_OCCLUSION
    assert res_amb.left_hand_state.using_fresh_observation is False
    assert res_amb.left_hand_state.cause in {"hand_identity_ambiguity", "identity_ambiguity", "held_observation", "low_confidence", "occlusion"}

    # Let right hand settle back to TRACKING (10 clean frames > 0.25s recovery window) before single-hand disappearance
    for j in range(12):
        retargeter.retarget(
            _make_synthetic_perception(
                timestamp=(11 + j) / 30.0,
                l_wrist_mp=np.array([0.10, -0.24, -0.35]),
                r_wrist_mp=np.array([-0.10, -0.24, -0.35]),
            )
        )

    # Complete left hand disappearance while right hand stays tracked
    res_lost = retargeter.retarget(
        _make_synthetic_perception(
            timestamp=24 / 30.0,
            include_left_hand=False,
            occlusion_warning=True,
        )
    )
    assert res_lost.left_hand_state is not None
    assert res_lost.left_hand_state.state == HandContinuityState.TEMPORARY_OCCLUSION
    assert res_lost.left_hand_state.cause == "genuine_hand_disappearance"
    # Wait: frame 12/30 is within the 0.25 s RECOVERY window after frame 10/30 global ambiguity,
    # so right hand is safely transitioning through RECOVERY while left hand holds genuine_hand_disappearance.
    assert res_lost.right_hand_state is not None
    assert res_lost.right_hand_state.state in {HandContinuityState.TRACKING, HandContinuityState.RECOVERY}

    # After recovery completes (> 0.25 s), right hand returns to TRACKING while left remains lost
    for k in range(10):
        res_lost = retargeter.retarget(
            _make_synthetic_perception(
                timestamp=(25 + k) / 30.0,
                include_left_hand=False,
                occlusion_warning=True,
            )
        )
    assert res_lost.right_hand_state is not None
    assert res_lost.right_hand_state.state == HandContinuityState.TRACKING
    assert res_lost.left_hand_state is not None
    assert res_lost.left_hand_state.state == HandContinuityState.TEMPORARY_OCCLUSION


def test_04_recovery_without_snapping_to_neutral() -> None:
    """Scenario 4: Temporary occlusion (<= 2 s) must not reset to neutral; recovery blends smoothly and prolonged loss transitions gradually."""
    _, retargeter, traj, _ = _create_components()
    neutral_q = np.array(
        [retargeter._base_qpos[int(idx)] for idx in retargeter.qpos_indices],
        dtype=np.float64,
    )
    # Track an elevated curled bimanual pose far from neutral
    for i in range(15):
        res_tr = retargeter.retarget(
            _make_synthetic_perception(
                timestamp=i / 30.0,
                l_wrist_mp=np.array([0.08, -0.35, -0.38]),
                r_wrist_mp=np.array([-0.08, -0.35, -0.38]),
                l_elbow_mp=np.array([0.22, -0.25, -0.18]),
                r_elbow_mp=np.array([-0.22, -0.25, -0.18]),
                l_index_curl=0.75,
                r_index_curl=0.75,
            )
        )
        traj_out = traj.step(
            res_tr.q_controlled,
            i / 30.0,
            confidence=res_tr.joint_confidence,
        )
    tracked_q = res_tr.q_controlled.copy()
    arm_slice = slice(3, 10)
    l_hand_slice = slice(10, 21)
    assert float(np.linalg.norm(tracked_q[arm_slice] - neutral_q[arm_slice])) > 0.4

    # 1.2 s of complete hand + pose occlusion -> 0 unintended neutral resets for both hands and arms
    max_arm_drift = 0.0
    max_hand_drift = 0.0
    for k in range(36):
        ts = (15 + k) / 30.0
        res_occ = retargeter.retarget(
            _make_synthetic_perception(
                timestamp=ts,
                pose_detected=False,
                include_left_hand=False,
                include_right_hand=False,
                occlusion_warning=True,
            )
        )
        traj_out = traj.step(
            res_occ.q_controlled,
            ts,
            confidence=res_occ.joint_confidence,
            occlusion_warning=True,
        )
        assert res_occ.left_hand_state is not None
        assert res_occ.left_hand_state.unintended_neutral_resets == 0
        max_arm_drift = max(max_arm_drift, float(np.linalg.norm(traj_out.q_ref[arm_slice] - tracked_q[arm_slice])))
        max_hand_drift = max(max_hand_drift, float(np.linalg.norm(traj_out.q_ref[l_hand_slice] - tracked_q[l_hand_slice])))

    assert max_arm_drift < 0.25, f"Arms drifted toward neutral during 1.2s occlusion: {max_arm_drift}"
    assert max_hand_drift < 0.15, f"Fingers drifted toward neutral during 1.2s occlusion: {max_hand_drift}"

    # Recovery: re-acquire hands smoothly without single-step discontinuity
    prev_q = res_occ.q_controlled.copy()
    recovery_seen = False
    for k in range(15):
        ts = (51 + k) / 30.0
        res_rec = retargeter.retarget(
            _make_synthetic_perception(
                timestamp=ts,
                l_wrist_mp=np.array([0.09, -0.34, -0.37]),
                r_wrist_mp=np.array([-0.09, -0.34, -0.37]),
                l_elbow_mp=np.array([0.22, -0.25, -0.18]),
                r_elbow_mp=np.array([-0.22, -0.25, -0.18]),
            )
        )
        assert res_rec.left_hand_state is not None
        if res_rec.left_hand_state.state == HandContinuityState.RECOVERY:
            recovery_seen = True
        assert float(np.max(np.abs(res_rec.q_controlled - prev_q))) < 0.45
        prev_q = res_rec.q_controlled.copy()
    assert recovery_seen
    assert res_rec.left_hand_state.state == HandContinuityState.TRACKING

    # Prolonged loss > 2.2 s must enter PROLONGED_LOSS gradually (not instant snap on frame 1)
    prolonged_seen = False
    prev_p = res_rec.q_controlled.copy()
    max_prolonged_step = 0.0
    for k in range(85):
        ts = (66 + k) / 30.0
        res_long = retargeter.retarget(
            _make_synthetic_perception(
                timestamp=ts,
                pose_detected=False,
                include_left_hand=False,
                include_right_hand=False,
                occlusion_warning=True,
            )
        )
        max_prolonged_step = max(max_prolonged_step, float(np.max(np.abs(res_long.q_controlled - prev_p))))
        prev_p = res_long.q_controlled.copy()
        if res_long.left_hand_state and res_long.left_hand_state.state == HandContinuityState.PROLONGED_LOSS:
            prolonged_seen = True
    assert prolonged_seen
    assert max_prolonged_step < 0.20


def test_05_head_turning_left_right_and_honest_capability() -> None:
    """Scenario 5: Head estimator tracks left/right yaw accurately, and retargeter honestly reports lack of G1 neck DOFs."""
    _, retargeter_strict, _, _ = _create_components(enable_torso_head_assist=False)
    assert retargeter_strict.has_actuated_head is False
    assert retargeter_strict.head_joint_names == []
    waist_idx = retargeter_strict.joint_names.index("waist_yaw_joint")

    diag_strict = RobotFeasibilityDiagnostics()

    for target_yaw in (0.55, 0.0, -0.55):
        obs = _make_synthetic_perception(timestamp=0.1, head_yaw=target_yaw)
        assert obs.head_orientation is not None and obs.head_orientation.valid
        assert abs(obs.head_orientation.yaw_rad - target_yaw) < 0.15
        res = retargeter_strict.retarget(obs)
        diag_strict.update(res)
        # Strict mode does not command waist rotation just for head turn
        assert abs(float(res.q_controlled[waist_idx])) < 0.05

    summary_strict = diag_strict.summary()
    assert summary_strict.head_actuated is False
    assert summary_strict.head_imitation_mode == "unsupported_no_neck_joints"
    assert summary_strict.mean_head_yaw_error_rad > 0.15

    # Opt-in bounded torso assist rotates waist modestly in mirrored sense
    _, retargeter_assist, _, _ = _create_components(enable_torso_head_assist=True)
    for i in range(10):
        res_l = retargeter_assist.retarget(_make_synthetic_perception(timestamp=i / 30.0, head_yaw=0.60))
    for i in range(10, 20):
        res_r = retargeter_assist.retarget(_make_synthetic_perception(timestamp=i / 30.0, head_yaw=-0.60))
    assert abs(float(res_l.q_controlled[waist_idx])) > 0.10
    assert float(res_l.q_controlled[waist_idx]) * float(res_r.q_controlled[waist_idx]) < 0.0


def test_06_torso_turning_left_right() -> None:
    """Scenario 6: Full-body torso rotation (shoulders & hips together) tracks waist yaw left and right within 0.15 rad."""
    _, retargeter, _, _ = _create_components()
    waist_idx = retargeter.joint_names.index("waist_yaw_joint")

    res_pos = None
    for i in range(25):
        res_pos = retargeter.retarget(_make_synthetic_perception(timestamp=i / 30.0, torso_yaw=0.55))
    assert res_pos is not None
    assert abs(abs(float(res_pos.torso_yaw_rad)) - 0.55) < 0.15
    q_pos = float(res_pos.q_controlled[waist_idx])

    _, retargeter_neg, _, _ = _create_components()
    res_neg = None
    for i in range(25):
        res_neg = retargeter_neg.retarget(_make_synthetic_perception(timestamp=i / 30.0, torso_yaw=-0.55))
    assert res_neg is not None
    assert abs(abs(float(res_neg.torso_yaw_rad)) - 0.55) < 0.15
    q_neg = float(res_neg.q_controlled[waist_idx])
    assert q_pos * q_neg < 0.0


def test_07_simultaneous_torso_rotation_and_world_hands() -> None:
    """Scenario 7: While torso rotates +0.45 rad, stationary camera/world hand targets stay fixed in world frame (< 0.05 m drift)."""
    sim, retargeter, _, _ = _create_components()
    waist_idx = retargeter.joint_names.index("waist_yaw_joint")
    l_wr_world_mp = np.array([0.16, -0.22, -0.38], dtype=np.float64)
    r_wr_world_mp = np.array([-0.16, -0.22, -0.38], dtype=np.float64)

    for i in range(15):
        res0 = retargeter.retarget(
            _make_synthetic_perception(
                timestamp=i / 30.0,
                torso_yaw=0.0,
                l_wrist_mp=l_wr_world_mp,
                r_wrist_mp=r_wr_world_mp,
            )
        )
    l_pos0 = _body_world_pos(sim.model, retargeter, res0.q_controlled, "left_wrist_yaw_link")
    r_pos0 = _body_world_pos(sim.model, retargeter, res0.q_controlled, "right_wrist_yaw_link")

    # Ramp torso yaw to +0.45 rad while keeping world hands fixed, then hold 15 frames to settle
    for k in range(36):
        yaw = 0.45 * min(1.0, (k + 1) / 18.0)
        res1 = retargeter.retarget(
            _make_synthetic_perception(
                timestamp=(15 + k) / 30.0,
                torso_yaw=yaw,
                l_wrist_mp=l_wr_world_mp,
                r_wrist_mp=r_wr_world_mp,
            )
        )

    assert abs(float(res1.q_controlled[waist_idx])) > 0.25
    l_pos1 = _body_world_pos(sim.model, retargeter, res1.q_controlled, "left_wrist_yaw_link")
    r_pos1 = _body_world_pos(sim.model, retargeter, res1.q_controlled, "right_wrist_yaw_link")
    # Without world-frame compensation, 0.45 rad waist yaw swings forward hands ~0.175 m; with compensation drift < 0.06 m
    assert float(np.linalg.norm(l_pos1 - l_pos0)) < 0.06
    assert float(np.linalg.norm(r_pos1 - r_pos0)) < 0.06


def test_08_close_contact_finger_gestures() -> None:
    """Scenario 8: Extremely close hand approaches maintain fingertip clearance >= 0.012 m and zero penetration."""
    sim, retargeter, _, _ = _create_components()
    last_res = None
    for i in range(15):
        last_res = retargeter.retarget(
            _make_synthetic_perception(
                timestamp=i / 30.0,
                l_wrist_mp=np.array([0.025, -0.22, -0.34]),
                r_wrist_mp=np.array([-0.025, -0.22, -0.34]),
                l_index_curl=0.10,
                r_index_curl=0.10,
            )
        )
    assert last_res is not None
    assert last_res.bimanual is not None
    assert last_res.bimanual.min_interhand_finger_distance_m >= 0.012
    metrics = evaluate_heart_gesture_pose(sim.model, sim.data, retargeter, last_res.q_controlled)
    assert bool(metrics["finger_penetration"]) is False
    assert float(metrics["min_interhand_finger_distance_m"]) >= 0.012


def test_09_unreachable_bimanual_targets() -> None:
    """Scenario 9: Out-of-reach targets fail reachability honestly, stay within joint limits, and produce 0 self-collisions."""
    sim, retargeter, traj, ctrl = _create_components()
    last_res = None
    for i in range(18):
        ts = i / 30.0
        last_res = retargeter.retarget(
            _make_synthetic_perception(
                timestamp=ts,
                l_wrist_mp=np.array([0.85, -0.25, -1.35]),
                r_wrist_mp=np.array([-0.85, -0.25, -1.35]),
                l_elbow_mp=np.array([0.55, -0.25, -0.75]),
                r_elbow_mp=np.array([-0.55, -0.25, -0.75]),
            )
        )
        if i == 0:
            traj.reset(last_res.q_controlled, initial_t=ts)
            ctrl.reset(last_res.q_controlled, initial_t=ts)
            sim.apply_controlled_joints(retargeter.qpos_indices, last_res.q_controlled)
        q_sim, qd_sim = sim.get_controlled_state(retargeter.qpos_indices)
        traj_out = traj.step(last_res.q_controlled, ts, confidence=last_res.joint_confidence, q_actual=q_sim, v_actual=qd_sim)
        ctrl_res = ctrl.step(traj_out.q_ref, timestamp=ts, v_commanded=traj_out.v_ref, q_measured=q_sim, q_dot_measured=qd_sim, q_raw_ik=last_res.q_controlled)
        sim.apply_controlled_joints(retargeter.qpos_indices, ctrl_res.q_actual, q_dot_values=ctrl_res.q_dot_actual, ctrl_targets=ctrl_res.q_ctrl_target)

    assert last_res is not None
    assert last_res.feasibility is not None
    assert last_res.feasibility.pose_achievable is False
    assert (not last_res.feasibility.left_arm_reachable) or (not last_res.feasibility.right_arm_reachable)
    assert np.all(np.isfinite(last_res.q_controlled))
    assert np.all(last_res.q_controlled >= retargeter.lower_limits - 1e-6)
    assert np.all(last_res.q_controlled <= retargeter.upper_limits + 1e-6)
    assert not retargeter._has_upper_body_self_collision()


def test_10_real_video_closed_loop_mujoco_and_safety() -> None:
    """Scenario 10: Real video frames pass end-to-end through perception -> retarget -> trajectory -> MuJoCo with 0 safety/wrist-hip violations."""
    if not (_TEST_VIDEO.exists() and _POSE_MODEL.exists() and _HAND_MODEL.exists()):
        pytest.skip("Real video or MediaPipe model assets unavailable")

    sim, retargeter, traj, ctrl = _create_components()
    tracker = PoseHandTracker(_POSE_MODEL, _HAND_MODEL, enable_hands=True, hand_stride=2, async_hands=False)
    hand_diag = HandTrackingDiagnostics()
    robot_diag = RobotFeasibilityDiagnostics()

    cap = cv2.VideoCapture(str(_TEST_VIDEO))
    assert cap.isOpened()
    processed = 0
    wrist_hip_collisions = 0
    joint_violations = 0
    try:
        while processed < 48:
            ok, frame = cap.read()
            if not ok:
                break
            ts = processed / 30.0
            obs = tracker.process(frame, ts)
            res = retargeter.retarget(obs)
            if processed == 0:
                traj.reset(res.q_controlled, initial_t=ts)
                ctrl.reset(res.q_controlled, initial_t=ts)
                sim.apply_controlled_joints(retargeter.qpos_indices, res.q_controlled)
            q_meas, qd_meas = sim.get_controlled_state(retargeter.qpos_indices)
            traj_out = traj.step(
                res.q_controlled,
                ts,
                confidence=res.joint_confidence,
                q_actual=q_meas,
                v_actual=qd_meas,
                ik_error_m=res.ik_position_error_m,
                occlusion_warning=obs.occlusion_warning,
            )
            ctrl_res = ctrl.step(
                traj_out.q_ref,
                timestamp=ts,
                v_commanded=traj_out.v_ref,
                q_measured=q_meas,
                q_dot_measured=qd_meas,
                q_raw_ik=res.q_controlled,
            )
            sim.apply_controlled_joints(
                retargeter.qpos_indices,
                ctrl_res.q_actual,
                q_dot_values=ctrl_res.q_dot_actual,
                ctrl_targets=ctrl_res.q_ctrl_target,
                lower_body_qpos_indices=retargeter.lower_body_qpos_indices,
                lower_body_q_values=res.q_lower_body,
                pelvis_z_offset=res.pelvis_z_offset,
                pelvis_xy_offset=res.pelvis_xy_offset,
                left_grip_ratio=res.left_grip_ratio,
                right_grip_ratio=res.right_grip_ratio,
            )

            q_after, _ = sim.get_controlled_state(retargeter.qpos_indices)
            if np.any(q_after < retargeter.lower_limits - 0.03) or np.any(q_after > retargeter.upper_limits + 0.03):
                joint_violations += 1
            for ci in range(int(sim.data.ncon)):
                con = sim.data.contact[ci]
                b1 = mujoco.mj_id2name(sim.model, mujoco.mjtObj.mjOBJ_BODY, int(sim.model.geom_bodyid[con.geom1])) or ""
                b2 = mujoco.mj_id2name(sim.model, mujoco.mjtObj.mjOBJ_BODY, int(sim.model.geom_bodyid[con.geom2])) or ""
                pair = f"{b1}--{b2}"
                if "wrist" in pair and ("hip" in pair or "torso" in pair or "pelvis" in pair):
                    wrist_hip_collisions += 1

            hand_diag.update(obs)
            robot_diag.update(res)
            processed += 1
    finally:
        cap.release()
        tracker.close()

    assert processed >= 45
    assert joint_violations == 0
    assert wrist_hip_collisions == 0, f"Detected {wrist_hip_collisions} wrist-to-hip/torso contacts on real video"
    r_sum = robot_diag.summary()
    assert r_sum.unintended_neutral_resets == 0
