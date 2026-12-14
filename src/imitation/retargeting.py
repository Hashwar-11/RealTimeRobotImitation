"""Human-to-Humanoid Task-Space Prioritized IK Retargeting with Joint-Limit Barrier & Singularity Damping."""

from __future__ import annotations

from dataclasses import dataclass, field
import math
import mujoco
import numpy as np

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
)


WAIST_JOINTS = [
    "waist_yaw_joint",
    "waist_roll_joint",
    "waist_pitch_joint",
]

LEFT_ARM_IK_JOINTS = [
    "left_shoulder_pitch_joint",
    "left_shoulder_roll_joint",
    "left_shoulder_yaw_joint",
    "left_elbow_joint",
]

LEFT_WRIST_JOINTS = [
    "left_wrist_roll_joint",
    "left_wrist_pitch_joint",
    "left_wrist_yaw_joint",
]

# Revo 5-Finger Hand (11 DoF per hand: 3 thumb + 2 index + 2 middle + 2 ring + 2 pinky)
LEFT_HAND_JOINTS = [
    "left_hand_thumb_0_joint",
    "left_hand_thumb_1_joint",
    "left_hand_thumb_2_joint",
    "left_hand_index_0_joint",
    "left_hand_index_1_joint",
    "left_hand_middle_0_joint",
    "left_hand_middle_1_joint",
    "left_hand_ring_0_joint",
    "left_hand_ring_1_joint",
    "left_hand_pinky_0_joint",
    "left_hand_pinky_1_joint",
]

RIGHT_ARM_IK_JOINTS = [
    "right_shoulder_pitch_joint",
    "right_shoulder_roll_joint",
    "right_shoulder_yaw_joint",
    "right_elbow_joint",
]

RIGHT_WRIST_JOINTS = [
    "right_wrist_roll_joint",
    "right_wrist_pitch_joint",
    "right_wrist_yaw_joint",
]

RIGHT_HAND_JOINTS = [
    "right_hand_thumb_0_joint",
    "right_hand_thumb_1_joint",
    "right_hand_thumb_2_joint",
    "right_hand_index_0_joint",
    "right_hand_index_1_joint",
    "right_hand_middle_0_joint",
    "right_hand_middle_1_joint",
    "right_hand_ring_0_joint",
    "right_hand_ring_1_joint",
    "right_hand_pinky_0_joint",
    "right_hand_pinky_1_joint",
]

LOWER_BODY_BALANCE_JOINTS = [
    "left_hip_pitch_joint",
    "left_hip_roll_joint",
    "left_hip_yaw_joint",
    "left_knee_joint",
    "left_ankle_pitch_joint",
    "left_ankle_roll_joint",
    "right_hip_pitch_joint",
    "right_hip_roll_joint",
    "right_hip_yaw_joint",
    "right_knee_joint",
    "right_ankle_pitch_joint",
    "right_ankle_roll_joint",
]

CONTROLLED_JOINTS = (
    WAIST_JOINTS
    + LEFT_ARM_IK_JOINTS
    + LEFT_WRIST_JOINTS
    + LEFT_HAND_JOINTS
    + RIGHT_ARM_IK_JOINTS
    + RIGHT_WRIST_JOINTS
    + RIGHT_HAND_JOINTS
)


def _safe_normalize(v: np.ndarray, fallback: np.ndarray) -> np.ndarray:
    norm = float(np.linalg.norm(v))
    if norm < 1e-6 or not np.isfinite(norm):
        return fallback.copy()
    return v / norm


def _joint_bend_angle(a: np.ndarray, b: np.ndarray, c: np.ndarray) -> float:
    """Returns bend angle in radians (0 = straight, pi = fully folded back) at joint b."""
    v1 = _safe_normalize(b - a, np.array([1.0, 0.0, 0.0]))
    v2 = _safe_normalize(c - b, np.array([1.0, 0.0, 0.0]))
    cos_ang = float(np.clip(np.dot(v1, v2), -1.0, 1.0))
    return math.acos(cos_ang)


def _compute_human_body_frame(
    pose_3d: np.ndarray,
    pose_visibility: np.ndarray | None = None,
) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    """Constructs a gravity-stabilized orthonormal torso basis R_mp_from_body = [x_fwd, y_left, z_up]."""
    l_sh = pose_3d[LEFT_SHOULDER]
    r_sh = pose_3d[RIGHT_SHOULDER]
    l_hip = pose_3d[LEFT_HIP]
    r_hip = pose_3d[RIGHT_HIP]

    shoulder_center = 0.5 * (l_sh + r_sh)
    hip_center = 0.5 * (l_hip + r_hip)

    hip_conf = 1.0
    if pose_visibility is not None:
        hip_conf = float(np.clip(min(pose_visibility[LEFT_HIP], pose_visibility[RIGHT_HIP]), 0.0, 1.0))

    gravity_up = np.array([0.0, -1.0, 0.0], dtype=np.float64)
    if hip_conf < 0.55:
        z_up = gravity_up
    else:
        raw_up = _safe_normalize(shoulder_center - hip_center, gravity_up)
        w_hip = 0.55 * ((hip_conf - 0.55) / 0.45)
        z_up = _safe_normalize(w_hip * raw_up + (1.0 - w_hip) * gravity_up, gravity_up)

    y_left_raw = _safe_normalize(l_sh - r_sh, np.array([1.0, 0.0, 0.0]))
    x_fwd = _safe_normalize(np.cross(y_left_raw, z_up), np.array([0.0, 0.0, -1.0]))
    y_left = _safe_normalize(np.cross(z_up, x_fwd), y_left_raw)

    R_world_from_body = np.column_stack([x_fwd, y_left, z_up])
    return R_world_from_body, shoulder_center, hip_center


def _estimate_waist_angles(
    pose_3d: np.ndarray,
    pose_visibility: np.ndarray | None = None,
    swap_sides: bool = False,
) -> np.ndarray:
    """Estimates [waist_yaw, waist_roll, waist_pitch] with strict hip/shoulder confidence gating."""
    l_sh = pose_3d[LEFT_SHOULDER]
    r_sh = pose_3d[RIGHT_SHOULDER]
    l_hip = pose_3d[LEFT_HIP]
    r_hip = pose_3d[RIGHT_HIP]

    sh_conf = 1.0
    hip_conf = 1.0
    if pose_visibility is not None:
        sh_conf = float(np.clip(min(pose_visibility[LEFT_SHOULDER], pose_visibility[RIGHT_SHOULDER]), 0.0, 1.0))
        hip_conf = float(np.clip(min(pose_visibility[LEFT_HIP], pose_visibility[RIGHT_HIP]), 0.0, 1.0))

    if sh_conf < 0.50:
        return np.zeros(3, dtype=np.float64)

    sh_horiz = np.array([l_sh[0] - r_sh[0], l_sh[2] - r_sh[2]], dtype=np.float64)
    sh_angle = math.atan2(sh_horiz[1], sh_horiz[0])

    if hip_conf < 0.55:
        waist_yaw = float(np.clip(sh_angle * 0.55, -0.50, 0.50))
        if abs(waist_yaw) < 0.04:
            waist_yaw = 0.0
        if swap_sides:
            waist_yaw = -waist_yaw
        return np.array([waist_yaw, 0.0, 0.0], dtype=np.float64)

    gain = (hip_conf - 0.55) / 0.45
    hip_horiz = np.array([l_hip[0] - r_hip[0], l_hip[2] - r_hip[2]], dtype=np.float64)
    hip_angle = math.atan2(hip_horiz[1], hip_horiz[0])
    yaw_diff = math.atan2(math.sin(sh_angle - hip_angle), math.cos(sh_angle - hip_angle))
    waist_yaw = float(np.clip(yaw_diff * 0.70 * gain, -0.60, 0.60))

    shoulder_center = 0.5 * (l_sh + r_sh)
    hip_center = 0.5 * (l_hip + r_hip)
    torso = shoulder_center - hip_center
    up_component = max(-torso[1], 0.22)
    sh_dir = _safe_normalize(l_sh - r_sh, np.array([1.0, 0.0, 0.0]))
    fwd_dir = _safe_normalize(np.cross(sh_dir, np.array([0.0, -1.0, 0.0])), np.array([0.0, 0.0, -1.0]))

    lateral_lean = float(np.dot(torso, sh_dir))
    forward_lean = float(np.dot(torso, fwd_dir))

    waist_roll = float(np.clip(math.atan2(-lateral_lean, up_component) * 0.60 * gain, -0.30, 0.30))
    waist_pitch = float(np.clip(math.atan2(forward_lean, up_component) * 0.55 * gain, -0.25, 0.30))

    if swap_sides:
        waist_yaw = -waist_yaw
        waist_roll = -waist_roll

    return np.array([waist_yaw, waist_roll, waist_pitch], dtype=np.float64)


def _finger_curl_pair(pts: np.ndarray, mcp: int, pip: int, dip: int, tip: int) -> tuple[float, float]:
    """Computes normalized proximal (MCP) and distal (PIP+DIP) curl ratios in [0, 1] for one finger.

    Blends multi-segment long-chord bend angles (`HAND_WRIST->MCP->DIP`, `HAND_WRIST->MCP->TIP`,
    `MCP->PIP->TIP`, which have 2.5x-3.5x longer spatial baselines than single 1.5 cm phalanges
    while remaining 100% scale-invariant across hand sizes) with inter-phalanx angles.
    """
    mcp_ang = _joint_bend_angle(pts[HAND_WRIST], pts[mcp], pts[pip])
    pip_ang = _joint_bend_angle(pts[mcp], pts[pip], pts[dip])
    dip_ang = _joint_bend_angle(pts[pip], pts[dip], pts[tip])

    # Scale-invariant long-chord angles spanning 2 to 3 phalanges (4.5-8.4 cm baseline vs 1.5 cm single phalanx)
    chord_ang_prox = _joint_bend_angle(pts[HAND_WRIST], pts[mcp], pts[dip])
    chord_ang_full = _joint_bend_angle(pts[HAND_WRIST], pts[mcp], pts[tip])
    chord_ang_dist = _joint_bend_angle(pts[mcp], pts[pip], pts[tip])

    raw_c0 = float(np.clip((mcp_ang - 0.15) / 1.30, 0.0, 1.0))
    raw_c1 = float(np.clip(((pip_ang + 0.5 * dip_ang) - 0.20) / 1.75, 0.0, 1.0))
    long_c0 = float(np.clip((chord_ang_prox - 0.20) / 1.45, 0.0, 1.0))
    long_c1 = float(np.clip((0.55 * chord_ang_full + 0.45 * chord_ang_dist - 0.24) / 1.55, 0.0, 1.0))

    c0 = 0.35 * raw_c0 + 0.65 * long_c0
    c1 = 0.30 * raw_c1 + 0.70 * long_c1
    return float(np.clip(c0, 0.0, 1.0)), float(np.clip(c1, 0.0, 1.0))


def compute_hand_grip_aperture_and_curls(hand: HandObservation | None) -> tuple[float, np.ndarray]:
    """Computes kinematic grip closure indicator in [0=open, 1=closed] and 5-finger curl ratios."""
    if hand is None:
        return 0.0, np.zeros(5, dtype=np.float64)

    pts = hand.landmarks_3d
    idx_0, idx_1 = _finger_curl_pair(pts, INDEX_MCP, INDEX_PIP, INDEX_DIP, INDEX_TIP)
    mid_0, mid_1 = _finger_curl_pair(pts, MIDDLE_MCP, MIDDLE_PIP, MIDDLE_DIP, MIDDLE_TIP)
    rng_0, rng_1 = _finger_curl_pair(pts, RING_MCP, RING_PIP, RING_DIP, RING_TIP)
    pnk_0, pnk_1 = _finger_curl_pair(pts, PINKY_MCP, PINKY_PIP, PINKY_DIP, PINKY_TIP)

    thumb_mcp_ang = _joint_bend_angle(pts[THUMB_CMC], pts[THUMB_MCP], pts[THUMB_IP])
    thumb_ip_ang = _joint_bend_angle(pts[THUMB_MCP], pts[THUMB_IP], pts[THUMB_TIP])
    thumb_curl = float(np.clip(0.5 * ((thumb_mcp_ang - 0.12) / 1.05 + (thumb_ip_ang - 0.10) / 1.15), 0.0, 1.0))

    finger_curls = np.array(
        [
            thumb_curl,
            0.5 * (idx_0 + idx_1),
            0.5 * (mid_0 + mid_1),
            0.5 * (rng_0 + rng_1),
            0.5 * (pnk_0 + pnk_1),
        ],
        dtype=np.float64,
    )
    grip_closure = float(np.clip(np.mean(finger_curls), 0.0, 1.0))
    return grip_closure, finger_curls


def _compute_revo_5finger_hand_joints(hand: HandObservation | None, side: str) -> np.ndarray:
    """Maps 21-point 3D hand landmarks to Revo 5-finger 11 hand joints with anatomical tendon synergy."""
    if side == "left":
        neutral = np.array(
            [0.0, 0.25, 0.05, -0.05, -0.05, -0.05, -0.05, -0.05, -0.05, -0.05, -0.05],
            dtype=np.float64,
        )
    else:
        neutral = np.array(
            [0.0, -0.25, -0.05, 0.05, 0.05, 0.05, 0.05, 0.05, 0.05, 0.05, 0.05],
            dtype=np.float64,
        )

    if hand is None:
        return neutral

    pts = hand.landmarks_3d

    idx_0, idx_1 = _finger_curl_pair(pts, INDEX_MCP, INDEX_PIP, INDEX_DIP, INDEX_TIP)
    mid_0, mid_1 = _finger_curl_pair(pts, MIDDLE_MCP, MIDDLE_PIP, MIDDLE_DIP, MIDDLE_TIP)
    rng_0, rng_1 = _finger_curl_pair(pts, RING_MCP, RING_PIP, RING_DIP, RING_TIP)
    pnk_0, pnk_1 = _finger_curl_pair(pts, PINKY_MCP, PINKY_PIP, PINKY_DIP, PINKY_TIP)

    idx_1 = 0.78 * idx_1 + 0.22 * idx_0
    mid_1 = 0.78 * mid_1 + 0.22 * mid_0
    rng_1 = 0.75 * rng_1 + 0.25 * rng_0
    pnk_1 = 0.75 * pnk_1 + 0.25 * pnk_0

    rng_0 = 0.80 * rng_0 + 0.12 * mid_0 + 0.08 * pnk_0
    rng_1 = 0.80 * rng_1 + 0.12 * mid_1 + 0.08 * pnk_1
    pnk_0 = 0.82 * pnk_0 + 0.18 * rng_0
    pnk_1 = 0.82 * pnk_1 + 0.18 * rng_1

    thumb_mcp_ang = _joint_bend_angle(pts[THUMB_CMC], pts[THUMB_MCP], pts[THUMB_IP])
    thumb_ip_ang = _joint_bend_angle(pts[THUMB_MCP], pts[THUMB_IP], pts[THUMB_TIP])
    # Scale-invariant multi-segment thumb chords (`WRIST->CMC->TIP` and `CMC->MCP->TIP`, 4.2-5.8 cm baseline)
    th_long_1 = _joint_bend_angle(pts[HAND_WRIST], pts[THUMB_CMC], pts[THUMB_TIP])
    th_long_2 = _joint_bend_angle(pts[THUMB_CMC], pts[THUMB_MCP], pts[THUMB_TIP])

    raw_th1 = float(np.clip((thumb_mcp_ang - 0.12) / 1.05, 0.0, 1.0))
    raw_th2 = float(np.clip((thumb_ip_ang - 0.10) / 1.15, 0.0, 1.0))
    chord_th1 = float(np.clip((th_long_1 - 0.16) / 0.95, 0.0, 1.0))
    chord_th2 = float(np.clip((th_long_2 - 0.14) / 1.00, 0.0, 1.0))

    thumb_1_curl = float(np.clip(0.35 * raw_th1 + 0.65 * chord_th1, 0.0, 1.0))
    thumb_2_curl = float(np.clip(0.28 * raw_th2 + 0.72 * chord_th2, 0.0, 1.0))

    palm_width = max(float(np.linalg.norm(pts[INDEX_MCP] - pts[PINKY_MCP])), 0.04)
    tip_to_index = float(np.linalg.norm(pts[THUMB_TIP] - pts[INDEX_MCP])) / palm_width
    thumb_oppose = float(np.clip((1.35 - tip_to_index) / 0.95, -0.5, 1.0))

    if side == "left":
        return np.array(
            [
                np.clip(thumb_oppose * 0.75, -0.8, 0.8),
                np.clip(-0.15 + thumb_1_curl * 1.10, -0.65, 1.0),
                np.clip(thumb_2_curl * 1.60, 0.0, 1.70),
                np.clip(-idx_0 * 1.50, -1.55, 0.0),
                np.clip(-idx_1 * 1.65, -1.70, 0.0),
                np.clip(-mid_0 * 1.50, -1.55, 0.0),
                np.clip(-mid_1 * 1.65, -1.70, 0.0),
                np.clip(-rng_0 * 1.50, -1.55, 0.0),
                np.clip(-rng_1 * 1.65, -1.70, 0.0),
                np.clip(-pnk_0 * 1.50, -1.55, 0.0),
                np.clip(-pnk_1 * 1.65, -1.70, 0.0),
            ],
            dtype=np.float64,
        )
    else:
        return np.array(
            [
                np.clip(-thumb_oppose * 0.75, -0.8, 0.8),
                np.clip(0.15 - thumb_1_curl * 1.10, -1.0, 0.65),
                np.clip(-thumb_2_curl * 1.60, -1.70, 0.0),
                np.clip(idx_0 * 1.50, 0.0, 1.55),
                np.clip(idx_1 * 1.65, 0.0, 1.70),
                np.clip(mid_0 * 1.50, 0.0, 1.55),
                np.clip(mid_1 * 1.65, 0.0, 1.70),
                np.clip(rng_0 * 1.50, 0.0, 1.55),
                np.clip(rng_1 * 1.65, 0.0, 1.70),
                np.clip(pnk_0 * 1.50, 0.0, 1.55),
                np.clip(pnk_1 * 1.65, 0.0, 1.70),
            ],
            dtype=np.float64,
        )


def _estimate_wrist_angles_in_body_frame(
    pose_3d: np.ndarray,
    R_body_from_mp: np.ndarray,
    hand: HandObservation | None,
    elbow_idx: int,
    wrist_idx: int,
    index_idx: int,
    pinky_idx: int,
    side: str,
    prev_wrist_q: np.ndarray | None = None,
    wrist_conf: float = 1.0,
) -> tuple[np.ndarray, float]:
    """Estimates [wrist_roll, wrist_pitch, wrist_yaw] in the torso body frame and returns orientation error (rad).

    Fixes the previous world-frame bug by transforming forearm, hand-forward, and hand-lateral vectors
    into R_body_from_mp (+X forward, +Y left, +Z up) and fusing 21-point HandLandmarker palm basis
    when high-confidence hand observations are available.
    """
    if wrist_conf < 0.45:
        if prev_wrist_q is not None:
            return 0.90 * prev_wrist_q, 0.0
        return np.zeros(3, dtype=np.float64), 0.0

    forearm_body = _safe_normalize(
        R_body_from_mp @ (pose_3d[wrist_idx] - pose_3d[elbow_idx]),
        np.array([1.0, 0.0, 0.0]),
    )

    pose_hand_center = 0.5 * (pose_3d[index_idx] + pose_3d[pinky_idx])
    pose_fwd = _safe_normalize(R_body_from_mp @ (pose_hand_center - pose_3d[wrist_idx]), forearm_body)
    pose_lat = _safe_normalize(R_body_from_mp @ (pose_3d[index_idx] - pose_3d[pinky_idx]), np.array([0.0, 1.0, 0.0]))

    # Fuse detailed HandLandmarker MCP palm plane continuously across both observed and interleaved stride-held frames
    # Plateau `w_hand = 0.55` for `hand.score >= 0.65` so 0.94 stride score decay (0.88 -> 0.827) produces zero 15 Hz weight oscillation
    # Discount palm fusion when hand is occluded, identity-ambiguous, or experienced a large palm-basis flip
    hand_usable = (
        hand is not None
        and hand.score >= 0.40
        and not getattr(hand, "identity_ambiguous", False)
        and float(getattr(hand, "palm_orientation_jump_rad", 0.0)) < 1.10
    )
    if hand_usable and hand is not None:
        pts = hand.landmarks_3d
        hand_fwd_mp = 0.5 * (pts[INDEX_MCP] + pts[RING_MCP]) - pts[HAND_WRIST]
        hand_lat_mp = pts[INDEX_MCP] - pts[PINKY_MCP]
        hf_body = _safe_normalize(R_body_from_mp @ hand_fwd_mp, pose_fwd)
        hl_body = _safe_normalize(R_body_from_mp @ hand_lat_mp, pose_lat)
        occ_scale = 0.35 if getattr(hand, "is_occluded", False) else 1.0
        lm_conf_arr = getattr(hand, "landmark_confidence", None)
        palm_conf = (
            float(np.mean(lm_conf_arr[[HAND_WRIST, INDEX_MCP, MIDDLE_MCP, RING_MCP, PINKY_MCP]]))
            if lm_conf_arr is not None and len(lm_conf_arr) == 21
            else 1.0
        )
        w_hand = float(np.clip((hand.score - 0.35) / 0.30, 0.0, 1.0)) * 0.55 * occ_scale * float(np.clip(palm_conf, 0.2, 1.0))
        hand_fwd = _safe_normalize(w_hand * hf_body + (1.0 - w_hand) * pose_fwd, forearm_body)
        hand_lat = _safe_normalize(w_hand * hl_body + (1.0 - w_hand) * pose_lat, pose_lat)
    else:
        hand_fwd = pose_fwd
        hand_lat = pose_lat

    palm_normal = _safe_normalize(np.cross(hand_fwd, hand_lat), np.array([0.0, 0.0, 1.0]))
    if side == "right":
        palm_normal = -palm_normal

    ortho_dev = hand_fwd - float(np.dot(hand_fwd, forearm_body)) * forearm_body
    # In torso body frame, +Z is strictly UP
    ref_up = np.array([0.0, 0.0, 1.0], dtype=np.float64)
    ref_side = _safe_normalize(np.cross(ref_up, forearm_body), np.array([0.0, 1.0, 0.0]))
    ref_up_ortho = _safe_normalize(np.cross(forearm_body, ref_side), ref_up)

    pitch = float(np.clip(math.asin(np.clip(-np.dot(ortho_dev, ref_up_ortho), -0.85, 0.85)) * 0.72, -0.80, 0.80))
    yaw = float(np.clip(math.asin(np.clip(np.dot(ortho_dev, ref_side), -0.85, 0.85)) * 0.72, -0.70, 0.70))

    roll_y = float(np.dot(palm_normal, ref_up_ortho))
    roll_x = float(np.dot(palm_normal, ref_side))
    # Eliminate the +-pi atan2 branch-cut discontinuity that sits directly in neutral medial-facing palm posture (roll_x < 0, roll_y ~ 0)
    raw_angle = math.atan2(roll_y, abs(roll_x) + 0.35)
    if side == "right":
        yaw = -yaw
        raw_angle = -raw_angle

    roll = float(np.clip(raw_angle * 0.45, -0.85, 0.85))
    target_wrist = np.array([roll, pitch, yaw], dtype=np.float64)

    ori_err_rad = 0.0
    if prev_wrist_q is not None:
        raw_diff = target_wrist - prev_wrist_q
        abs_wdiff = np.abs(raw_diff)
        # Soft deadband (0.015 rad) + velocity-scaled smoothing on wrist orientation
        w_db = 0.015
        w_shrunk = np.sign(raw_diff) * np.maximum(0.0, abs_wdiff - w_db)
        w_alpha = np.clip(0.20 + 0.62 * np.clip(abs_wdiff / 0.14, 0.0, 1.0) * float(np.clip(wrist_conf, 0.4, 1.0)), 0.18, 0.82)
        delta = np.clip(w_alpha * w_shrunk, -0.14, 0.14)
        target_wrist = prev_wrist_q + delta
        ori_err_rad = float(np.linalg.norm(raw_diff - delta))

    return target_wrist, ori_err_rad


def _assess_wrist_orientation_feasibility(
    pose_3d: np.ndarray,
    R_body_from_mp: np.ndarray,
    hand: HandObservation | None,
    elbow_idx: int,
    wrist_idx: int,
    index_idx: int,
    pinky_idx: int,
    side: str,
    wrist_lo: np.ndarray,
    wrist_hi: np.ndarray,
    wrist_joint_names: list[str],
    wrist_conf: float = 1.0,
) -> tuple[bool, float, list[str], np.ndarray]:
    """Evaluates unconstrained human wrist orientation against actual robot wrist joint limits.

    Returns `(within_limits, adaptation_error_rad, violated_joint_names, unconstrained_wrist_rad)`.
    """
    if wrist_conf < 0.45:
        return True, 0.0, [], np.zeros(3, dtype=np.float64)

    forearm_body = _safe_normalize(
        R_body_from_mp @ (pose_3d[wrist_idx] - pose_3d[elbow_idx]),
        np.array([1.0, 0.0, 0.0]),
    )
    pose_hand_center = 0.5 * (pose_3d[index_idx] + pose_3d[pinky_idx])
    pose_fwd = _safe_normalize(R_body_from_mp @ (pose_hand_center - pose_3d[wrist_idx]), forearm_body)
    pose_lat = _safe_normalize(R_body_from_mp @ (pose_3d[index_idx] - pose_3d[pinky_idx]), np.array([0.0, 1.0, 0.0]))

    if (
        hand is not None
        and hand.score >= 0.40
        and not getattr(hand, "is_occluded", False)
        and not getattr(hand, "identity_ambiguous", False)
    ):
        pts = hand.landmarks_3d
        hf_body = _safe_normalize(R_body_from_mp @ (0.5 * (pts[INDEX_MCP] + pts[RING_MCP]) - pts[HAND_WRIST]), pose_fwd)
        hl_body = _safe_normalize(R_body_from_mp @ (pts[INDEX_MCP] - pts[PINKY_MCP]), pose_lat)
        hand_fwd = _safe_normalize(0.55 * hf_body + 0.45 * pose_fwd, forearm_body)
        hand_lat = _safe_normalize(0.55 * hl_body + 0.45 * pose_lat, pose_lat)
    else:
        hand_fwd = pose_fwd
        hand_lat = pose_lat

    palm_normal = _safe_normalize(np.cross(hand_fwd, hand_lat), np.array([0.0, 0.0, 1.0]))
    if side == "right":
        palm_normal = -palm_normal

    ref_up = np.array([0.0, 0.0, 1.0], dtype=np.float64)
    ref_side = _safe_normalize(np.cross(ref_up, forearm_body), np.array([0.0, 1.0, 0.0]))
    ref_up_ortho = _safe_normalize(np.cross(forearm_body, ref_side), ref_up)

    # Unconstrained anatomical wrist flexion/extension (pitch), ulnar/radial deviation (yaw), pronation/supination (roll)
    fwd_along = float(np.dot(hand_fwd, forearm_body))
    fwd_up = float(np.dot(hand_fwd, ref_up_ortho))
    fwd_side = float(np.dot(hand_fwd, ref_side))
    raw_pitch = math.atan2(-fwd_up, max(fwd_along, -0.95))
    raw_yaw = math.atan2(fwd_side, max(fwd_along, -0.95))
    raw_roll = math.atan2(float(np.dot(palm_normal, ref_up_ortho)), float(np.dot(palm_normal, ref_side)))
    if side == "right":
        raw_yaw = -raw_yaw
        raw_roll = -raw_roll

    unconstrained = np.array([raw_roll, raw_pitch, raw_yaw], dtype=np.float64)
    clamped = np.clip(unconstrained, wrist_lo, wrist_hi)
    diff = unconstrained - clamped
    violated = [
        name for name, d in zip(wrist_joint_names, diff) if abs(float(d)) > 0.05
    ]
    adaptation_rad = float(np.linalg.norm(diff))
    return (len(violated) == 0), adaptation_rad, violated, unconstrained


def _assess_revo_hand_feasibility(
    hand: HandObservation | None,
    side: str,
    hand_lo: np.ndarray,
    hand_hi: np.ndarray,
    hand_joint_names: list[str],
) -> tuple[bool, float, list[str], list[str]]:
    """Checks whether a 21-landmark human hand pose is reproducible by the 11-DoF Revo 5-finger hand.

    Detects:
    1. Dorsal finger hyper-extension (bending backwards past mechanical straight stop).
    2. Excessive inter-finger abduction/splay (Revo fingers have 1-axis flexion hinges and 0 abduction DoF).
    3. Uncoupled DIP-only flexion (DIP bent sharply while PIP is straight).
    4. Joint angles exceeding Revo's MuJoCo `jnt_range`.
    """
    if hand is None:
        return True, 0.0, [], []

    pts = hand.landmarks_3d
    if pts.shape != (21, 3) or not np.all(np.isfinite(pts)):
        return False, 1.0, [], [f"{side}_hand_invalid_landmarks"]

    reasons: list[str] = []
    violated_joints: list[str] = []
    adaptation_sq = 0.0

    # Construct palmar normal (fingers flex toward +palmar_normal, hyper-extend toward -palmar_normal)
    palm_fwd = _safe_normalize(0.5 * (pts[INDEX_MCP] + pts[RING_MCP]) - pts[HAND_WRIST], np.array([0.0, 1.0, 0.0]))
    palm_lat = _safe_normalize(pts[INDEX_MCP] - pts[PINKY_MCP], np.array([1.0, 0.0, 0.0]))
    palm_normal = _safe_normalize(np.cross(palm_lat, palm_fwd), np.array([0.0, 0.0, 1.0]))
    if side == "right":
        palm_normal = -palm_normal

    fingers = (
        ("index", INDEX_MCP, INDEX_PIP, INDEX_DIP, INDEX_TIP),
        ("middle", MIDDLE_MCP, MIDDLE_PIP, MIDDLE_DIP, MIDDLE_TIP),
        ("ring", RING_MCP, RING_PIP, RING_DIP, RING_TIP),
        ("pinky", PINKY_MCP, PINKY_PIP, PINKY_DIP, PINKY_TIP),
    )

    prox_dirs: list[np.ndarray] = []
    hyper_ext_detected = False
    uncoupled_dip_detected = False

    for fname, mcp, pip, dip, tip in fingers:
        p_dir = _safe_normalize(pts[pip] - pts[mcp], palm_fwd)
        prox_dirs.append(p_dir)

        # Dorsal hyper-extension: finger proximal phalanx bends backward relative to palm normal
        dorsal_proj = float(np.dot(p_dir, -palm_normal))
        mcp_bend = _joint_bend_angle(pts[HAND_WRIST], pts[mcp], pts[pip])
        if dorsal_proj > 0.35 and mcp_bend > 0.35:
            hyper_ext_detected = True
            excess = max(0.0, mcp_bend - 0.15)
            adaptation_sq += excess * excess
            j_name = f"{side}_hand_{fname}_0_joint"
            if j_name in hand_joint_names and j_name not in violated_joints:
                violated_joints.append(j_name)

        # Uncoupled DIP flexion: DIP bent > 0.75 rad while PIP is nearly straight (< 0.15 rad)
        pip_ang = _joint_bend_angle(pts[mcp], pts[pip], pts[dip])
        dip_ang = _joint_bend_angle(pts[pip], pts[dip], pts[tip])
        if dip_ang > 0.75 and pip_ang < 0.15:
            uncoupled_dip_detected = True
            excess = dip_ang - pip_ang - 0.45
            if excess > 0.0:
                adaptation_sq += excess * excess

    if hyper_ext_detected:
        reasons.append(f"{side}_hand_finger_hyperextension")
    if uncoupled_dip_detected:
        reasons.append(f"{side}_hand_uncoupled_dip_flexion")

    # Inter-finger splay / abduction (Revo has 0 MCP abduction DoF)
    max_splay = 0.0
    for i in range(len(prox_dirs) - 1):
        # Project proximal directions onto palm plane to measure pure abduction splay
        d1 = prox_dirs[i] - float(np.dot(prox_dirs[i], palm_normal)) * palm_normal
        d2 = prox_dirs[i + 1] - float(np.dot(prox_dirs[i + 1], palm_normal)) * palm_normal
        d1 = _safe_normalize(d1, palm_fwd)
        d2 = _safe_normalize(d2, palm_fwd)
        splay_ang = math.acos(float(np.clip(np.dot(d1, d2), -1.0, 1.0)))
        max_splay = max(max_splay, splay_ang)

    if max_splay > 0.48:  # > ~27.5 deg inter-finger splay impossible on Revo
        reasons.append(f"{side}_hand_excessive_finger_splay")
        excess_splay = max_splay - 0.30
        adaptation_sq += excess_splay * excess_splay

    # Check mapped Revo joint angles against actual MuJoCo joint limits
    q_mapped = _compute_revo_5finger_hand_joints(hand, side=side)
    q_clamped = np.clip(q_mapped, hand_lo, hand_hi)
    lim_diff = q_mapped - q_clamped
    for name, d in zip(hand_joint_names, lim_diff):
        if abs(float(d)) > 0.02:
            if name not in violated_joints:
                violated_joints.append(name)
            adaptation_sq += float(d * d)

    adaptation_rad = float(math.sqrt(adaptation_sq))
    hand_feasible = (len(reasons) == 0) and (len(violated_joints) == 0)
    return hand_feasible, adaptation_rad, violated_joints, reasons


@dataclass
class PoseFeasibilityReport:
    """Explicit feasibility & adaptation report separating achievable poses from adapted robot-feasible alternatives."""

    pose_achievable: bool = True
    left_arm_reachable: bool = True
    right_arm_reachable: bool = True
    left_arm_ik_converged: bool = True
    right_arm_ik_converged: bool = True
    left_arm_singularity: bool = False
    right_arm_singularity: bool = False
    left_arm_reach_excess_m: float = 0.0
    right_arm_reach_excess_m: float = 0.0
    left_arm_residual_m: float = 0.0
    right_arm_residual_m: float = 0.0
    left_wrist_within_limits: bool = True
    right_wrist_within_limits: bool = True
    left_wrist_adaptation_rad: float = 0.0
    right_wrist_adaptation_rad: float = 0.0
    left_hand_feasible: bool = True
    right_hand_feasible: bool = True
    left_hand_adaptation_rad: float = 0.0
    right_hand_adaptation_rad: float = 0.0
    joint_limit_violations: list[str] = field(default_factory=list)
    velocity_limited_joints: list[str] = field(default_factory=list)
    acceleration_limited_joints: list[str] = field(default_factory=list)
    self_collision_detected: bool = False
    hand_to_hand_collision_avoided: bool = False
    torso_collision_avoided: bool = False
    total_adaptation_error_rad: float = 0.0
    target_residual_m: float = 0.0
    reasons: list[str] = field(default_factory=list)


@dataclass
class RetargetResult:
    """Output of one human-to-humanoid task-space retargeting step."""

    q_controlled: np.ndarray
    ik_position_error_m: float
    left_wrist_target: np.ndarray | None
    right_wrist_target: np.ndarray | None
    q_lower_body: np.ndarray | None = None
    pelvis_z_offset: float = 0.0
    pelvis_xy_offset: np.ndarray | None = None
    left_grip_ratio: float = 0.0
    right_grip_ratio: float = 0.0
    ik_orientation_error_rad: float = 0.0
    joint_confidence: np.ndarray | None = None  # (39,) per-joint measurement confidence in [0, 1]
    feasibility: PoseFeasibilityReport | None = None


class UnitreeG1Retargeter:
    """Task-Space Prioritized IK Retargeter with Joint-Limit Barrier & Adaptive Singularity Damping."""

    def __init__(
        self,
        model: mujoco.MjModel,
        *,
        ik_iterations: int = 12,
        ik_damping: float = 0.045,
        mirror_robot: bool = True,
    ) -> None:
        self.model = model
        self._ik_data = mujoco.MjData(model)
        self.ik_iterations = int(ik_iterations)
        self.ik_damping = float(ik_damping)
        self.mirror_robot = bool(mirror_robot)

        self.left_hand_joint_names = list(LEFT_HAND_JOINTS)
        self.right_hand_joint_names = list(RIGHT_HAND_JOINTS)
        self.joint_names = list(CONTROLLED_JOINTS)

        self.joint_ids = [mujoco.mj_name2id(model, mujoco.mjtObj.mjOBJ_JOINT, n) for n in self.joint_names]
        if any(jid < 0 for jid in self.joint_ids):
            missing = [n for n, jid in zip(self.joint_names, self.joint_ids) if jid < 0]
            raise ValueError(f"Missing joints in Revo 5-finger humanoid model: {missing}")

        self.qpos_indices = np.array([int(model.jnt_qposadr[jid]) for jid in self.joint_ids], dtype=int)
        self.dof_indices = np.array([int(model.jnt_dofadr[jid]) for jid in self.joint_ids], dtype=int)
        self.lower_limits = np.array([float(model.jnt_range[jid, 0]) for jid in self.joint_ids], dtype=np.float64)
        self.upper_limits = np.array([float(model.jnt_range[jid, 1]) for jid in self.joint_ids], dtype=np.float64)

        self._name_to_ctrl_idx = {name: i for i, name in enumerate(self.joint_names)}

        self._torso_body_id = mujoco.mj_name2id(model, mujoco.mjtObj.mjOBJ_BODY, "torso_link")
        self._l_shoulder_body_id = mujoco.mj_name2id(model, mujoco.mjtObj.mjOBJ_BODY, "left_shoulder_pitch_link")
        self._l_elbow_body_id = mujoco.mj_name2id(model, mujoco.mjtObj.mjOBJ_BODY, "left_elbow_link")
        self._l_wrist_body_id = mujoco.mj_name2id(model, mujoco.mjtObj.mjOBJ_BODY, "left_wrist_pitch_link")

        self._r_shoulder_body_id = mujoco.mj_name2id(model, mujoco.mjtObj.mjOBJ_BODY, "right_shoulder_pitch_link")
        self._r_elbow_body_id = mujoco.mj_name2id(model, mujoco.mjtObj.mjOBJ_BODY, "right_elbow_link")
        self._r_wrist_body_id = mujoco.mj_name2id(model, mujoco.mjtObj.mjOBJ_BODY, "right_wrist_pitch_link")

        self._base_qpos = np.zeros(model.nq, dtype=np.float64)
        if model.nkey > 0:
            mujoco.mj_resetDataKeyframe(model, self._ik_data, 0)
            self._base_qpos[:] = self._ik_data.qpos
        else:
            self._base_qpos[2] = 0.793
            self._base_qpos[3] = 1.0

        self._base_qpos[self.qpos_indices] = np.clip(
            self._base_qpos[self.qpos_indices],
            self.lower_limits + 1e-3,
            self.upper_limits - 1e-3,
        )
        init_l_hand = _compute_revo_5finger_hand_joints(None, "left")
        init_r_hand = _compute_revo_5finger_hand_joints(None, "right")
        self._set_group_in_qpos(self._base_qpos, self.left_hand_joint_names, init_l_hand)
        self._set_group_in_qpos(self._base_qpos, self.right_hand_joint_names, init_r_hand)

        self._last_l_hand_q = init_l_hand.copy()
        self._last_r_hand_q = init_r_hand.copy()
        self._l_hand_initialized = False
        self._r_hand_initialized = False
        self._prev3_l_raw_hand_q = init_l_hand.copy()
        self._prev3_r_raw_hand_q = init_r_hand.copy()
        self._prev2_l_raw_hand_q = init_l_hand.copy()
        self._prev2_r_raw_hand_q = init_r_hand.copy()
        self._prev_l_raw_hand_q = init_l_hand.copy()
        self._prev_r_raw_hand_q = init_r_hand.copy()
        self._prev_l_raw_step = np.zeros_like(init_l_hand)
        self._prev_r_raw_step = np.zeros_like(init_r_hand)
        self._l_hand_trend_ema = np.zeros_like(init_l_hand)
        self._r_hand_trend_ema = np.zeros_like(init_r_hand)
        self._l_grasp_energy_ema = 0.0
        self._r_grasp_energy_ema = 0.0
        self._last_l_wrist_q: np.ndarray | None = None
        self._last_r_wrist_q: np.ndarray | None = None
        self._prev_pose_3d: np.ndarray | None = None
        self._l_hand_missing_frames = 0
        self._r_hand_missing_frames = 0
        self._l_arm_low_conf_frames = 0
        self._r_arm_low_conf_frames = 0

        self._ik_data.qpos[:] = self._base_qpos
        mujoco.mj_forward(model, self._ik_data)
        self._l_upper_len = float(
            np.linalg.norm(
                self._ik_data.xpos[self._l_elbow_body_id] - self._ik_data.xpos[self._l_shoulder_body_id]
            )
        )
        self._l_fore_len = float(
            np.linalg.norm(
                self._ik_data.xpos[self._l_wrist_body_id] - self._ik_data.xpos[self._l_elbow_body_id]
            )
        )
        self._r_upper_len = float(
            np.linalg.norm(
                self._ik_data.xpos[self._r_elbow_body_id] - self._ik_data.xpos[self._r_shoulder_body_id]
            )
        )
        self._r_fore_len = float(
            np.linalg.norm(
                self._ik_data.xpos[self._r_wrist_body_id] - self._ik_data.xpos[self._r_elbow_body_id]
            )
        )

        self._last_q_controlled = self._base_qpos[self.qpos_indices].copy()

        self._l_arm_qpos_idx = self._group_qpos_indices(LEFT_ARM_IK_JOINTS)
        self._l_arm_dof_idx = self._group_dof_indices(LEFT_ARM_IK_JOINTS)
        self._l_arm_lo, self._l_arm_hi = self._group_limits(LEFT_ARM_IK_JOINTS)
        self._l_arm_neutral = self._base_qpos[self._l_arm_qpos_idx].copy()

        self._r_arm_qpos_idx = self._group_qpos_indices(RIGHT_ARM_IK_JOINTS)
        self._r_arm_dof_idx = self._group_dof_indices(RIGHT_ARM_IK_JOINTS)
        self._r_arm_lo, self._r_arm_hi = self._group_limits(RIGHT_ARM_IK_JOINTS)
        self._r_arm_neutral = self._base_qpos[self._r_arm_qpos_idx].copy()

        self._l_wrist_lo, self._l_wrist_hi = self._group_limits(LEFT_WRIST_JOINTS)
        self._r_wrist_lo, self._r_wrist_hi = self._group_limits(RIGHT_WRIST_JOINTS)
        self._l_hand_lo, self._l_hand_hi = self._group_limits(LEFT_HAND_JOINTS)
        self._r_hand_lo, self._r_hand_hi = self._group_limits(RIGHT_HAND_JOINTS)

        # Group-specific velocity and acceleration envelopes consistent with SafetySupervisor
        self._max_joint_vel = np.array(
            [
                3.5 if "waist" in n else 7.0 if ("shoulder" in n or "elbow" in n) else 9.0 if "wrist" in n else 11.0
                for n in self.joint_names
            ],
            dtype=np.float64,
        )
        self._max_joint_acc = np.array(
            [
                25.0 if "waist" in n else 55.0 if ("shoulder" in n or "elbow" in n) else 75.0 if "wrist" in n else 95.0
                for n in self.joint_names
            ],
            dtype=np.float64,
        )
        self._last_t_sec: float | None = None
        self._last_q_vel = np.zeros(len(self.joint_names), dtype=np.float64)
        self._has_prev_step = False

        # Precompute upper-body body ID sets for real MuJoCo self-collision verification
        self._left_arm_body_ids: set[int] = set()
        self._right_arm_body_ids: set[int] = set()
        self._torso_body_ids: set[int] = set()
        for bid in range(1, model.nbody):
            bname = mujoco.mj_id2name(model, mujoco.mjtObj.mjOBJ_BODY, bid) or ""
            if "left_shoulder" in bname or "left_elbow" in bname or "left_wrist" in bname or "left_hand" in bname:
                self._left_arm_body_ids.add(bid)
            elif "right_shoulder" in bname or "right_elbow" in bname or "right_wrist" in bname or "right_hand" in bname:
                self._right_arm_body_ids.add(bid)
            elif "torso" in bname or "waist" in bname or "pelvis" in bname or "head" in bname:
                self._torso_body_ids.add(bid)

        self.lower_body_joint_names = list(LOWER_BODY_BALANCE_JOINTS)
        self.lower_body_joint_ids = [
            mujoco.mj_name2id(model, mujoco.mjtObj.mjOBJ_JOINT, n) for n in self.lower_body_joint_names
        ]
        self.lower_body_qpos_indices = np.array(
            [int(model.jnt_qposadr[jid]) for jid in self.lower_body_joint_ids if jid >= 0], dtype=int
        )
        self._last_lower_body_q = np.zeros(len(self.lower_body_qpos_indices), dtype=np.float64)

    def reset(self) -> None:
        """Deterministically resets all internal IK data and temporal retargeting history to initial state."""
        init_l_hand = _compute_revo_5finger_hand_joints(None, "left")
        init_r_hand = _compute_revo_5finger_hand_joints(None, "right")
        self._last_l_hand_q = init_l_hand.copy()
        self._last_r_hand_q = init_r_hand.copy()
        self._l_hand_initialized = False
        self._r_hand_initialized = False
        self._prev3_l_raw_hand_q = init_l_hand.copy()
        self._prev3_r_raw_hand_q = init_r_hand.copy()
        self._prev2_l_raw_hand_q = init_l_hand.copy()
        self._prev2_r_raw_hand_q = init_r_hand.copy()
        self._prev_l_raw_hand_q = init_l_hand.copy()
        self._prev_r_raw_hand_q = init_r_hand.copy()
        self._prev_l_raw_step = np.zeros_like(init_l_hand)
        self._prev_r_raw_step = np.zeros_like(init_r_hand)
        self._l_hand_trend_ema = np.zeros_like(init_l_hand)
        self._r_hand_trend_ema = np.zeros_like(init_r_hand)
        self._l_grasp_energy_ema = 0.0
        self._r_grasp_energy_ema = 0.0
        self._last_l_wrist_q = None
        self._last_r_wrist_q = None
        self._prev_pose_3d = None
        self._l_hand_missing_frames = 0
        self._r_hand_missing_frames = 0
        self._l_arm_low_conf_frames = 0
        self._r_arm_low_conf_frames = 0

        mujoco.mj_resetData(self.model, self._ik_data)
        self._ik_data.qpos[:] = self._base_qpos
        self._ik_data.qvel[:] = 0.0
        mujoco.mj_forward(self.model, self._ik_data)
        self._last_q_controlled = self._base_qpos[self.qpos_indices].copy()
        self._last_lower_body_q = np.zeros(len(self.lower_body_qpos_indices), dtype=np.float64)
        self._last_t_sec = None
        self._last_q_vel = np.zeros(len(self.joint_names), dtype=np.float64)
        self._has_prev_step = False

    def _group_qpos_indices(self, names: list[str]) -> np.ndarray:
        return np.array([self.qpos_indices[self._name_to_ctrl_idx[n]] for n in names], dtype=int)

    def _group_dof_indices(self, names: list[str]) -> np.ndarray:
        return np.array([self.dof_indices[self._name_to_ctrl_idx[n]] for n in names], dtype=int)

    def _group_limits(self, names: list[str]) -> tuple[np.ndarray, np.ndarray]:
        idxs = [self._name_to_ctrl_idx[n] for n in names]
        return self.lower_limits[idxs].copy(), self.upper_limits[idxs].copy()

    def _set_group_in_qpos(self, qpos: np.ndarray, names: list[str], values: np.ndarray) -> None:
        idxs = self._group_qpos_indices(names)
        qpos[idxs] = values

    def neutral_controlled_q(self) -> np.ndarray:
        return self._base_qpos[self.qpos_indices].copy()

    # Geometric clearance constants for Unitree G1 with Revo 5-finger hands
    MIN_HAND_SEPARATION_M = 0.11  # Minimum center-to-center wrist clearance to avoid hand-to-hand collision
    TORSO_CLEARANCE_RADIUS_M = 0.135  # Horizontal keep-out radius around torso center
    IK_CONVERGENCE_TOL_M = 0.042  # Wrist position residual threshold for IK convergence
    SINGULARITY_SIGMA_MIN = 0.032  # Minimum Jacobian singular value before flagging near-singularity

    def _project_arm_target_to_workspace(
        self,
        *,
        p_sh: np.ndarray,
        p_el_raw: np.ndarray,
        p_wr_raw: np.ndarray,
        upper_len: float,
        fore_len: float,
        p_torso: np.ndarray,
        R_torso_g1: np.ndarray,
        side: str,
        human_arm_overreach_m: float = 0.0,
    ) -> tuple[np.ndarray, np.ndarray, float, bool]:
        """Evaluates arm reachability & torso clearance and smoothly projects unreachable targets onto the nearest feasible boundary.

        Returns `(p_el_feasible, p_wr_feasible, reach_excess_m, torso_collision_avoided)`.
        """
        p_el = p_el_raw.copy()
        p_wr = p_wr_raw.copy()
        reach_excess = max(0.0, float(human_arm_overreach_m))
        torso_avoided = False

        # 1. Reach sphere envelope around shoulder
        max_reach = 0.985 * (upper_len + fore_len)
        min_reach = max(abs(upper_len - fore_len) + 0.025, 0.08)
        sh_to_wr = p_wr - p_sh
        dist_wr = float(np.linalg.norm(sh_to_wr))
        if dist_wr > max_reach and dist_wr > 1e-6:
            reach_excess += dist_wr - max_reach
            p_wr = p_sh + sh_to_wr * (max_reach / dist_wr)
        elif dist_wr < min_reach and dist_wr > 1e-6:
            reach_excess += min_reach - dist_wr
            p_wr = p_sh + sh_to_wr * (min_reach / dist_wr)

        # 2. G1 shoulder workspace envelope in torso frame (prevent impossible behind-the-back or deep cross-body targets)
        wr_torso = R_torso_g1.T @ (p_wr - p_torso)
        wr_torso_proj = wr_torso.copy()
        # Behind-the-back mechanical limit on G1 shoulder pitch/yaw
        if wr_torso_proj[0] < -0.18:
            wr_torso_proj[0] = -0.18
        # Deep cross-body adduction limit on G1 shoulder roll
        if side == "left" and wr_torso_proj[1] < -0.10:
            wr_torso_proj[1] = -0.10
        elif side == "right" and wr_torso_proj[1] > 0.10:
            wr_torso_proj[1] = 0.10

        ws_shift = float(np.linalg.norm(wr_torso_proj - wr_torso))
        if ws_shift > 1e-4:
            reach_excess += ws_shift
            p_wr = p_torso + R_torso_g1 @ wr_torso_proj

        # 3. Torso keep-out cylinder (prevent wrist from penetrating chest/abdomen/back)
        wr_torso = R_torso_g1.T @ (p_wr - p_torso)
        if -0.26 <= wr_torso[2] <= 0.24:
            horiz = wr_torso[:2].copy()
            r_horiz = float(np.linalg.norm(horiz))
            if r_horiz < self.TORSO_CLEARANCE_RADIUS_M:
                torso_avoided = True
                if r_horiz < 1e-4:
                    horiz = np.array([0.8, 0.6 if side == "left" else -0.6], dtype=np.float64)
                    r_horiz = float(np.linalg.norm(horiz))
                wr_torso[:2] = horiz * (self.TORSO_CLEARANCE_RADIUS_M / r_horiz)
                p_wr = p_torso + R_torso_g1 @ wr_torso

        # Keep elbow target consistent with projected wrist
        el_to_sh = p_el - p_sh
        el_dist = float(np.linalg.norm(el_to_sh))
        if el_dist > 1e-6:
            p_el = p_sh + el_to_sh * (upper_len / el_dist)

        return p_el, p_wr, reach_excess, torso_avoided

    def _enforce_hand_to_hand_clearance(
        self,
        p_l_wr: np.ndarray,
        p_r_wr: np.ndarray,
        R_torso_g1: np.ndarray,
    ) -> tuple[np.ndarray, np.ndarray, bool]:
        """Separates left and right wrist targets symmetrically if closer than `MIN_HAND_SEPARATION_M`."""
        diff = p_l_wr - p_r_wr
        dist = float(np.linalg.norm(diff))
        if dist >= self.MIN_HAND_SEPARATION_M:
            return p_l_wr, p_r_wr, False
        if dist < 1e-5:
            # Default lateral separation axis (+Y left in torso frame)
            sep_dir = R_torso_g1 @ np.array([0.0, 1.0, 0.0], dtype=np.float64)
        else:
            sep_dir = diff / dist
        push = 0.5 * (self.MIN_HAND_SEPARATION_M - dist)
        return p_l_wr + push * sep_dir, p_r_wr - push * sep_dir, True

    def _has_upper_body_self_collision(self) -> bool:
        """Runs MuJoCo collision check on `self._ik_data` for non-adjacent arm/hand/torso self-collisions."""
        mujoco.mj_kinematics(self.model, self._ik_data)
        mujoco.mj_comPos(self.model, self._ik_data)
        mujoco.mj_collision(self.model, self._ik_data)
        for i in range(int(self._ik_data.ncon)):
            con = self._ik_data.contact[i]
            if con.dist >= -0.002:
                continue
            b1 = int(self.model.geom_bodyid[con.geom1])
            b2 = int(self.model.geom_bodyid[con.geom2])
            if b1 <= 0 or b2 <= 0:
                continue
            # Ignore adjacent parent-child links
            if self.model.body_parentid[b1] == b2 or self.model.body_parentid[b2] == b1:
                continue
            # Check hand-to-hand, arm-to-arm, or arm-to-torso self-collision
            l_r = (b1 in self._left_arm_body_ids and b2 in self._right_arm_body_ids) or (
                b2 in self._left_arm_body_ids and b1 in self._right_arm_body_ids
            )
            l_t = (b1 in self._left_arm_body_ids and b2 in self._torso_body_ids) or (
                b2 in self._left_arm_body_ids and b1 in self._torso_body_ids
            )
            r_t = (b1 in self._right_arm_body_ids and b2 in self._torso_body_ids) or (
                b2 in self._right_arm_body_ids and b1 in self._torso_body_ids
            )
            if l_r or l_t or r_t:
                return True
        return False

    def _solve_arm_ik(
        self,
        *,
        elbow_body_id: int,
        wrist_body_id: int,
        elbow_target: np.ndarray,
        wrist_target: np.ndarray,
        arm_qpos_idx: np.ndarray,
        arm_dof_idx: np.ndarray,
        arm_lo: np.ndarray,
        arm_hi: np.ndarray,
        arm_neutral: np.ndarray,
        arm_prev: np.ndarray,
        elbow_conf: float = 1.0,
        wrist_conf: float = 1.0,
    ) -> float:
        """Runs Task-Space Prioritized Damped Least-Squares IK with SVD singularity damping."""
        err, _, _ = self._solve_arm_ik_with_diagnostics(
            elbow_body_id=elbow_body_id,
            wrist_body_id=wrist_body_id,
            elbow_target=elbow_target,
            wrist_target=wrist_target,
            arm_qpos_idx=arm_qpos_idx,
            arm_dof_idx=arm_dof_idx,
            arm_lo=arm_lo,
            arm_hi=arm_hi,
            arm_neutral=arm_neutral,
            arm_prev=arm_prev,
            elbow_conf=elbow_conf,
            wrist_conf=wrist_conf,
        )
        return err

    def _solve_arm_ik_with_diagnostics(
        self,
        *,
        elbow_body_id: int,
        wrist_body_id: int,
        elbow_target: np.ndarray,
        wrist_target: np.ndarray,
        arm_qpos_idx: np.ndarray,
        arm_dof_idx: np.ndarray,
        arm_lo: np.ndarray,
        arm_hi: np.ndarray,
        arm_neutral: np.ndarray,
        arm_prev: np.ndarray,
        elbow_conf: float = 1.0,
        wrist_conf: float = 1.0,
    ) -> tuple[float, bool, bool]:
        """Runs Task-Space Prioritized DLS IK and returns `(wrist_err_m, converged, singularity_detected)`."""
        jac_elbow = np.zeros((3, self.model.nv), dtype=np.float64)
        jac_wrist = np.zeros((3, self.model.nv), dtype=np.float64)
        w_elbow = 0.50 * max(elbow_conf * elbow_conf, 0.05)
        w_wrist = 1.00 * max(wrist_conf * wrist_conf, 0.02)
        posture_gain = 1.5e-3
        temporal_gain = 4.5e-3
        limit_barrier_gain = 2.0e-3
        arm_mid = 0.5 * (arm_lo + arm_hi)
        arm_span = np.maximum(arm_hi - arm_lo, 0.2)
        singularity_detected = False

        for _ in range(self.ik_iterations):
            mujoco.mj_kinematics(self.model, self._ik_data)
            mujoco.mj_comPos(self.model, self._ik_data)
            p_elbow = self._ik_data.xpos[elbow_body_id]
            p_wrist = self._ik_data.xpos[wrist_body_id]

            e_elbow = elbow_target - p_elbow
            e_wrist = wrist_target - p_wrist
            if float(np.linalg.norm(e_wrist)) < 0.0025 and float(np.linalg.norm(e_elbow)) < 0.005:
                break

            mujoco.mj_jacBody(self.model, self._ik_data, jac_elbow, None, elbow_body_id)
            mujoco.mj_jacBody(self.model, self._ik_data, jac_wrist, None, wrist_body_id)

            J = np.vstack([
                w_elbow * jac_elbow[:, arm_dof_idx],
                w_wrist * jac_wrist[:, arm_dof_idx],
            ])
            err = np.concatenate([w_elbow * e_elbow, w_wrist * e_wrist])

            # Exact SVD-based singularity detection & adaptive damping on 6x4 Jacobian
            sv = np.linalg.svd(J, compute_uv=False)
            sigma_min = float(sv[-1]) if len(sv) > 0 else 0.0
            JTJ = J.T @ J
            manip_trace = float(np.trace(JTJ))
            if sigma_min < self.SINGULARITY_SIGMA_MIN:
                singularity_detected = True
                eff_damping = self.ik_damping * (1.8 + 1.5 * (1.0 - sigma_min / self.SINGULARITY_SIGMA_MIN))
            else:
                eff_damping = self.ik_damping if manip_trace > 0.04 else (self.ik_damping * 1.8)
            lam2 = eff_damping ** 2

            q_curr = self._ik_data.qpos[arm_qpos_idx]
            norm_pos = (q_curr - arm_mid) / (0.5 * arm_span)
            limit_grad = -limit_barrier_gain * (norm_pos ** 3)
            reg_grad = (
                posture_gain * (arm_neutral - q_curr)
                + temporal_gain * (arm_prev - q_curr)
                + limit_grad
            )
            H = JTJ + (lam2 + posture_gain + temporal_gain + limit_barrier_gain) * np.eye(len(arm_dof_idx))
            g = J.T @ err + reg_grad
            dq = np.linalg.solve(H, g)
            dq = np.clip(dq, -0.35, 0.35)

            self._ik_data.qpos[arm_qpos_idx] = np.clip(q_curr + dq, arm_lo, arm_hi)

        mujoco.mj_kinematics(self.model, self._ik_data)
        final_err = float(np.linalg.norm(wrist_target - self._ik_data.xpos[wrist_body_id]))
        converged = bool(np.isfinite(final_err) and final_err <= self.IK_CONVERGENCE_TOL_M)
        return final_err, converged, singularity_detected

    def _smooth_hand_update(
        self,
        hand_obs: HandObservation | None,
        side: str,
        last_hand_q: np.ndarray,
        missing_frames: int,
    ) -> tuple[np.ndarray, int]:
        """Confidence- and directional-consistency-adaptive finger joint update with soft deadband.

        Suppresses single-frame 3D phalanx depth noise (which reverses sign across frames) while
        ramping responsiveness (`alpha -> 0.90`) during genuine coherent finger flexion/extension.
        """
        trend_ema = self._l_hand_trend_ema if side == "left" else self._r_hand_trend_ema
        prev3_raw = self._prev3_l_raw_hand_q if side == "left" else self._prev3_r_raw_hand_q
        prev2_raw = self._prev2_l_raw_hand_q if side == "left" else self._prev2_r_raw_hand_q
        prev_raw = self._prev_l_raw_hand_q if side == "left" else self._prev_r_raw_hand_q
        prev_step = self._prev_l_raw_step if side == "left" else self._prev_r_raw_step
        is_init = self._l_hand_initialized if side == "left" else self._r_hand_initialized
        if hand_obs is not None:
            if hand_obs.is_held and is_init:
                # On interleaved hand_stride=2 held frames, remain completely still during stationary poses
                # (grasp_energy <= 0.032), but apply a velocity continuation during active coherent grasps
                # to eliminate the 1-frame stride hold delay.
                g_energy = self._l_grasp_energy_ema if side == "left" else self._r_grasp_energy_ema
                g_act = float(np.clip((g_energy - 0.030) / 0.055, 0.0, 1.0))
                if g_act > 0.15:
                    lead_step = 0.55 * g_act * trend_ema
                    return last_hand_q + lead_step, 0
                return last_hand_q.copy(), 0
            raw_target_q = _compute_revo_5finger_hand_joints(hand_obs, side=side)
            if not is_init:
                if side == "left":
                    self._l_hand_initialized = True
                    self._l_grasp_energy_ema = 0.0
                else:
                    self._r_hand_initialized = True
                    self._r_grasp_energy_ema = 0.0
                prev3_raw[:] = raw_target_q
                prev2_raw[:] = raw_target_q
                prev_raw[:] = raw_target_q
                prev_step[:] = 0.0
                trend_ema[:] = 0.0
                return raw_target_q.copy(), 0

            # Compute 3-step temporal persistence ratio = |net_displacement| / total_variation_path_length in [0, 1]:
            # Floor historical step magnitudes (`step_1`, `step_2`) at 0.045 rad in the denominator so that
            # during the first 2 frames after initialization (when step_1 == 0 or step_2 == 0) a 1-frame noise jump
            # cannot divide by |raw_step| + 0 + 0 and falsely report persistence_3 == 1.0.
            raw_step = raw_target_q - prev_raw
            step_1 = prev_raw - prev2_raw
            step_2 = prev2_raw - prev3_raw
            net_disp_3 = np.abs(raw_target_q - prev3_raw)
            total_var_3 = np.abs(raw_step) + np.maximum(np.abs(step_1), 0.045) + np.maximum(np.abs(step_2), 0.045) + 1e-5
            persistence_3 = np.clip(net_disp_3 / total_var_3, 0.0, 1.0)

            is_reversal = ((raw_step * prev_step) <= 0.0)
            med3_q = np.median(np.stack([prev2_raw, prev_raw, raw_target_q], axis=0), axis=0)
            prev3_raw[:] = prev2_raw
            prev2_raw[:] = prev_raw
            prev_raw[:] = raw_target_q
            prev_step[:] = raw_step

            trend_ema[:] = 0.50 * trend_ema + 0.50 * raw_step
            # Cross-finger grasp coherence: when all 4 fingers flex/extend together, signed mean velocity is large
            # while independent 3D landmark noise cancels across the 8 finger joints.
            signed_mean_step = float(np.abs(np.mean(raw_step[3:])))
            mean_abs_step = float(np.mean(np.abs(raw_step[3:]))) + 1e-5
            finger_coherence = float(np.clip(signed_mean_step / mean_abs_step, 0.0, 1.0))
            coherent_step_energy = signed_mean_step * (finger_coherence ** 1.6)
            if side == "left":
                self._l_grasp_energy_ema = 0.65 * self._l_grasp_energy_ema + 0.35 * coherent_step_energy
                g_energy = self._l_grasp_energy_ema
            else:
                self._r_grasp_energy_ema = 0.65 * self._r_grasp_energy_ema + 0.35 * coherent_step_energy
                g_energy = self._r_grasp_energy_ema

            grasp_activity = float(np.clip((g_energy - 0.028) / 0.055, 0.0, 1.0))

            # Per-joint intentional motion score combines 3-step directional persistence and collective 4-finger grasp activity
            indiv_activity = (persistence_3 ** 2.2) * np.clip((net_disp_3 - 0.045) / 0.18, 0.0, 1.0)
            motion_score = np.clip(np.maximum(indiv_activity, grasp_activity), 0.0, 1.0)

            # Only apply 3-tap median on direction reversals when not in an active coherent grasp
            # (never blend med3_q on monotonic steps, because med3_q on a monotonic sequence equals prev_raw which is 2 frames old!)
            base_target = np.where(is_reversal, (1.0 - motion_score) * med3_q + motion_score * raw_target_q, raw_target_q)
            stride_lead = 0.45 * grasp_activity * trend_ema
            eff_target_q = base_target + stride_lead
            diff = eff_target_q - last_hand_q
            abs_diff = np.abs(diff)

            conf = float(np.clip(hand_obs.score, 0.35, 1.0))
            base_db = 0.035 + 0.025 * (1.0 - conf)
            deadband = base_db * (1.60 - 1.35 * motion_score)
            shrunk = np.sign(diff) * np.maximum(0.0, abs_diff - deadband)
            eff_diff = (1.0 - motion_score) * shrunk + motion_score * diff

            base_alpha = np.where(is_reversal, 0.028, 0.052) * (conf ** 1.4)
            alpha = np.clip(base_alpha + 0.92 * (motion_score ** 1.05) * conf, 0.025, 0.97)
            smoothed_q = last_hand_q + alpha * eff_diff
            return smoothed_q, 0

        trend_ema[:] *= 0.5
        missing_frames += 1
        neutral_q = _compute_revo_5finger_hand_joints(None, side=side)
        if missing_frames <= 15:
            return last_hand_q.copy(), missing_frames
        blend = 0.08
        return (1.0 - blend) * last_hand_q + blend * neutral_q, missing_frames

    def retarget(self, obs: PerceptionResult) -> RetargetResult:
        """Retargets one frame of pose + hand observations into 39-DoF upper-body & 5-finger joint targets."""
        if not obs.pose_detected or obs.pose_3d is None:
            neutral_q = self.neutral_controlled_q()
            self._last_q_controlled = 0.92 * self._last_q_controlled + 0.08 * neutral_q
            return RetargetResult(
                q_controlled=self._last_q_controlled.copy(),
                ik_position_error_m=0.0,
                left_wrist_target=None,
                right_wrist_target=None,
                q_lower_body=self._last_lower_body_q.copy(),
                pelvis_z_offset=0.0,
                pelvis_xy_offset=np.zeros(2, dtype=np.float64),
                left_grip_ratio=0.0,
                right_grip_ratio=0.0,
                ik_orientation_error_rad=0.0,
                joint_confidence=np.zeros(len(self.joint_names), dtype=np.float64),
            )

        pose_3d = obs.pose_3d.copy()
        pose_vis = obs.pose_visibility if obs.pose_visibility is not None else np.ones(33, dtype=np.float64)

        is_body_stationary = False
        if self._prev_pose_3d is not None:
            arm_indices = [
                LEFT_SHOULDER, RIGHT_SHOULDER,
                LEFT_ELBOW, RIGHT_ELBOW,
                LEFT_WRIST, RIGHT_WRIST,
                LEFT_INDEX, RIGHT_INDEX,
                LEFT_PINKY, RIGHT_PINKY,
            ]
            diffs = np.linalg.norm(pose_3d[arm_indices] - self._prev_pose_3d[arm_indices], axis=-1)
            if float(np.max(diffs[:6])) < 0.014:
                is_body_stationary = True
            for idx, d in zip(arm_indices, diffs):
                if d < 0.012 or pose_vis[idx] < 0.50:
                    pose_3d[idx] = self._prev_pose_3d[idx]
                elif d < 0.026:
                    alpha = (d - 0.012) / (0.026 - 0.012)
                    pose_3d[idx] = (1.0 - alpha) * self._prev_pose_3d[idx] + alpha * pose_3d[idx]
        self._prev_pose_3d = pose_3d.copy()

        self._ik_data.qpos[:] = self._base_qpos
        self._ik_data.qpos[self.qpos_indices] = self._last_q_controlled
        prev_l_arm_q = self._ik_data.qpos[self._l_arm_qpos_idx].copy()
        prev_r_arm_q = self._ik_data.qpos[self._r_arm_qpos_idx].copy()

        swap_sides = not self.mirror_robot

        # 1. Waist orientation
        waist_q = _estimate_waist_angles(pose_3d, pose_visibility=pose_vis, swap_sides=swap_sides)
        self._set_group_in_qpos(self._ik_data.qpos, WAIST_JOINTS, waist_q)
        mujoco.mj_kinematics(self.model, self._ik_data)

        # 2. Construct gravity-stabilized human torso frame
        R_mp_from_body, _, _ = _compute_human_body_frame(pose_3d, pose_visibility=pose_vis)
        R_body_from_mp = R_mp_from_body.T

        def human_arm_dirs_in_body(sh_i: int, el_i: int, wr_i: int) -> tuple[np.ndarray, np.ndarray]:
            ua_vec = pose_3d[el_i] - pose_3d[sh_i]
            fa_vec = pose_3d[wr_i] - pose_3d[el_i]
            ua_mp = _safe_normalize(ua_vec, np.array([0.0, 1.0, 0.0]))
            fa_mp = _safe_normalize(fa_vec, ua_mp)
            return R_body_from_mp @ ua_mp, R_body_from_mp @ fa_mp

        l_ua_body, l_fa_body = human_arm_dirs_in_body(LEFT_SHOULDER, LEFT_ELBOW, LEFT_WRIST)
        r_ua_body, r_fa_body = human_arm_dirs_in_body(RIGHT_SHOULDER, RIGHT_ELBOW, RIGHT_WRIST)

        if swap_sides:
            mirror_mat = np.diag([1.0, -1.0, 1.0])
            robot_l_ua, robot_l_fa = mirror_mat @ r_ua_body, mirror_mat @ r_fa_body
            robot_r_ua, robot_r_fa = mirror_mat @ l_ua_body, mirror_mat @ l_fa_body
            robot_l_hand_obs, robot_r_hand_obs = obs.right_hand, obs.left_hand
            l_pose_indices = (RIGHT_ELBOW, RIGHT_WRIST, RIGHT_INDEX, RIGHT_PINKY)
            r_pose_indices = (LEFT_ELBOW, LEFT_WRIST, LEFT_INDEX, LEFT_PINKY)
            l_el_conf, l_wr_conf = float(pose_vis[RIGHT_ELBOW]), float(pose_vis[RIGHT_WRIST])
            r_el_conf, r_wr_conf = float(pose_vis[LEFT_ELBOW]), float(pose_vis[LEFT_WRIST])
        else:
            robot_l_ua, robot_l_fa = l_ua_body, l_fa_body
            robot_r_ua, robot_r_fa = r_ua_body, r_fa_body
            robot_l_hand_obs, robot_r_hand_obs = obs.left_hand, obs.right_hand
            l_pose_indices = (LEFT_ELBOW, LEFT_WRIST, LEFT_INDEX, LEFT_PINKY)
            r_pose_indices = (RIGHT_ELBOW, RIGHT_WRIST, RIGHT_INDEX, RIGHT_PINKY)
            l_el_conf, l_wr_conf = float(pose_vis[LEFT_ELBOW]), float(pose_vis[LEFT_WRIST])
            r_el_conf, r_wr_conf = float(pose_vis[RIGHT_ELBOW]), float(pose_vis[RIGHT_WRIST])

        # 3. Project scaled arm targets into humanoid torso world frame & evaluate reachability
        R_torso_g1 = self._ik_data.xmat[self._torso_body_id].reshape(3, 3)
        p_torso_g1 = self._ik_data.xpos[self._torso_body_id].copy()

        # Check raw human shoulder-to-wrist metric extension against calibrated/nominal human arm length (~0.68m)
        l_sh_i, l_el_i, l_wr_i = (RIGHT_SHOULDER, RIGHT_ELBOW, RIGHT_WRIST) if swap_sides else (LEFT_SHOULDER, LEFT_ELBOW, LEFT_WRIST)
        r_sh_i, r_el_i, r_wr_i = (LEFT_SHOULDER, LEFT_ELBOW, LEFT_WRIST) if swap_sides else (RIGHT_SHOULDER, RIGHT_ELBOW, RIGHT_WRIST)
        l_hum_ua_len = float(np.linalg.norm(pose_3d[l_el_i] - pose_3d[l_sh_i]))
        l_hum_fa_len = float(np.linalg.norm(pose_3d[l_wr_i] - pose_3d[l_el_i]))
        l_hum_reach = float(np.linalg.norm(pose_3d[l_wr_i] - pose_3d[l_sh_i]))
        r_hum_ua_len = float(np.linalg.norm(pose_3d[r_el_i] - pose_3d[r_sh_i]))
        r_hum_fa_len = float(np.linalg.norm(pose_3d[r_wr_i] - pose_3d[r_el_i]))
        r_hum_reach = float(np.linalg.norm(pose_3d[r_wr_i] - pose_3d[r_sh_i]))

        # Detect if human target reach exceeds physical arm length or G1 scaled reach (> 0.72m human extension)
        l_overreach_m = max(0.0, l_hum_reach - max(0.72, 1.05 * (l_hum_ua_len + l_hum_fa_len)))
        r_overreach_m = max(0.0, r_hum_reach - max(0.72, 1.05 * (r_hum_ua_len + r_hum_fa_len)))

        p_l_sh = self._ik_data.xpos[self._l_shoulder_body_id].copy()
        p_l_el_intended = p_l_sh + self._l_upper_len * (R_torso_g1 @ robot_l_ua)
        p_l_wr_intended = p_l_el_intended + self._l_fore_len * (R_torso_g1 @ robot_l_fa)
        # If human reach explicitly exceeded human/robot reach envelope, reflect that in intended target
        if l_overreach_m > 1e-4:
            dir_l = _safe_normalize(p_l_wr_intended - p_l_sh, R_torso_g1 @ robot_l_ua)
            p_l_wr_intended = p_l_wr_intended + dir_l * l_overreach_m

        p_r_sh = self._ik_data.xpos[self._r_shoulder_body_id].copy()
        p_r_el_intended = p_r_sh + self._r_upper_len * (R_torso_g1 @ robot_r_ua)
        p_r_wr_intended = p_r_el_intended + self._r_fore_len * (R_torso_g1 @ robot_r_fa)
        if r_overreach_m > 1e-4:
            dir_r = _safe_normalize(p_r_wr_intended - p_r_sh, R_torso_g1 @ robot_r_ua)
            p_r_wr_intended = p_r_wr_intended + dir_r * r_overreach_m

        p_l_el_target, p_l_wr_target, l_reach_excess, l_torso_avoid = self._project_arm_target_to_workspace(
            p_sh=p_l_sh,
            p_el_raw=p_l_el_intended,
            p_wr_raw=p_l_wr_intended,
            upper_len=self._l_upper_len,
            fore_len=self._l_fore_len,
            p_torso=p_torso_g1,
            R_torso_g1=R_torso_g1,
            side="left",
            human_arm_overreach_m=l_overreach_m,
        )
        p_r_el_target, p_r_wr_target, r_reach_excess, r_torso_avoid = self._project_arm_target_to_workspace(
            p_sh=p_r_sh,
            p_el_raw=p_r_el_intended,
            p_wr_raw=p_r_wr_intended,
            upper_len=self._r_upper_len,
            fore_len=self._r_fore_len,
            p_torso=p_torso_g1,
            R_torso_g1=R_torso_g1,
            side="right",
            human_arm_overreach_m=r_overreach_m,
        )

        # Enforce hand-to-hand collision avoidance before solving arm IK
        h2h_avoided = False
        if (l_el_conf >= 0.45 or l_wr_conf >= 0.45) and (r_el_conf >= 0.45 or r_wr_conf >= 0.45):
            p_l_wr_target, p_r_wr_target, h2h_avoided = self._enforce_hand_to_hand_clearance(
                p_l_wr_target, p_r_wr_target, R_torso_g1
            )

        # 4. Per-Arm Confidence Gating & Constrained Task-Space Prioritized IK
        l_ik_conv = True
        l_sing = False
        if l_el_conf < 0.45 and l_wr_conf < 0.45:
            self._l_arm_low_conf_frames += 1
            if self._l_arm_low_conf_frames <= 15:
                self._ik_data.qpos[self._l_arm_qpos_idx] = prev_l_arm_q
            else:
                self._ik_data.qpos[self._l_arm_qpos_idx] = 0.92 * prev_l_arm_q + 0.08 * self._l_arm_neutral
            err_l = 0.0
            l_residual_m = 0.0
        else:
            self._l_arm_low_conf_frames = 0
            err_l, l_ik_conv, l_sing = self._solve_arm_ik_with_diagnostics(
                elbow_body_id=self._l_elbow_body_id,
                wrist_body_id=self._l_wrist_body_id,
                elbow_target=p_l_el_target,
                wrist_target=p_l_wr_target,
                arm_qpos_idx=self._l_arm_qpos_idx,
                arm_dof_idx=self._l_arm_dof_idx,
                arm_lo=self._l_arm_lo,
                arm_hi=self._l_arm_hi,
                arm_neutral=self._l_arm_neutral,
                arm_prev=prev_l_arm_q,
                elbow_conf=l_el_conf,
                wrist_conf=l_wr_conf,
            )
            l_residual_m = float(np.linalg.norm(p_l_wr_intended - self._ik_data.xpos[self._l_wrist_body_id]))

        r_ik_conv = True
        r_sing = False
        if r_el_conf < 0.45 and r_wr_conf < 0.45:
            self._r_arm_low_conf_frames += 1
            if self._r_arm_low_conf_frames <= 15:
                self._ik_data.qpos[self._r_arm_qpos_idx] = prev_r_arm_q
            else:
                self._ik_data.qpos[self._r_arm_qpos_idx] = 0.92 * prev_r_arm_q + 0.08 * self._r_arm_neutral
            err_r = 0.0
            r_residual_m = 0.0
        else:
            self._r_arm_low_conf_frames = 0
            err_r, r_ik_conv, r_sing = self._solve_arm_ik_with_diagnostics(
                elbow_body_id=self._r_elbow_body_id,
                wrist_body_id=self._r_wrist_body_id,
                elbow_target=p_r_el_target,
                wrist_target=p_r_wr_target,
                arm_qpos_idx=self._r_arm_qpos_idx,
                arm_dof_idx=self._r_arm_dof_idx,
                arm_lo=self._r_arm_lo,
                arm_hi=self._r_arm_hi,
                arm_neutral=self._r_arm_neutral,
                arm_prev=prev_r_arm_q,
                elbow_conf=r_el_conf,
                wrist_conf=r_wr_conf,
            )
            r_residual_m = float(np.linalg.norm(p_r_wr_intended - self._ik_data.xpos[self._r_wrist_body_id]))

        # Real MuJoCo self-collision verification & smooth backoff if arm/hand/torso collides
        self_col_detected = bool(h2h_avoided or l_torso_avoid or r_torso_avoid)
        if self._has_upper_body_self_collision():
            self_col_detected = True
            cand_l = self._ik_data.qpos[self._l_arm_qpos_idx].copy()
            cand_r = self._ik_data.qpos[self._r_arm_qpos_idx].copy()
            for alpha_back in (0.65, 0.35, 0.15, 0.0):
                self._ik_data.qpos[self._l_arm_qpos_idx] = (1.0 - alpha_back) * prev_l_arm_q + alpha_back * cand_l
                self._ik_data.qpos[self._r_arm_qpos_idx] = (1.0 - alpha_back) * prev_r_arm_q + alpha_back * cand_r
                if not self._has_upper_body_self_collision():
                    break
            mujoco.mj_kinematics(self.model, self._ik_data)
            if l_el_conf >= 0.45 or l_wr_conf >= 0.45:
                l_residual_m = float(np.linalg.norm(p_l_wr_intended - self._ik_data.xpos[self._l_wrist_body_id]))
            if r_el_conf >= 0.45 or r_wr_conf >= 0.45:
                r_residual_m = float(np.linalg.norm(p_r_wr_intended - self._ik_data.xpos[self._r_wrist_body_id]))

        # 5. Body-Frame Wrist Orientation + Explicit Limit Feasibility Assessment
        l_wrist_ok, l_wrist_adapt_rad, l_wrist_viol, _ = _assess_wrist_orientation_feasibility(
            pose_3d, R_body_from_mp, robot_l_hand_obs, *l_pose_indices, side="left",
            wrist_lo=self._l_wrist_lo, wrist_hi=self._l_wrist_hi,
            wrist_joint_names=LEFT_WRIST_JOINTS, wrist_conf=l_wr_conf,
        )
        r_wrist_ok, r_wrist_adapt_rad, r_wrist_viol, _ = _assess_wrist_orientation_feasibility(
            pose_3d, R_body_from_mp, robot_r_hand_obs, *r_pose_indices, side="right",
            wrist_lo=self._r_wrist_lo, wrist_hi=self._r_wrist_hi,
            wrist_joint_names=RIGHT_WRIST_JOINTS, wrist_conf=r_wr_conf,
        )
        l_wrist_q, l_ori_err = _estimate_wrist_angles_in_body_frame(
            pose_3d, R_body_from_mp, robot_l_hand_obs, *l_pose_indices, side="left",
            prev_wrist_q=self._last_l_wrist_q, wrist_conf=l_wr_conf,
        )
        r_wrist_q, r_ori_err = _estimate_wrist_angles_in_body_frame(
            pose_3d, R_body_from_mp, robot_r_hand_obs, *r_pose_indices, side="right",
            prev_wrist_q=self._last_r_wrist_q, wrist_conf=r_wr_conf,
        )
        l_wrist_q = np.clip(l_wrist_q, self._l_wrist_lo, self._l_wrist_hi)
        r_wrist_q = np.clip(r_wrist_q, self._r_wrist_lo, self._r_wrist_hi)
        self._last_l_wrist_q = l_wrist_q.copy()
        self._last_r_wrist_q = r_wrist_q.copy()
        self._set_group_in_qpos(self._ik_data.qpos, LEFT_WRIST_JOINTS, l_wrist_q)
        self._set_group_in_qpos(self._ik_data.qpos, RIGHT_WRIST_JOINTS, r_wrist_q)

        # 6. Revo 5-finger hand joints, feasibility check & grip closure ratio
        l_hand_ok, l_hand_adapt_rad, l_hand_viol, l_hand_reasons = _assess_revo_hand_feasibility(
            robot_l_hand_obs, "left", self._l_hand_lo, self._l_hand_hi, self.left_hand_joint_names
        )
        r_hand_ok, r_hand_adapt_rad, r_hand_viol, r_hand_reasons = _assess_revo_hand_feasibility(
            robot_r_hand_obs, "right", self._r_hand_lo, self._r_hand_hi, self.right_hand_joint_names
        )
        l_hand_q, self._l_hand_missing_frames = self._smooth_hand_update(
            robot_l_hand_obs, "left", self._last_l_hand_q, self._l_hand_missing_frames
        )
        r_hand_q, self._r_hand_missing_frames = self._smooth_hand_update(
            robot_r_hand_obs, "right", self._last_r_hand_q, self._r_hand_missing_frames
        )
        if is_body_stationary:
            # When the upper body is stationary, suppress only sub-threshold finger micro-tremor (< 0.028 rad)
            # without blocking intentional isolated finger movements
            l_diff = l_hand_q - self._last_l_hand_q
            r_diff = r_hand_q - self._last_r_hand_q
            l_hand_q = np.where(np.abs(l_diff) < 0.028, self._last_l_hand_q, l_hand_q)
            r_hand_q = np.where(np.abs(r_diff) < 0.028, self._last_r_hand_q, r_hand_q)
        self._last_l_hand_q = l_hand_q.copy()
        self._last_r_hand_q = r_hand_q.copy()

        self._set_group_in_qpos(self._ik_data.qpos, self.left_hand_joint_names, l_hand_q)
        self._set_group_in_qpos(self._ik_data.qpos, self.right_hand_joint_names, r_hand_q)

        l_grip, _ = compute_hand_grip_aperture_and_curls(robot_l_hand_obs)
        r_grip, _ = compute_hand_grip_aperture_and_curls(robot_r_hand_obs)

        q_raw_out = self._ik_data.qpos[self.qpos_indices].copy()
        q_out = np.clip(q_raw_out, self.lower_limits, self.upper_limits)
        clip_viol = [
            name
            for name, raw_v, clp_v in zip(self.joint_names, q_raw_out, q_out)
            if abs(float(raw_v - clp_v)) > 1e-3
        ]

        # 7. Velocity & acceleration continuity guard (prevent sudden joint jumps)
        vel_limited_joints: list[str] = []
        acc_limited_joints: list[str] = []
        vel_adapt_sq = 0.0
        if self._has_prev_step and self._last_t_sec is not None and obs.timestamp > self._last_t_sec:
            dt_step = float(np.clip(obs.timestamp - self._last_t_sec, 1.0 / 120.0, 0.25))
            v_cand = (q_out - self._last_q_controlled) / dt_step
            vel_mask = np.abs(v_cand) > self._max_joint_vel + 1e-6
            if np.any(vel_mask):
                vel_limited_joints = [n for n, m in zip(self.joint_names, vel_mask) if bool(m)]
                v_cand = np.clip(v_cand, -self._max_joint_vel, self._max_joint_vel)
            a_cand = (v_cand - self._last_q_vel) / dt_step
            acc_mask = np.abs(a_cand) > self._max_joint_acc + 1e-6
            if np.any(acc_mask):
                acc_limited_joints = [n for n, m in zip(self.joint_names, acc_mask) if bool(m)]
                a_cand = np.clip(a_cand, -self._max_joint_acc, self._max_joint_acc)
                v_cand = np.clip(self._last_q_vel + a_cand * dt_step, -self._max_joint_vel, self._max_joint_vel)
            q_limited = np.clip(self._last_q_controlled + v_cand * dt_step, self.lower_limits, self.upper_limits)
            vel_adapt_sq = float(np.sum((q_out - q_limited) ** 2))
            q_out = q_limited
            self._last_q_vel = (q_out - self._last_q_controlled) / dt_step
            self._last_t_sec = float(obs.timestamp)
        else:
            if obs.timestamp > 0.0:
                self._last_t_sec = float(obs.timestamp)
            self._last_q_vel[:] = 0.0

        self._has_prev_step = True
        self._last_q_controlled = q_out.copy()

        # Assemble explicit PoseFeasibilityReport (never silently claim full achievability when adapted)
        all_limit_viol = list(dict.fromkeys(l_wrist_viol + r_wrist_viol + l_hand_viol + clip_viol))
        l_arm_reachable = bool(l_reach_excess <= 1e-3 and l_ik_conv and l_residual_m <= self.IK_CONVERGENCE_TOL_M + 0.015)
        r_arm_reachable = bool(r_reach_excess <= 1e-3 and r_ik_conv and r_residual_m <= self.IK_CONVERGENCE_TOL_M + 0.015)

        reasons: list[str] = []
        if not l_arm_reachable:
            reasons.append("left_arm_unreachable")
        if not r_arm_reachable:
            reasons.append("right_arm_unreachable")
        if l_sing:
            reasons.append("left_arm_singularity")
        if r_sing:
            reasons.append("right_arm_singularity")
        if not l_wrist_ok:
            reasons.append("left_wrist_limit_exceeded")
        if not r_wrist_ok:
            reasons.append("right_wrist_limit_exceeded")
        reasons.extend(l_hand_reasons)
        reasons.extend(r_hand_reasons)
        if h2h_avoided:
            reasons.append("hand_to_hand_collision_avoided")
        if l_torso_avoid or r_torso_avoid:
            reasons.append("torso_collision_avoided")
        elif self_col_detected:
            reasons.append("self_collision_avoided")
        if vel_limited_joints:
            reasons.append("joint_velocity_limited")
        if acc_limited_joints:
            reasons.append("joint_acceleration_limited")

        total_adapt_rad = float(
            math.sqrt(
                l_wrist_adapt_rad ** 2
                + r_wrist_adapt_rad ** 2
                + l_hand_adapt_rad ** 2
                + r_hand_adapt_rad ** 2
                + float(np.sum((q_raw_out - np.clip(q_raw_out, self.lower_limits, self.upper_limits)) ** 2))
                + vel_adapt_sq
            )
        )
        pose_achievable = bool(
            l_arm_reachable
            and r_arm_reachable
            and l_ik_conv
            and r_ik_conv
            and l_wrist_ok
            and r_wrist_ok
            and l_hand_ok
            and r_hand_ok
            and not self_col_detected
            and len(all_limit_viol) == 0
            and len(vel_limited_joints) == 0
            and len(acc_limited_joints) == 0
        )

        feasibility = PoseFeasibilityReport(
            pose_achievable=pose_achievable,
            left_arm_reachable=l_arm_reachable,
            right_arm_reachable=r_arm_reachable,
            left_arm_ik_converged=l_ik_conv,
            right_arm_ik_converged=r_ik_conv,
            left_arm_singularity=l_sing,
            right_arm_singularity=r_sing,
            left_arm_reach_excess_m=float(l_reach_excess),
            right_arm_reach_excess_m=float(r_reach_excess),
            left_arm_residual_m=float(l_residual_m),
            right_arm_residual_m=float(r_residual_m),
            left_wrist_within_limits=l_wrist_ok,
            right_wrist_within_limits=r_wrist_ok,
            left_wrist_adaptation_rad=float(l_wrist_adapt_rad),
            right_wrist_adaptation_rad=float(r_wrist_adapt_rad),
            left_hand_feasible=l_hand_ok,
            right_hand_feasible=r_hand_ok,
            left_hand_adaptation_rad=float(l_hand_adapt_rad),
            right_hand_adaptation_rad=float(r_hand_adapt_rad),
            joint_limit_violations=all_limit_viol,
            velocity_limited_joints=vel_limited_joints,
            acceleration_limited_joints=acc_limited_joints,
            self_collision_detected=self_col_detected,
            hand_to_hand_collision_avoided=h2h_avoided,
            torso_collision_avoided=bool(l_torso_avoid or r_torso_avoid),
            total_adaptation_error_rad=total_adapt_rad,
            target_residual_m=0.5 * (l_residual_m + r_residual_m),
            reasons=reasons,
        )

        # Construct per-joint confidence vector (39,) for confidence-adaptive downstream trajectory filtering
        sh_c = float(min(pose_vis[LEFT_SHOULDER], pose_vis[RIGHT_SHOULDER]))
        l_arm_c = 0.5 * (l_el_conf + l_wr_conf)
        r_arm_c = 0.5 * (r_el_conf + r_wr_conf)
        l_hand_c = float(robot_l_hand_obs.score) if robot_l_hand_obs is not None else 0.3
        r_hand_c = float(robot_r_hand_obs.score) if robot_r_hand_obs is not None else 0.3
        joint_conf = np.concatenate([
            np.full(3, sh_c),
            np.full(4, l_arm_c),
            np.full(3, l_wr_conf),
            np.full(len(self.left_hand_joint_names), l_hand_c),
            np.full(4, r_arm_c),
            np.full(3, r_wr_conf),
            np.full(len(self.right_hand_joint_names), r_hand_c),
        ])

        return RetargetResult(
            q_controlled=q_out,
            ik_position_error_m=0.5 * (err_l + err_r),
            left_wrist_target=p_l_wr_target,
            right_wrist_target=p_r_wr_target,
            q_lower_body=self._last_lower_body_q.copy(),
            pelvis_z_offset=0.0,
            pelvis_xy_offset=np.zeros(2, dtype=np.float64),
            left_grip_ratio=l_grip,
            right_grip_ratio=r_grip,
            ik_orientation_error_rad=0.5 * (l_ori_err + r_ori_err),
            joint_confidence=joint_conf,
            feasibility=feasibility,
        )
