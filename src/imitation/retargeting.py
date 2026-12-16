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
    HeadOrientationEstimate,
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
    pose_2d: np.ndarray | None = None,
    prev_waist_q: np.ndarray | None = None,
) -> np.ndarray:
    """Estimates [waist_yaw, waist_roll, waist_pitch] with camera-referenced torso yaw and balance bounds.

    Tracks upper-body yaw directly from shoulder line rotation in the horizontal plane (avoiding
    cancellation when a seated/standing user rotates shoulders and hips together), gated by shoulder
    confidence and optional 2D shoulder-width consistency.
    """
    l_sh = pose_3d[LEFT_SHOULDER]
    r_sh = pose_3d[RIGHT_SHOULDER]
    l_hip = pose_3d[LEFT_HIP]
    r_hip = pose_3d[RIGHT_HIP]

    sh_conf = 1.0
    hip_conf = 1.0
    if pose_visibility is not None:
        sh_conf = float(np.clip(min(pose_visibility[LEFT_SHOULDER], pose_visibility[RIGHT_SHOULDER]), 0.0, 1.0))
        hip_conf = float(np.clip(min(pose_visibility[LEFT_HIP], pose_visibility[RIGHT_HIP]), 0.0, 1.0))

    if sh_conf < 0.45:
        if prev_waist_q is not None:
            return prev_waist_q.copy()
        return np.zeros(3, dtype=np.float64)

    sh_horiz = np.array([l_sh[0] - r_sh[0], l_sh[2] - r_sh[2]], dtype=np.float64)
    sh_angle = math.atan2(sh_horiz[1], sh_horiz[0])

    # Monocular depth guard: when 2D shoulders are wide apart and |sh_angle| is tiny, suppress Z noise
    if pose_2d is not None and np.all(np.isfinite(pose_2d[[LEFT_SHOULDER, RIGHT_SHOULDER], :2])):
        dx_2d = abs(float(pose_2d[LEFT_SHOULDER, 0] - pose_2d[RIGHT_SHOULDER, 0]))
        if dx_2d > 0.24 and abs(sh_angle) < 0.06:
            sh_angle = 0.0

    # Soft deadzone (0.04 rad) around neutral facing pose, full tracking up to +-1.05 rad
    if abs(sh_angle) < 0.04:
        waist_yaw = 0.0
    else:
        signed_excess = math.copysign(abs(sh_angle) - 0.04, sh_angle)
        waist_yaw = float(np.clip(signed_excess * 0.92, -1.05, 1.05))

    if hip_conf < 0.55:
        waist_roll = 0.0
        waist_pitch = 0.0
    else:
        gain = (hip_conf - 0.55) / 0.45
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

    target = np.array([waist_yaw, waist_roll, waist_pitch], dtype=np.float64)
    if prev_waist_q is not None:
        delta = np.clip(target - prev_waist_q, -0.10, 0.10)
        target = prev_waist_q + 0.45 * delta
    return target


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
                np.clip(thumb_oppose * 0.75, -0.8, 0.8),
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


class HandContinuityState:
    """Explicit hand tracking continuity states preventing unintended neutral-pose resets."""

    TRACKING = "TRACKING"
    TEMPORARY_OCCLUSION = "TEMPORARY_OCCLUSION"
    RECOVERY = "RECOVERY"
    PROLONGED_LOSS = "PROLONGED_LOSS"


@dataclass
class HandStateTelemetry:
    """Per-hand continuity state, cause classification, and reset audit telemetry."""

    state: str = HandContinuityState.TRACKING
    cause: str = "none"
    time_in_state_s: float = 0.0
    unintended_neutral_resets: int = 0
    using_fresh_observation: bool = True
    effective_confidence: float = 1.0


class _HandContinuityStateMachine:
    """Explicit confidence-aware hand continuity state machine.

    Prevents abrupt returns to the initial/neutral pose during temporary hand overlap,
    held frames, identity ambiguity, or brief occlusion:
      - TRACKING: uses fresh, non-ambiguous valid observations and updates last safe pose.
      - TEMPORARY_OCCLUSION (<= 2.0 s): holds the last safe feasible target without decaying
        toward neutral and sets effective confidence >= 0.44 so downstream trajectory smoothing
        does not enter neutral_relax.
      - RECOVERY (0.25 s): smoothsteps from the held target to newly stabilized fresh targets.
      - PROLONGED_LOSS (> 2.0 s): gradually transitions over 1.5 s toward a defined safe resting
        hand posture (never snapping abruptly on frame 1).
    """

    TEMPORARY_OCCLUSION_MAX_S = 2.0
    RECOVERY_DURATION_S = 0.25
    PROLONGED_RELAX_DURATION_S = 1.5
    RECOVERY_STABLE_FRAMES = 1

    def __init__(self, side: str, safe_rest_q: np.ndarray) -> None:
        self.side = side
        self._safe_rest_q = safe_rest_q.copy()
        self.reset(safe_rest_q)

    def reset(self, init_q: np.ndarray | None = None) -> None:
        base = self._safe_rest_q if init_q is None else init_q
        self.state = HandContinuityState.TRACKING
        self.cause = "none"
        self._state_enter_t: float | None = None
        self._last_t: float | None = None
        self._mono_t: float = 0.0
        self._last_safe_hand_q = base.copy()
        self._recovery_start_q = base.copy()
        self._prolonged_start_q = base.copy()
        self._stable_fresh_count = 0
        self._held_streak_s = 0.0
        self._has_ever_tracked = False
        self.unintended_neutral_resets = 0

    def step(
        self,
        hand_obs: HandObservation | None,
        candidate_q: np.ndarray,
        t_sec: float,
        *,
        global_identity_ambiguous: bool = False,
        ik_failed: bool = False,
        safety_intervened: bool = False,
    ) -> tuple[np.ndarray, HandStateTelemetry]:
        if self._last_t is None:
            dt = 1.0 / 30.0
            self._mono_t = float(t_sec)
        elif float(t_sec) > self._last_t:
            dt = float(np.clip(float(t_sec) - self._last_t, 1e-3, 0.25))
            self._mono_t += dt
        else:
            dt = 1.0 / 30.0
            self._mono_t += dt
        self._last_t = float(t_sec)
        t_cur = self._mono_t
        if self._state_enter_t is None:
            self._state_enter_t = t_cur

        is_ambig = bool(
            global_identity_ambiguous
            or (hand_obs is not None and getattr(hand_obs, "identity_ambiguous", False))
        )
        is_held = bool(hand_obs is not None and (hand_obs.is_held or not getattr(hand_obs, "is_fresh", True)))
        is_occ = bool(hand_obs is not None and getattr(hand_obs, "is_occluded", False))
        lm_conf = (
            float(np.mean(hand_obs.landmark_confidence))
            if hand_obs is not None and getattr(hand_obs, "landmark_confidence", None) is not None and len(hand_obs.landmark_confidence) == 21
            else (float(hand_obs.score) if hand_obs is not None else 0.0)
        )
        id_conf = float(getattr(hand_obs, "identity_confidence", 1.0)) if hand_obs is not None else 0.0
        fresh_valid = bool(
            hand_obs is not None
            and not is_held
            and not is_ambig
            and hand_obs.tracking_valid
            and hand_obs.score >= 0.40
            and lm_conf >= 0.35
            and id_conf >= 0.35
        )

        # Determine cause independently of state
        if is_ambig:
            cause = "hand_identity_ambiguity"
        elif hand_obs is None:
            cause = "genuine_hand_disappearance"
        elif is_occ or is_held or not fresh_valid:
            cause = "hand_overlap_occlusion"
        elif ik_failed:
            cause = "ik_failure"
        elif safety_intervened:
            cause = "safety_intervention"
        else:
            cause = "none"

        if not self._has_ever_tracked:
            if fresh_valid:
                self._has_ever_tracked = True
                self.state = HandContinuityState.TRACKING
                self.cause = "none"
                self._state_enter_t = t_cur
                self._last_safe_hand_q = candidate_q.copy()
                eff_c = float(np.clip(min(hand_obs.score, lm_conf, id_conf), 0.45, 1.0))
                return candidate_q.copy(), HandStateTelemetry(
                    state=self.state,
                    cause="none",
                    time_in_state_s=0.0,
                    unintended_neutral_resets=self.unintended_neutral_resets,
                    using_fresh_observation=True,
                    effective_confidence=eff_c,
                )
            return self._safe_rest_q.copy(), HandStateTelemetry(
                state=HandContinuityState.PROLONGED_LOSS if hand_obs is None else HandContinuityState.TEMPORARY_OCCLUSION,
                cause=cause,
                time_in_state_s=max(0.0, t_cur - float(self._state_enter_t)),
                unintended_neutral_resets=0,
                using_fresh_observation=False,
                effective_confidence=0.40,
            )

        # Distinguish brief hand_stride interleaving (<= 0.12 s, not occluded/ambiguous) from true occlusion
        stride_hold_valid = bool(
            self.state in (HandContinuityState.TRACKING, HandContinuityState.RECOVERY)
            and hand_obs is not None
            and is_held
            and not is_occ
            and not is_ambig
            and hand_obs.score >= 0.40
            and lm_conf >= 0.35
            and id_conf >= 0.35
            and (self._held_streak_s + dt) <= 0.12
        )

        # State transitions after initial tracking was established
        if fresh_valid:
            self._held_streak_s = 0.0
            self._stable_fresh_count += 1
            if self.state in (HandContinuityState.TEMPORARY_OCCLUSION, HandContinuityState.PROLONGED_LOSS):
                if self._stable_fresh_count >= self.RECOVERY_STABLE_FRAMES:
                    self.state = HandContinuityState.RECOVERY
                    self._state_enter_t = t_cur
                    self._recovery_start_q = self._last_safe_hand_q.copy()
            elif self.state == HandContinuityState.RECOVERY:
                elapsed = max(0.0, t_cur - float(self._state_enter_t))
                if elapsed >= self.RECOVERY_DURATION_S:
                    self.state = HandContinuityState.TRACKING
                    self._state_enter_t = t_cur
        elif stride_hold_valid:
            self._held_streak_s += dt
            out_q = self._last_safe_hand_q.copy()
            eff_c = float(np.clip(min(hand_obs.score, lm_conf, id_conf), 0.55, 1.0))
            return out_q, HandStateTelemetry(
                state=self.state,
                cause="hand_stride_hold",
                time_in_state_s=max(0.0, t_cur - float(self._state_enter_t)),
                unintended_neutral_resets=self.unintended_neutral_resets,
                using_fresh_observation=False,
                effective_confidence=eff_c,
            )
        else:
            self._held_streak_s += dt
            self._stable_fresh_count = 0
            if self.state in (HandContinuityState.TRACKING, HandContinuityState.RECOVERY):
                self.state = HandContinuityState.TEMPORARY_OCCLUSION
                self._state_enter_t = t_cur
            elif self.state == HandContinuityState.TEMPORARY_OCCLUSION:
                elapsed = max(0.0, t_cur - float(self._state_enter_t))
                if elapsed >= self.TEMPORARY_OCCLUSION_MAX_S:
                    self.state = HandContinuityState.PROLONGED_LOSS
                    self._state_enter_t = t_cur
                    self._prolonged_start_q = self._last_safe_hand_q.copy()

        self.cause = cause
        time_in_state = max(0.0, t_cur - float(self._state_enter_t))

        if self.state == HandContinuityState.TRACKING:
            # If heavily occluded/flipped but still fresh_valid, apply strong damping without dropping to neutral
            out_q = candidate_q.copy()
            self._last_safe_hand_q = out_q.copy()
            eff_c = float(np.clip(min(hand_obs.score, lm_conf, id_conf) * (0.75 if is_occ else 1.0), 0.46, 1.0)) if hand_obs is not None else 0.46
            return out_q, HandStateTelemetry(
                state=self.state,
                cause=cause,
                time_in_state_s=time_in_state,
                unintended_neutral_resets=self.unintended_neutral_resets,
                using_fresh_observation=True,
                effective_confidence=eff_c,
            )

        if self.state == HandContinuityState.RECOVERY:
            s = float(np.clip(time_in_state / self.RECOVERY_DURATION_S, 0.0, 1.0))
            alpha = s * s * (3.0 - 2.0 * s)  # C1 smoothstep recovery ramp
            out_q = (1.0 - alpha) * self._recovery_start_q + alpha * candidate_q
            self._last_safe_hand_q = out_q.copy()
            eff_c = float(np.clip(0.55 + 0.45 * alpha, 0.45, 1.0))
            return out_q, HandStateTelemetry(
                state=self.state,
                cause="none",
                time_in_state_s=time_in_state,
                unintended_neutral_resets=self.unintended_neutral_resets,
                using_fresh_observation=True,
                effective_confidence=eff_c,
            )

        if self.state == HandContinuityState.TEMPORARY_OCCLUSION:
            # Hold last safe feasible robot pose strictly without decaying to neutral
            # Keep effective_confidence at 0.44 (> AdaptiveTrajectoryGenerator 0.35 neutral_relax threshold)
            out_q = self._last_safe_hand_q.copy()
            # Track unintended resets if out_q somehow snapped to neutral while non-neutral was held
            if float(np.linalg.norm(self._last_safe_hand_q - self._safe_rest_q)) > 0.25:
                if float(np.linalg.norm(out_q - self._safe_rest_q)) < 0.10:
                    self.unintended_neutral_resets += 1
            return out_q, HandStateTelemetry(
                state=self.state,
                cause=cause,
                time_in_state_s=time_in_state,
                unintended_neutral_resets=self.unintended_neutral_resets,
                using_fresh_observation=False,
                effective_confidence=0.46,
            )

        # PROLONGED_LOSS: gradual smoothstep transition over 1.5s to safe resting posture
        s = float(np.clip(time_in_state / self.PROLONGED_RELAX_DURATION_S, 0.0, 1.0))
        alpha = s * s * (3.0 - 2.0 * s)
        out_q = (1.0 - alpha) * self._prolonged_start_q + alpha * self._safe_rest_q
        self._last_safe_hand_q = out_q.copy()
        return out_q, HandStateTelemetry(
            state=self.state,
            cause=cause,
            time_in_state_s=time_in_state,
            unintended_neutral_resets=self.unintended_neutral_resets,
            using_fresh_observation=False,
            effective_confidence=0.25,
        )


@dataclass
class BimanualTelemetry:
    """Task-space bimanual coordination and relative fingertip/wrist error telemetry."""

    bimanual_active: bool = False
    relative_wrist_pos_error_m: float = 0.0
    relative_wrist_ori_error_rad: float = 0.0
    achieved_wrist_distance_m: float = 0.0
    desired_wrist_distance_m: float = 0.0
    thumb_tip_distance_m: float = 0.0
    index_tip_distance_m: float = 0.0
    min_interhand_finger_distance_m: float = 1.0
    finger_collision_avoided: bool = False
    fingertip_refinement_applied: bool = False


@dataclass
class IKFailureRecord:
    """Structured diagnostic record emitted whenever an arm IK solve fails, diverges, or holds on missing wrist evidence."""

    timestamp_s: float
    observation_age_s: float
    side: str
    failure_cause: str
    target_joint_config: list[float]
    elbow_confidence: float
    wrist_confidence: float
    solver_converged: bool
    residual_error_m: float
    active_joint_limits: list[str]
    active_collisions: list[str]
    held_previous_safe_pose: bool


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
    finger_collision_avoided: bool = False
    head_actuated: bool = False
    head_imitation_mode: str = "unsupported_no_neck_joints"
    head_yaw_error_rad: float = 0.0
    total_adaptation_error_rad: float = 0.0
    target_residual_m: float = 0.0
    reasons: list[str] = field(default_factory=list)
    ik_failure_records: list[IKFailureRecord] = field(default_factory=list)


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
    bimanual: BimanualTelemetry | None = None
    left_hand_state: HandStateTelemetry | None = None
    right_hand_state: HandStateTelemetry | None = None
    head_target_rpy: np.ndarray | None = None
    torso_yaw_rad: float = 0.0


def evaluate_heart_gesture_pose(
    model: mujoco.MjModel,
    data: mujoco.MjData,
    retargeter: UnitreeG1Retargeter,
    q_controlled: np.ndarray,
) -> dict[str, object]:
    """Evaluates world-frame heart-gesture shape, fingertip distances, symmetry, and geometry limits in MuJoCo."""
    d_eval = mujoco.MjData(model)
    d_eval.qpos[:] = retargeter._base_qpos
    d_eval.qpos[retargeter.qpos_indices] = np.clip(
        np.asarray(q_controlled, dtype=np.float64),
        retargeter.lower_limits,
        retargeter.upper_limits,
    )
    mujoco.mj_kinematics(model, d_eval)

    l_tips, r_tips = retargeter.get_fingertip_positions_world(d_eval)
    d_thumb = float(np.linalg.norm(l_tips["thumb"] - r_tips["thumb"]))
    d_index = float(np.linalg.norm(l_tips["index"] - r_tips["index"]))

    min_inter_dist = float("inf")
    for l_p in l_tips.values():
        for r_p in r_tips.values():
            min_inter_dist = min(min_inter_dist, float(np.linalg.norm(l_p - r_p)))

    thumb_mid = 0.5 * (l_tips["thumb"] + r_tips["thumb"])
    index_mid = 0.5 * (l_tips["index"] + r_tips["index"])
    heart_height_m = float(index_mid[2] - thumb_mid[2])  # +Z is up in MuJoCo world

    l_idx_mcp = d_eval.xpos[retargeter._l_index_0_body_id]
    r_idx_mcp = d_eval.xpos[retargeter._r_index_0_body_id]
    heart_width_m = float(np.linalg.norm(l_idx_mcp[:2] - r_idx_mcp[:2]))

    # Left-right Y mirror symmetry error around midpoint Y
    mid_y = float(0.5 * (l_idx_mcp[1] + r_idx_mcp[1]))
    sym_idx = abs((float(l_tips["index"][1]) - mid_y) + (float(r_tips["index"][1]) - mid_y))
    sym_thm = abs((float(l_tips["thumb"][1]) - mid_y) + (float(r_tips["thumb"][1]) - mid_y))
    symmetry_err = 0.5 * (sym_idx + sym_thm)

    # Ideal target tip clearance is 1.5 cm (non-penetrating touch); shape error combines tip gap + arch inversion penalty
    target_tip_gap = retargeter.MIN_FINGERTIP_CLEARANCE_M + 0.004
    shape_err = float(
        math.sqrt(
            max(0.0, d_thumb - target_tip_gap) ** 2
            + max(0.0, d_index - target_tip_gap) ** 2
            + symmetry_err ** 2
            + (0.10 if heart_height_m <= 0.01 else 0.0) ** 2
        )
    )
    return {
        "thumb_tip_distance_m": d_thumb,
        "index_tip_distance_m": d_index,
        "heart_height_m": heart_height_m,
        "heart_width_m": heart_width_m,
        "symmetry_error_m": float(symmetry_err),
        "min_interhand_finger_distance_m": float(min_inter_dist),
        "finger_penetration": bool(min_inter_dist < 0.008),
        "heart_shape_error_m": shape_err,
        "geometry_limitations": [
            "Revo index/middle/ring/pinky fingers have 2 planar flexion hinges and 0 MCP abduction DOFs, limiting curved pinch arch.",
            "Revo finger links have contype=0/conaffinity=0 in MJCF; penetration prevention relies on analytical fingertip clearance.",
        ],
    }


class UnitreeG1Retargeter:
    """Task-Space Prioritized IK Retargeter with Joint-Limit Barrier & Adaptive Singularity Damping."""

    def __init__(
        self,
        model: mujoco.MjModel,
        *,
        ik_iterations: int = 12,
        ik_damping: float = 0.045,
        mirror_robot: bool = True,
        enable_torso_head_assist: bool = False,
    ) -> None:
        self.model = model
        self._ik_data = mujoco.MjData(model)
        self.ik_iterations = int(ik_iterations)
        self.ik_damping = float(ik_damping)
        self.mirror_robot = bool(mirror_robot)
        self.enable_torso_head_assist = bool(enable_torso_head_assist)

        # Audit actual MJCF head/neck actuation capability (never fabricate head joints)
        self.head_joint_names: list[str] = []
        for jid in range(model.njnt):
            jname = mujoco.mj_id2name(model, mujoco.mjtObj.mjOBJ_JOINT, jid) or ""
            if "head" in jname.lower() or "neck" in jname.lower():
                self.head_joint_names.append(jname)
        self.has_actuated_head: bool = len(self.head_joint_names) > 0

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

        self._pelvis_body_id = mujoco.mj_name2id(model, mujoco.mjtObj.mjOBJ_BODY, "pelvis")
        self._torso_body_id = mujoco.mj_name2id(model, mujoco.mjtObj.mjOBJ_BODY, "torso_link")
        self._l_shoulder_body_id = mujoco.mj_name2id(model, mujoco.mjtObj.mjOBJ_BODY, "left_shoulder_pitch_link")
        self._l_elbow_body_id = mujoco.mj_name2id(model, mujoco.mjtObj.mjOBJ_BODY, "left_elbow_link")
        self._l_wrist_body_id = mujoco.mj_name2id(model, mujoco.mjtObj.mjOBJ_BODY, "left_wrist_pitch_link")
        self._l_wrist_yaw_body_id = mujoco.mj_name2id(model, mujoco.mjtObj.mjOBJ_BODY, "left_wrist_yaw_link")

        self._r_shoulder_body_id = mujoco.mj_name2id(model, mujoco.mjtObj.mjOBJ_BODY, "right_shoulder_pitch_link")
        self._r_elbow_body_id = mujoco.mj_name2id(model, mujoco.mjtObj.mjOBJ_BODY, "right_elbow_link")
        self._r_wrist_body_id = mujoco.mj_name2id(model, mujoco.mjtObj.mjOBJ_BODY, "right_wrist_pitch_link")
        self._r_wrist_yaw_body_id = mujoco.mj_name2id(model, mujoco.mjtObj.mjOBJ_BODY, "right_wrist_yaw_link")

        self._l_index_0_body_id = mujoco.mj_name2id(model, mujoco.mjtObj.mjOBJ_BODY, "left_hand_index_0_link")
        self._r_index_0_body_id = mujoco.mj_name2id(model, mujoco.mjtObj.mjOBJ_BODY, "right_hand_index_0_link")
        self._l_hip_roll_body_id = mujoco.mj_name2id(model, mujoco.mjtObj.mjOBJ_BODY, "left_hip_roll_link")
        self._r_hip_roll_body_id = mujoco.mj_name2id(model, mujoco.mjtObj.mjOBJ_BODY, "right_hip_roll_link")
        tip_specs = (
            ("thumb", "thumb_2_link", 0.026),
            ("index", "index_1_link", 0.030),
            ("middle", "middle_1_link", 0.032),
            ("ring", "ring_1_link", 0.030),
            ("pinky", "pinky_1_link", 0.025),
        )
        self._l_tip_body_specs: dict[str, tuple[int, float]] = {
            fname: (mujoco.mj_name2id(model, mujoco.mjtObj.mjOBJ_BODY, f"left_hand_{lname}"), off)
            for fname, lname, off in tip_specs
        }
        self._r_tip_body_specs: dict[str, tuple[int, float]] = {
            fname: (mujoco.mj_name2id(model, mujoco.mjtObj.mjOBJ_BODY, f"right_hand_{lname}"), off)
            for fname, lname, off in tip_specs
        }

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
        self._l_arm_missing_s = 0.0
        self._r_arm_missing_s = 0.0
        self._pose_missing_s = 0.0
        self._last_waist_q = np.zeros(3, dtype=np.float64)
        self._last_obs_ts: float | None = None
        self._l_hand_sm = _HandContinuityStateMachine("left", init_l_hand)
        self._r_hand_sm = _HandContinuityStateMachine("right", init_r_hand)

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

        self._l_wrist_qpos_idx = self._group_qpos_indices(LEFT_WRIST_JOINTS)
        self._l_wrist_dof_idx = self._group_dof_indices(LEFT_WRIST_JOINTS)
        self._r_wrist_qpos_idx = self._group_qpos_indices(RIGHT_WRIST_JOINTS)
        self._r_wrist_dof_idx = self._group_dof_indices(RIGHT_WRIST_JOINTS)
        self._l_wrist_lo, self._l_wrist_hi = self._group_limits(LEFT_WRIST_JOINTS)
        self._r_wrist_lo, self._r_wrist_hi = self._group_limits(RIGHT_WRIST_JOINTS)
        self._l_hand_lo, self._l_hand_hi = self._group_limits(LEFT_HAND_JOINTS)
        self._r_hand_lo, self._r_hand_hi = self._group_limits(RIGHT_HAND_JOINTS)

        # Pre-allocated Jacobian scratch buffers & cached arm+wrist indices (zero per-frame alloc)
        self._jac_elbow = np.zeros((3, model.nv), dtype=np.float64)
        self._jac_wrist = np.zeros((3, model.nv), dtype=np.float64)
        self._jac_r = np.zeros((3, model.nv), dtype=np.float64)
        self._jac_p = np.zeros((3, model.nv), dtype=np.float64)
        self._l_arm_wrist_dofs = np.concatenate([self._l_arm_dof_idx, self._l_wrist_dof_idx])
        self._r_arm_wrist_dofs = np.concatenate([self._r_arm_dof_idx, self._r_wrist_dof_idx])
        self._l_arm_wrist_qpos = np.concatenate([self._l_arm_qpos_idx, self._l_wrist_qpos_idx])
        self._r_arm_wrist_qpos = np.concatenate([self._r_arm_qpos_idx, self._r_wrist_qpos_idx])
        self._l_aw_lo = np.concatenate([self._l_arm_lo, self._l_wrist_lo])
        self._l_aw_hi = np.concatenate([self._l_arm_hi, self._l_wrist_hi])
        self._r_aw_lo = np.concatenate([self._r_arm_lo, self._r_wrist_lo])
        self._r_aw_hi = np.concatenate([self._r_arm_hi, self._r_wrist_hi])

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
            elif (
                "torso" in bname
                or "waist" in bname
                or "pelvis" in bname
                or "head" in bname
                or "hip" in bname
                or "knee" in bname
            ):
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
        self._l_arm_missing_s = 0.0
        self._r_arm_missing_s = 0.0
        self._pose_missing_s = 0.0
        self._last_waist_q = np.zeros(3, dtype=np.float64)
        self._last_obs_ts = None
        self._l_hand_sm.reset(init_l_hand)
        self._r_hand_sm.reset(init_r_hand)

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

    # Geometric clearance constants derived from Unitree G1 + Revo 5-finger MJCF collision geometry
    MIN_WRIST_CENTER_CLEARANCE_M = 0.068  # Actual wrist_yaw/pitch collision radius (~0.032m each + 4mm margin)
    MIN_HAND_SEPARATION_M = MIN_WRIST_CENTER_CLEARANCE_M
    MIN_FINGERTIP_CLEARANCE_M = 0.014  # Non-penetrating fingertip center clearance (2 * 6mm radius + 2mm)
    TORSO_CLEARANCE_RADIUS_M = 0.155  # Horizontal keep-out radius around torso & hip links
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
        """Evaluates arm reachability & torso/hip clearance and projects unreachable targets onto nearest feasible boundary."""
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

        # 2. G1 shoulder workspace envelope in torso frame
        wr_torso = R_torso_g1.T @ (p_wr - p_torso)
        wr_torso_proj = wr_torso.copy()
        if wr_torso_proj[0] < -0.18:
            wr_torso_proj[0] = -0.18
        if side == "left" and wr_torso_proj[1] < -0.14:
            wr_torso_proj[1] = -0.14
        elif side == "right" and wr_torso_proj[1] > 0.14:
            wr_torso_proj[1] = 0.14

        ws_shift = float(np.linalg.norm(wr_torso_proj - wr_torso))
        if ws_shift > 1e-4:
            reach_excess += ws_shift
            p_wr = p_torso + R_torso_g1 @ wr_torso_proj

        # 3. Torso + hip keep-out cylinder (extends down to z >= -0.45 so hanging arms clear hip_roll_link)
        wr_torso = R_torso_g1.T @ (p_wr - p_torso)
        if -0.45 <= wr_torso[2] <= 0.26:
            horiz = wr_torso[:2].copy()
            r_horiz = float(np.linalg.norm(horiz))
            req_r = self.TORSO_CLEARANCE_RADIUS_M if wr_torso[2] >= -0.26 else (self.TORSO_CLEARANCE_RADIUS_M + 0.03)
            if r_horiz < req_r:
                torso_avoided = True
                if r_horiz < 1e-4:
                    horiz = np.array([0.8, 0.6 if side == "left" else -0.6], dtype=np.float64)
                    r_horiz = float(np.linalg.norm(horiz))
                wr_torso[:2] = horiz * (req_r / r_horiz)
                p_wr = p_torso + R_torso_g1 @ wr_torso

        # 3b. Spherical hip-roll keep-out (0.160 m) to eliminate wrist-to-hip PD-lag grazing
        for hip_bid in (self._l_hip_roll_body_id, self._r_hip_roll_body_id):
            if hip_bid is not None and hip_bid >= 0:
                p_hip = self._ik_data.xpos[hip_bid]
                v_hip = p_wr - p_hip
                d_hip = float(np.linalg.norm(v_hip))
                if d_hip < 0.160:
                    torso_avoided = True
                    dir_hip = (v_hip / d_hip) if d_hip > 1e-4 else np.array([0.4, 0.8 if side == "left" else -0.8, 0.4], dtype=np.float64)
                    dir_hip = dir_hip / max(float(np.linalg.norm(dir_hip)), 1e-6)
                    p_wr = p_hip + dir_hip * 0.160

        # Keep elbow target outside torso keep-out cylinder & consistent with upper-arm length
        el_torso = R_torso_g1.T @ (p_el - p_torso)
        if -0.45 <= el_torso[2] <= 0.26:
            el_horiz = el_torso[:2].copy()
            r_el_horiz = float(np.linalg.norm(el_horiz))
            if r_el_horiz < self.TORSO_CLEARANCE_RADIUS_M + 0.015:
                torso_avoided = True
                if r_el_horiz < 1e-4:
                    el_horiz = np.array([0.4, 0.9 if side == "left" else -0.9], dtype=np.float64)
                    r_el_horiz = float(np.linalg.norm(el_horiz))
                el_torso[:2] = el_horiz * ((self.TORSO_CLEARANCE_RADIUS_M + 0.015) / r_el_horiz)
                p_el = p_torso + R_torso_g1 @ el_torso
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
        """Separates left and right wrist targets symmetrically only if closer than physical wrist geometry clearance."""
        diff = p_l_wr - p_r_wr
        dist = float(np.linalg.norm(diff))
        if dist >= self.MIN_WRIST_CENTER_CLEARANCE_M:
            return p_l_wr, p_r_wr, False
        if dist < 1e-5:
            sep_dir = R_torso_g1 @ np.array([0.0, 1.0, 0.0], dtype=np.float64)
        else:
            sep_dir = diff / dist
        push = 0.5 * (self.MIN_WRIST_CENTER_CLEARANCE_M - dist)
        return p_l_wr + push * sep_dir, p_r_wr - push * sep_dir, True

    def get_fingertip_positions_world(
        self, data: mujoco.MjData | None = None
    ) -> tuple[dict[str, np.ndarray], dict[str, np.ndarray]]:
        """Computes world-frame distal fingertip positions for all 5 fingers on both Revo hands."""
        d = self._ik_data if data is None else data
        l_tips: dict[str, np.ndarray] = {}
        r_tips: dict[str, np.ndarray] = {}
        for fname, (bid, tip_off_x) in self._l_tip_body_specs.items():
            if bid >= 0:
                R_b = d.xmat[bid].reshape(3, 3)
                l_tips[fname] = d.xpos[bid] + R_b[:, 0] * tip_off_x
        for fname, (bid, tip_off_x) in self._r_tip_body_specs.items():
            if bid >= 0:
                R_b = d.xmat[bid].reshape(3, 3)
                r_tips[fname] = d.xpos[bid] + R_b[:, 0] * tip_off_x
        return l_tips, r_tips

    @staticmethod
    def _compute_target_hand_rotation(
        pose_3d: np.ndarray,
        R_world_from_mp: np.ndarray,
        hand: HandObservation | None,
        elbow_idx: int,
        wrist_idx: int,
        index_idx: int,
        pinky_idx: int,
        *,
        mirror_y: bool = False,
    ) -> np.ndarray:
        """Builds target 3x3 rotation matrix matching G1 `wrist_yaw_link` axes `[x_fwd, y_cross, z_lat_pinky_to_index]`."""
        fa_w = R_world_from_mp @ (pose_3d[wrist_idx] - pose_3d[elbow_idx])
        fa_u = _safe_normalize(fa_w, np.array([1.0, 0.0, 0.0]))
        pose_hc = 0.5 * (pose_3d[index_idx] + pose_3d[pinky_idx])
        pose_fwd_w = _safe_normalize(R_world_from_mp @ (pose_hc - pose_3d[wrist_idx]), fa_u)
        pose_lat_w = _safe_normalize(
            R_world_from_mp @ (pose_3d[index_idx] - pose_3d[pinky_idx]),
            np.array([0.0, 0.0, 1.0]),
        )
        if mirror_y:
            mirror_mat = np.diag([1.0, -1.0, 1.0])
            pose_fwd_w = mirror_mat @ pose_fwd_w
            pose_lat_w = mirror_mat @ pose_lat_w

        hand_usable = (
            hand is not None
            and hand.score >= 0.40
            and not getattr(hand, "identity_ambiguous", False)
            and float(getattr(hand, "palm_orientation_jump_rad", 0.0)) < 1.10
        )
        if hand_usable and hand is not None:
            pts = hand.landmarks_3d
            hf_w = _safe_normalize(
                R_world_from_mp @ (0.5 * (pts[INDEX_MCP] + pts[RING_MCP]) - pts[HAND_WRIST]),
                pose_fwd_w,
            )
            hl_w = _safe_normalize(R_world_from_mp @ (pts[INDEX_MCP] - pts[PINKY_MCP]), pose_lat_w)
            if mirror_y:
                mirror_mat = np.diag([1.0, -1.0, 1.0])
                hf_w = mirror_mat @ hf_w
                hl_w = mirror_mat @ hl_w
            occ_scale = 0.35 if getattr(hand, "is_occluded", False) else 1.0
            lm_conf = getattr(hand, "landmark_confidence", None)
            palm_conf = (
                float(np.mean(lm_conf[[HAND_WRIST, INDEX_MCP, MIDDLE_MCP, RING_MCP, PINKY_MCP]]))
                if lm_conf is not None and len(lm_conf) == 21
                else 1.0
            )
            w_h = float(np.clip((hand.score - 0.35) / 0.30, 0.0, 1.0)) * 0.55 * occ_scale * float(np.clip(palm_conf, 0.2, 1.0))
            hand_fwd = _safe_normalize(w_h * hf_w + (1.0 - w_h) * pose_fwd_w, pose_fwd_w)
            hand_lat = _safe_normalize(w_h * hl_w + (1.0 - w_h) * pose_lat_w, pose_lat_w)
        else:
            hand_fwd = pose_fwd_w
            hand_lat = pose_lat_w

        x_h = hand_fwd
        z_h = _safe_normalize(hand_lat - float(np.dot(hand_lat, x_h)) * x_h, np.array([0.0, 0.0, 1.0]))
        y_h = _safe_normalize(np.cross(z_h, x_h), np.array([0.0, 1.0, 0.0]))
        return np.column_stack([x_h, y_h, z_h])

    def _solve_wrist_orientation_ik(
        self,
        *,
        wrist_yaw_body_id: int,
        wrist_qpos_idx: np.ndarray,
        wrist_dof_idx: np.ndarray,
        wrist_lo: np.ndarray,
        wrist_hi: np.ndarray,
        R_target: np.ndarray,
        wrist_prev: np.ndarray | None,
        wrist_conf: float,
    ) -> tuple[np.ndarray, float]:
        """Solves 3-DoF DLS orientation IK on `[wrist_roll, wrist_pitch, wrist_yaw]` in world frame."""
        if wrist_prev is not None:
            self._ik_data.qpos[wrist_qpos_idx] = np.clip(wrist_prev, wrist_lo, wrist_hi)
        else:
            self._ik_data.qpos[wrist_qpos_idx] = 0.0

        jacr = self._jac_r
        jacr.fill(0.0)
        reg = 0.012
        damp2 = 0.075 ** 2
        q_prev_ref = np.zeros(3, dtype=np.float64) if wrist_prev is None else wrist_prev

        for _ in range(6):
            mujoco.mj_kinematics(self.model, self._ik_data)
            R_curr = self._ik_data.xmat[wrist_yaw_body_id].reshape(3, 3)
            e_ori = 0.5 * (
                np.cross(R_curr[:, 0], R_target[:, 0])
                + np.cross(R_curr[:, 1], R_target[:, 1])
                + np.cross(R_curr[:, 2], R_target[:, 2])
            )
            if float(np.linalg.norm(e_ori)) < 0.01:
                break
            mujoco.mj_jacBody(self.model, self._ik_data, None, jacr, wrist_yaw_body_id)
            J = jacr[:, wrist_dof_idx]
            q_curr = self._ik_data.qpos[wrist_qpos_idx]
            H = J.T @ J + (damp2 + reg) * np.eye(3)
            g = J.T @ e_ori + reg * (q_prev_ref - q_curr)
            dq = np.clip(np.linalg.solve(H, g), -0.35, 0.35)
            self._ik_data.qpos[wrist_qpos_idx] = np.clip(q_curr + dq, wrist_lo, wrist_hi)

        q_solved = self._ik_data.qpos[wrist_qpos_idx].copy()
        if wrist_prev is not None:
            raw_diff = q_solved - wrist_prev
            abs_d = np.abs(raw_diff)
            w_db = 0.015
            w_shrunk = np.sign(raw_diff) * np.maximum(0.0, abs_d - w_db)
            w_alpha = np.clip(0.32 + 0.60 * np.clip(abs_d / 0.16, 0.0, 1.0) * float(np.clip(wrist_conf, 0.4, 1.0)), 0.25, 0.90)
            q_solved = np.clip(wrist_prev + np.clip(w_alpha * w_shrunk, -0.24, 0.24), wrist_lo, wrist_hi)
            self._ik_data.qpos[wrist_qpos_idx] = q_solved

        mujoco.mj_kinematics(self.model, self._ik_data)
        R_final = self._ik_data.xmat[wrist_yaw_body_id].reshape(3, 3)
        tr = float(np.trace(R_target.T @ R_final))
        ori_err_rad = float(math.acos(float(np.clip(0.5 * (tr - 1.0), -1.0, 1.0))))
        return q_solved, ori_err_rad

    def _resolve_bimanual_fingertip_coordination_and_collision(
        self,
        *,
        bimanual_active: bool,
        l_hand: HandObservation | None,
        r_hand: HandObservation | None,
        R_world_from_mp: np.ndarray,
        mirror_y: bool,
        p_l_wr_target: np.ndarray,
        p_r_wr_target: np.ndarray,
        p_l_el_target: np.ndarray,
        p_r_el_target: np.ndarray,
        prev_l_arm_q: np.ndarray,
        prev_r_arm_q: np.ndarray,
        l_el_conf: float,
        l_wr_conf: float,
        r_el_conf: float,
        r_wr_conf: float,
        p_torso_g1: np.ndarray,
        R_torso_g1: np.ndarray,
    ) -> tuple[bool, bool, float, float, float]:
        """Coordinates bimanual near-contact fingertip targets (e.g. heart) and prevents analytical finger penetration.

        Returns `(refinement_applied, finger_collision_avoided, d_thumb_m, d_index_m, min_inter_dist_m)`.
        """
        mujoco.mj_kinematics(self.model, self._ik_data)
        wr_dist_cur = float(
            np.linalg.norm(
                self._ik_data.xpos[self._l_wrist_body_id] - self._ik_data.xpos[self._r_wrist_body_id]
            )
        )
        # Fast path: max Revo wrist-to-tip reach is ~0.24 m/hand; if wrists are > 0.52 m apart, fingers cannot collide.
        if (not bimanual_active) and wr_dist_cur > 0.52:
            return (
                False,
                False,
                max(0.04, wr_dist_cur - 0.30),
                max(0.04, wr_dist_cur - 0.44),
                max(0.04, wr_dist_cur - 0.44),
            )

        l_tips, r_tips = self.get_fingertip_positions_world(self._ik_data)
        refinement_applied = False
        finger_col_avoided = False

        def _human_tip_dist(lm_idx: int) -> float | None:
            if l_hand is None or r_hand is None:
                return None
            if getattr(l_hand, "identity_ambiguous", False) or getattr(r_hand, "identity_ambiguous", False):
                return None
            lp_rel = R_world_from_mp @ (l_hand.landmarks_3d[lm_idx] - l_hand.landmarks_3d[HAND_WRIST])
            rp_rel = R_world_from_mp @ (r_hand.landmarks_3d[lm_idx] - r_hand.landmarks_3d[HAND_WRIST])
            if mirror_y:
                m_y = np.diag([1.0, -1.0, 1.0])
                lp_rel = m_y @ lp_rel
                rp_rel = m_y @ rp_rel
            # Scale human wrist-to-tip offset to Revo hand size (~1.0x)
            p_l_tip_hum = p_l_wr_target + lp_rel
            p_r_tip_hum = p_r_wr_target + rp_rel
            return float(np.linalg.norm(p_l_tip_hum - p_r_tip_hum))

        l_dofs = self._l_arm_wrist_dofs
        r_dofs = self._r_arm_wrist_dofs
        l_qidx = self._l_arm_wrist_qpos
        r_qidx = self._r_arm_wrist_qpos
        l_lo = self._l_aw_lo
        l_hi = self._l_aw_hi
        r_lo = self._r_aw_lo
        r_hi = self._r_aw_hi

        # 1. Coupled bimanual fingertip coordination when human thumb/index tips are intentionally close
        if bimanual_active and l_hand is not None and r_hand is not None:
            d_thumb_hum = _human_tip_dist(THUMB_TIP)
            d_index_hum = _human_tip_dist(INDEX_TIP)
            close_thumb = d_thumb_hum is not None and d_thumb_hum < 0.085
            close_index = d_index_hum is not None and d_index_hum < 0.085
            if close_thumb or close_index:
                refinement_applied = True
                jacp = self._jac_p
                jacp.fill(0.0)
                l_thumb_bid = self._l_tip_body_specs["thumb"][0]
                r_thumb_bid = self._r_tip_body_specs["thumb"][0]
                l_index_bid = self._l_tip_body_specs["index"][0]
                r_index_bid = self._r_tip_body_specs["index"][0]

                q_l0 = self._ik_data.qpos[l_qidx].copy()
                q_r0 = self._ik_data.qpos[r_qidx].copy()
                for _ in range(10):
                    mujoco.mj_kinematics(self.model, self._ik_data)
                    l_tips, r_tips = self.get_fingertip_positions_world(self._ik_data)
                    min_before = min(
                        (float(np.linalg.norm(lp - rp)) for lp in l_tips.values() for rp in r_tips.values()),
                        default=1.0,
                    )
                    rows_J = []
                    rows_e = []

                    if close_thumb and d_thumb_hum is not None:
                        vec_t = l_tips["thumb"] - r_tips["thumb"]
                        dist_t = float(np.linalg.norm(vec_t))
                        target_t = max(d_thumb_hum, self.MIN_FINGERTIP_CLEARANCE_M + 0.004)
                        u_t = (vec_t / dist_t) if dist_t > 1e-5 else np.array([0.0, 1.0, 0.0])
                        err_t = (dist_t - target_t) * u_t
                        mujoco.mj_jacBody(self.model, self._ik_data, jacp, None, l_thumb_bid)
                        Jl_t = jacp[:, l_dofs].copy()
                        mujoco.mj_jacBody(self.model, self._ik_data, jacp, None, r_thumb_bid)
                        Jr_t = jacp[:, r_dofs].copy()
                        rows_J.append(np.hstack([Jl_t, -Jr_t]))
                        rows_e.append(-err_t)

                    if close_index and d_index_hum is not None:
                        vec_i = l_tips["index"] - r_tips["index"]
                        dist_i = float(np.linalg.norm(vec_i))
                        target_i = max(d_index_hum, self.MIN_FINGERTIP_CLEARANCE_M + 0.004)
                        u_i = (vec_i / dist_i) if dist_i > 1e-5 else np.array([0.0, 1.0, 0.0])
                        err_i = (dist_i - target_i) * u_i
                        mujoco.mj_jacBody(self.model, self._ik_data, jacp, None, l_index_bid)
                        Jl_i = jacp[:, l_dofs].copy()
                        mujoco.mj_jacBody(self.model, self._ik_data, jacp, None, r_index_bid)
                        Jr_i = jacp[:, r_dofs].copy()
                        rows_J.append(np.hstack([Jl_i, -Jr_i]))
                        rows_e.append(-err_i)

                    if not rows_J:
                        break
                    J_bi = np.vstack(rows_J)
                    e_bi = np.concatenate(rows_e)
                    q_cat = np.concatenate([self._ik_data.qpos[l_qidx], self._ik_data.qpos[r_qidx]])
                    q0_cat = np.concatenate([q_l0, q_r0])
                    # Soft anchor to initial wrist/arm pose + damping for smooth bimanual posture
                    reg_bi = 0.010
                    H_bi = J_bi.T @ J_bi + (0.045 ** 2 + reg_bi) * np.eye(14)
                    g_bi = J_bi.T @ e_bi + reg_bi * (q0_cat - q_cat)
                    dq_bi = np.clip(np.linalg.solve(H_bi, g_bi), -0.18, 0.18)
                    q_next_l = np.clip(self._ik_data.qpos[l_qidx] + dq_bi[:7], l_lo, l_hi)
                    q_next_r = np.clip(self._ik_data.qpos[r_qidx] + dq_bi[7:], r_lo, r_hi)

                    # Commit step only if wrist clearance, finger clearance, and self-collision remain clean
                    save_l = self._ik_data.qpos[l_qidx].copy()
                    save_r = self._ik_data.qpos[r_qidx].copy()
                    self._ik_data.qpos[l_qidx] = q_next_l
                    self._ik_data.qpos[r_qidx] = q_next_r
                    mujoco.mj_kinematics(self.model, self._ik_data)
                    wr_dist = float(np.linalg.norm(self._ik_data.xpos[self._l_wrist_body_id] - self._ik_data.xpos[self._r_wrist_body_id]))
                    l_cand, r_cand = self.get_fingertip_positions_world(self._ik_data)
                    min_cand = min(
                        (float(np.linalg.norm(lp - rp)) for lp in l_cand.values() for rp in r_cand.values()),
                        default=1.0,
                    )
                    if (
                        wr_dist < self.MIN_WRIST_CENTER_CLEARANCE_M
                        or self._has_upper_body_self_collision()
                        or (min_cand < self.MIN_FINGERTIP_CLEARANCE_M and min_cand < min_before)
                    ):
                        self._ik_data.qpos[l_qidx] = save_l
                        self._ik_data.qpos[r_qidx] = save_r
                        mujoco.mj_kinematics(self.model, self._ik_data)
                        break

        # 2. Analytical inter-hand fingertip penetration guard across all 25 left-vs-right fingertip pairs
        jacp_sep = self._jac_p
        jacp_sep.fill(0.0)
        for _ in range(6):
            mujoco.mj_kinematics(self.model, self._ik_data)
            l_tips, r_tips = self.get_fingertip_positions_world(self._ik_data)
            min_dist = float("inf")
            min_lk, min_rk = "index", "index"
            min_vec = np.array([0.0, 1.0, 0.0], dtype=np.float64)
            for lk, l_p in l_tips.items():
                for rk, r_p in r_tips.items():
                    diff_lr = l_p - r_p
                    d_lr = float(np.linalg.norm(diff_lr))
                    if d_lr < min_dist:
                        min_dist = d_lr
                        min_lk, min_rk = lk, rk
                        min_vec = (diff_lr / d_lr) if d_lr > 1e-5 else (R_torso_g1 @ np.array([0.0, 1.0, 0.0]))
            if min_dist >= self.MIN_FINGERTIP_CLEARANCE_M:
                break
            finger_col_avoided = True
            e_sep = ((self.MIN_FINGERTIP_CLEARANCE_M + 0.003) - min_dist) * min_vec
            mujoco.mj_jacBody(self.model, self._ik_data, jacp_sep, None, self._l_tip_body_specs[min_lk][0])
            Jl_m = jacp_sep[:, l_dofs].copy()
            mujoco.mj_jacBody(self.model, self._ik_data, jacp_sep, None, self._r_tip_body_specs[min_rk][0])
            Jr_m = jacp_sep[:, r_dofs].copy()
            J_sep = np.hstack([Jl_m, -Jr_m])
            H_sep = J_sep.T @ J_sep + (0.045 ** 2) * np.eye(14)
            dq_sep = np.clip(np.linalg.solve(H_sep, J_sep.T @ e_sep), -0.18, 0.18)
            save_l = self._ik_data.qpos[l_qidx].copy()
            save_r = self._ik_data.qpos[r_qidx].copy()
            self._ik_data.qpos[l_qidx] = np.clip(save_l + dq_sep[:7], l_lo, l_hi)
            self._ik_data.qpos[r_qidx] = np.clip(save_r + dq_sep[7:], r_lo, r_hi)
            if self._has_upper_body_self_collision():
                self._ik_data.qpos[l_qidx] = save_l
                self._ik_data.qpos[r_qidx] = save_r
                mujoco.mj_kinematics(self.model, self._ik_data)
                break

        # Cartesian wrist fallback from CURRENT wrist positions if any finger pair still violates clearance
        for _ in range(3):
            mujoco.mj_kinematics(self.model, self._ik_data)
            l_tips, r_tips = self.get_fingertip_positions_world(self._ik_data)
            min_dist = float("inf")
            min_vec = np.array([0.0, 1.0, 0.0], dtype=np.float64)
            for l_p in l_tips.values():
                for r_p in r_tips.values():
                    diff_lr = l_p - r_p
                    d_lr = float(np.linalg.norm(diff_lr))
                    if d_lr < min_dist:
                        min_dist = d_lr
                        min_vec = (diff_lr / d_lr) if d_lr > 1e-5 else (R_torso_g1 @ np.array([0.0, 1.0, 0.0]))
            if min_dist >= self.MIN_FINGERTIP_CLEARANCE_M:
                break
            finger_col_avoided = True
            push = 0.5 * (self.MIN_FINGERTIP_CLEARANCE_M - min_dist + 0.003)
            cur_l_wr = self._ik_data.xpos[self._l_wrist_body_id].copy() + push * min_vec
            cur_r_wr = self._ik_data.xpos[self._r_wrist_body_id].copy() - push * min_vec
            self._solve_arm_ik(
                elbow_body_id=self._l_elbow_body_id,
                wrist_body_id=self._l_wrist_body_id,
                elbow_target=p_l_el_target,
                wrist_target=cur_l_wr,
                arm_qpos_idx=self._l_arm_qpos_idx,
                arm_dof_idx=self._l_arm_dof_idx,
                arm_lo=self._l_arm_lo,
                arm_hi=self._l_arm_hi,
                arm_neutral=self._l_arm_neutral,
                arm_prev=prev_l_arm_q,
                elbow_conf=l_el_conf,
                wrist_conf=l_wr_conf,
            )
            self._solve_arm_ik(
                elbow_body_id=self._r_elbow_body_id,
                wrist_body_id=self._r_wrist_body_id,
                elbow_target=p_r_el_target,
                wrist_target=cur_r_wr,
                arm_qpos_idx=self._r_arm_qpos_idx,
                arm_dof_idx=self._r_arm_dof_idx,
                arm_lo=self._r_arm_lo,
                arm_hi=self._r_arm_hi,
                arm_neutral=self._r_arm_neutral,
                arm_prev=prev_r_arm_q,
                elbow_conf=r_el_conf,
                wrist_conf=r_wr_conf,
            )

        mujoco.mj_kinematics(self.model, self._ik_data)
        l_tips, r_tips = self.get_fingertip_positions_world(self._ik_data)
        d_thumb = float(np.linalg.norm(l_tips["thumb"] - r_tips["thumb"])) if ("thumb" in l_tips and "thumb" in r_tips) else 1.0
        d_index = float(np.linalg.norm(l_tips["index"] - r_tips["index"])) if ("index" in l_tips and "index" in r_tips) else 1.0
        min_inter = min(
            (float(np.linalg.norm(lp - rp)) for lp in l_tips.values() for rp in r_tips.values()),
            default=1.0,
        )
        return refinement_applied, finger_col_avoided, d_thumb, d_index, min_inter

    def _has_upper_body_self_collision(self) -> bool:
        """Runs MuJoCo collision check on `self._ik_data` for non-adjacent arm/hand/torso self-collisions."""
        mujoco.mj_kinematics(self.model, self._ik_data)
        mujoco.mj_comPos(self.model, self._ik_data)
        mujoco.mj_collision(self.model, self._ik_data)
        for i in range(int(self._ik_data.ncon)):
            con = self._ik_data.contact[i]
            if con.dist >= 0.006:
                continue
            b1 = int(self.model.geom_bodyid[con.geom1])
            b2 = int(self.model.geom_bodyid[con.geom2])
            if b1 <= 0 or b2 <= 0:
                continue
            # Ignore adjacent parent-child links
            if self.model.body_parentid[b1] == b2 or self.model.body_parentid[b2] == b1:
                continue
            # Check hand-to-hand / arm-to-arm (2.5mm margin) and arm-to-torso/hip (6mm margin for PD-lag safety)
            l_r = (b1 in self._left_arm_body_ids and b2 in self._right_arm_body_ids) or (
                b2 in self._left_arm_body_ids and b1 in self._right_arm_body_ids
            )
            l_t = (b1 in self._left_arm_body_ids and b2 in self._torso_body_ids) or (
                b2 in self._left_arm_body_ids and b1 in self._torso_body_ids
            )
            r_t = (b1 in self._right_arm_body_ids and b2 in self._torso_body_ids) or (
                b2 in self._right_arm_body_ids and b1 in self._torso_body_ids
            )
            if l_r and con.dist < 0.0025:
                return True
            if (l_t or r_t) and con.dist < 0.006:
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
        jac_elbow = self._jac_elbow
        jac_wrist = self._jac_wrist
        jac_elbow.fill(0.0)
        jac_wrist.fill(0.0)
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
        """Retargets pose, head, torso, and bilateral 5-finger hands into coordinated robot-feasible targets."""
        if self._last_obs_ts is None:
            dt_obs = 1.0 / 30.0
            self._last_obs_ts = float(obs.timestamp)
        elif float(obs.timestamp) > self._last_obs_ts:
            dt_obs = float(np.clip(float(obs.timestamp) - self._last_obs_ts, 1.0 / 120.0, 0.25))
            self._last_obs_ts = float(obs.timestamp)
        else:
            dt_obs = 1.0 / 30.0

        head_est: HeadOrientationEstimate | None = getattr(obs, "head_orientation", None)
        head_target_rpy: np.ndarray | None = None
        if head_est is not None and head_est.valid:
            h_yaw = -head_est.yaw_rad if (not self.mirror_robot) else head_est.yaw_rad
            h_roll = -head_est.roll_rad if (not self.mirror_robot) else head_est.roll_rad
            head_target_rpy = np.array([h_yaw, head_est.pitch_rad, h_roll], dtype=np.float64)

        if not obs.pose_detected or obs.pose_3d is None:
            self._pose_missing_s += dt_obs
            neutral_q = self.neutral_controlled_q()
            if self._pose_missing_s > 1.5:
                s_rel = float(np.clip((self._pose_missing_s - 1.5) / 1.5, 0.0, 1.0))
                self._last_q_controlled = (1.0 - 0.04 * s_rel) * self._last_q_controlled + (0.04 * s_rel) * neutral_q

            l_hand_q, l_st = self._l_hand_sm.step(
                None, self._last_l_hand_q, obs.timestamp, ik_failed=True
            )
            r_hand_q, r_st = self._r_hand_sm.step(
                None, self._last_r_hand_q, obs.timestamp, ik_failed=True
            )
            self._last_l_hand_q = l_hand_q.copy()
            self._last_r_hand_q = r_hand_q.copy()
            self._last_q_controlled[10:21] = l_hand_q
            self._last_q_controlled[28:39] = r_hand_q
            if obs.timestamp > 0.0:
                self._last_t_sec = float(obs.timestamp)
            self._last_q_vel[:] = 0.0

            arm_conf = 0.30 if self._pose_missing_s <= 0.42 else (0.46 if self._pose_missing_s <= 1.5 else 0.20)
            joint_conf = np.full(len(self.joint_names), arm_conf, dtype=np.float64)
            if self._pose_missing_s <= 0.42:
                joint_conf[10:21] = min(float(l_st.effective_confidence), 0.30)
                joint_conf[28:39] = min(float(r_st.effective_confidence), 0.30)
            else:
                joint_conf[10:21] = float(l_st.effective_confidence)
                joint_conf[28:39] = float(r_st.effective_confidence)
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
                joint_confidence=joint_conf,
                left_hand_state=l_st,
                right_hand_state=r_st,
                head_target_rpy=head_target_rpy,
                torso_yaw_rad=float(self._last_waist_q[0]),
            )

        self._pose_missing_s = 0.0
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

        # 1. Waist orientation + honest head orientation handling
        waist_q = _estimate_waist_angles(
            pose_3d,
            pose_visibility=pose_vis,
            swap_sides=swap_sides,
            pose_2d=obs.pose_2d,
            prev_waist_q=self._last_waist_q,
        )
        head_imitation_mode = "unsupported_no_neck_joints"
        head_yaw_error_rad = 0.0
        if head_target_rpy is not None:
            h_yaw_des = float(head_target_rpy[0])
            if self.enable_torso_head_assist and not self.has_actuated_head:
                if abs(float(waist_q[0])) < 0.35:
                    assist_yaw = float(np.clip(waist_q[0] + 0.35 * h_yaw_des, -0.45, 0.45))
                    waist_q[0] = assist_yaw
                head_imitation_mode = "torso_assisted"
                head_yaw_error_rad = abs(h_yaw_des - float(waist_q[0]))
            else:
                head_yaw_error_rad = abs(h_yaw_des)
        self._last_waist_q = waist_q.copy()
        self._set_group_in_qpos(self._ik_data.qpos, WAIST_JOINTS, waist_q)
        mujoco.mj_kinematics(self.model, self._ik_data)

        # 2. World-stabilized pelvis/camera frame so arms compensate cleanly when torso rotates
        R_mp_from_pelvis = np.column_stack([
            np.array([0.0, 0.0, -1.0], dtype=np.float64),
            np.array([1.0, 0.0, 0.0], dtype=np.float64),
            np.array([0.0, -1.0, 0.0], dtype=np.float64),
        ])
        R_pelvis_from_mp = R_mp_from_pelvis.T
        R_pelvis_g1 = (
            self._ik_data.xmat[self._pelvis_body_id].reshape(3, 3)
            if self._pelvis_body_id >= 0
            else np.eye(3, dtype=np.float64)
        )
        R_world_from_mp = R_pelvis_g1 @ R_pelvis_from_mp
        R_mp_from_body, _, _ = _compute_human_body_frame(pose_3d, pose_visibility=pose_vis)
        R_body_from_mp = R_mp_from_body.T

        def human_arm_dirs_world(sh_i: int, el_i: int, wr_i: int) -> tuple[np.ndarray, np.ndarray]:
            ua_vec = pose_3d[el_i] - pose_3d[sh_i]
            fa_vec = pose_3d[wr_i] - pose_3d[el_i]
            ua_mp = _safe_normalize(ua_vec, np.array([0.0, 1.0, 0.0]))
            fa_mp = _safe_normalize(fa_vec, ua_mp)
            return R_pelvis_from_mp @ ua_mp, R_pelvis_from_mp @ fa_mp

        l_ua_w, l_fa_w = human_arm_dirs_world(LEFT_SHOULDER, LEFT_ELBOW, LEFT_WRIST)
        r_ua_w, r_fa_w = human_arm_dirs_world(RIGHT_SHOULDER, RIGHT_ELBOW, RIGHT_WRIST)

        if swap_sides:
            mirror_mat = np.diag([1.0, -1.0, 1.0])
            robot_l_ua, robot_l_fa = mirror_mat @ r_ua_w, mirror_mat @ r_fa_w
            robot_r_ua, robot_r_fa = mirror_mat @ l_ua_w, mirror_mat @ l_fa_w
            robot_l_hand_obs, robot_r_hand_obs = obs.right_hand, obs.left_hand
            l_pose_indices = (RIGHT_ELBOW, RIGHT_WRIST, RIGHT_INDEX, RIGHT_PINKY)
            r_pose_indices = (LEFT_ELBOW, LEFT_WRIST, LEFT_INDEX, LEFT_PINKY)
            l_el_conf, l_wr_conf = float(pose_vis[RIGHT_ELBOW]), float(pose_vis[RIGHT_WRIST])
            r_el_conf, r_wr_conf = float(pose_vis[LEFT_ELBOW]), float(pose_vis[LEFT_WRIST])
        else:
            robot_l_ua, robot_l_fa = l_ua_w, l_fa_w
            robot_r_ua, robot_r_fa = r_ua_w, r_fa_w
            robot_l_hand_obs, robot_r_hand_obs = obs.left_hand, obs.right_hand
            l_pose_indices = (LEFT_ELBOW, LEFT_WRIST, LEFT_INDEX, LEFT_PINKY)
            r_pose_indices = (RIGHT_ELBOW, RIGHT_WRIST, RIGHT_INDEX, RIGHT_PINKY)
            l_el_conf, l_wr_conf = float(pose_vis[LEFT_ELBOW]), float(pose_vis[LEFT_WRIST])
            r_el_conf, r_wr_conf = float(pose_vis[RIGHT_ELBOW]), float(pose_vis[RIGHT_WRIST])

        # 3. Project scaled world-frame arm targets from rotated shoulders & evaluate reachability
        R_torso_g1 = self._ik_data.xmat[self._torso_body_id].reshape(3, 3)
        p_torso_g1 = self._ik_data.xpos[self._torso_body_id].copy()

        l_sh_i, l_el_i, l_wr_i = (RIGHT_SHOULDER, RIGHT_ELBOW, RIGHT_WRIST) if swap_sides else (LEFT_SHOULDER, LEFT_ELBOW, LEFT_WRIST)
        r_sh_i, r_el_i, r_wr_i = (LEFT_SHOULDER, LEFT_ELBOW, LEFT_WRIST) if swap_sides else (RIGHT_SHOULDER, RIGHT_ELBOW, RIGHT_WRIST)
        l_hum_ua_len = float(np.linalg.norm(pose_3d[l_el_i] - pose_3d[l_sh_i]))
        l_hum_fa_len = float(np.linalg.norm(pose_3d[l_wr_i] - pose_3d[l_el_i]))
        l_hum_reach = float(np.linalg.norm(pose_3d[l_wr_i] - pose_3d[l_sh_i]))
        r_hum_ua_len = float(np.linalg.norm(pose_3d[r_el_i] - pose_3d[r_sh_i]))
        r_hum_fa_len = float(np.linalg.norm(pose_3d[r_wr_i] - pose_3d[r_el_i]))
        r_hum_reach = float(np.linalg.norm(pose_3d[r_wr_i] - pose_3d[r_sh_i]))

        l_overreach_m = max(0.0, l_hum_reach - max(0.72, 1.05 * (l_hum_ua_len + l_hum_fa_len)))
        r_overreach_m = max(0.0, r_hum_reach - max(0.72, 1.05 * (r_hum_ua_len + r_hum_fa_len)))

        p_l_sh = self._ik_data.xpos[self._l_shoulder_body_id].copy()
        p_l_el_intended = p_l_sh + self._l_upper_len * (R_pelvis_g1 @ robot_l_ua)
        p_l_wr_intended = p_l_el_intended + self._l_fore_len * (R_pelvis_g1 @ robot_l_fa)
        if l_overreach_m > 1e-4:
            dir_l = _safe_normalize(p_l_wr_intended - p_l_sh, R_pelvis_g1 @ robot_l_ua)
            p_l_wr_intended = p_l_wr_intended + dir_l * l_overreach_m

        p_r_sh = self._ik_data.xpos[self._r_shoulder_body_id].copy()
        p_r_el_intended = p_r_sh + self._r_upper_len * (R_pelvis_g1 @ robot_r_ua)
        p_r_wr_intended = p_r_el_intended + self._r_fore_len * (R_pelvis_g1 @ robot_r_fa)
        if r_overreach_m > 1e-4:
            dir_r = _safe_normalize(p_r_wr_intended - p_r_sh, R_pelvis_g1 @ robot_r_ua)
            p_r_wr_intended = p_r_wr_intended + dir_r * r_overreach_m

        # Coordinated bimanual relative wrist target preservation when hands approach intentionally
        both_arms_valid = (l_el_conf >= 0.45 or l_wr_conf >= 0.45) and (r_el_conf >= 0.45 or r_wr_conf >= 0.45)
        hum_wr_sep_raw = float(np.linalg.norm(pose_3d[l_wr_i] - pose_3d[r_wr_i]))
        avg_scale = float(
            np.clip(
                0.5
                * (
                    (self._l_upper_len + self._l_fore_len) / max(l_hum_ua_len + l_hum_fa_len, 0.35)
                    + (self._r_upper_len + self._r_fore_len) / max(r_hum_ua_len + r_hum_fa_len, 0.35)
                ),
                0.45,
                0.85,
            )
        )
        desired_bimanual_wr_dist_m = hum_wr_sep_raw * avg_scale
        bimanual_active = bool(both_arms_valid and desired_bimanual_wr_dist_m < 0.250 and l_overreach_m < 0.05 and r_overreach_m < 0.05)
        desired_rel_wr_vec = R_world_from_mp @ (pose_3d[l_wr_i] - pose_3d[r_wr_i])
        if swap_sides:
            desired_rel_wr_vec = np.diag([1.0, -1.0, 1.0]) @ desired_rel_wr_vec
        desired_rel_wr_vec = desired_rel_wr_vec * avg_scale

        if bimanual_active:
            bi_w = 0.75 * float(np.clip((0.250 - desired_bimanual_wr_dist_m) / 0.020, 0.0, 1.0))
            p_mid = 0.5 * (p_l_wr_intended + p_r_wr_intended)
            p_l_bi = p_mid + 0.5 * desired_rel_wr_vec
            p_r_bi = p_mid - 0.5 * desired_rel_wr_vec
            p_l_wr_intended = (1.0 - bi_w) * p_l_wr_intended + bi_w * p_l_bi
            p_r_wr_intended = (1.0 - bi_w) * p_r_wr_intended + bi_w * p_r_bi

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

        # Enforce physical wrist-geometry clearance (0.068 m) only when wrists would actually collide
        h2h_avoided = False
        if both_arms_valid:
            p_l_wr_target, p_r_wr_target, h2h_avoided = self._enforce_hand_to_hand_clearance(
                p_l_wr_target, p_r_wr_target, R_torso_g1
            )

        # 4. Per-Arm Confidence Gating (2.0s continuity hold) & Constrained Task-Space Prioritized IK
        # Hold arm safely when BOTH joints are low-conf OR when wrist itself is out-of-frame/occluded (< 0.38),
        # preventing BlazePose edge hallucinations from triggering spurious IK divergence/singularities.
        l_ik_conv = True
        l_sing = False
        l_arm_held = False
        if l_wr_conf < 0.38 or (l_el_conf < 0.45 and l_wr_conf < 0.45):
            l_arm_held = True
            self._l_arm_low_conf_frames += 1
            self._l_arm_missing_s += dt_obs
            if self._l_arm_missing_s <= 2.0:
                self._ik_data.qpos[self._l_arm_qpos_idx] = prev_l_arm_q
            else:
                self._ik_data.qpos[self._l_arm_qpos_idx] = 0.96 * prev_l_arm_q + 0.04 * self._l_arm_neutral
            err_l = 0.0
            l_residual_m = 0.0
        else:
            self._l_arm_low_conf_frames = 0
            self._l_arm_missing_s = 0.0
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
        r_arm_held = False
        if r_wr_conf < 0.38 or (r_el_conf < 0.45 and r_wr_conf < 0.45):
            r_arm_held = True
            self._r_arm_low_conf_frames += 1
            self._r_arm_missing_s += dt_obs
            if self._r_arm_missing_s <= 2.0:
                self._ik_data.qpos[self._r_arm_qpos_idx] = prev_r_arm_q
            else:
                self._ik_data.qpos[self._r_arm_qpos_idx] = 0.96 * prev_r_arm_q + 0.04 * self._r_arm_neutral
            err_r = 0.0
            r_residual_m = 0.0
        else:
            self._r_arm_low_conf_frames = 0
            self._r_arm_missing_s = 0.0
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

        # 5. True 3D Wrist Orientation IK + Explicit Limit Feasibility Assessment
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

        if l_wr_conf >= 0.45:
            R_l_target = self._compute_target_hand_rotation(
                pose_3d, R_world_from_mp, robot_l_hand_obs, *l_pose_indices, mirror_y=swap_sides
            )
            l_wrist_q, l_ori_err = self._solve_wrist_orientation_ik(
                wrist_yaw_body_id=self._l_wrist_yaw_body_id,
                wrist_qpos_idx=self._l_wrist_qpos_idx,
                wrist_dof_idx=self._l_wrist_dof_idx,
                wrist_lo=self._l_wrist_lo,
                wrist_hi=self._l_wrist_hi,
                R_target=R_l_target,
                wrist_prev=self._last_l_wrist_q,
                wrist_conf=l_wr_conf,
            )
        else:
            l_wrist_q = self._last_l_wrist_q.copy() if self._last_l_wrist_q is not None else np.zeros(3, dtype=np.float64)
            l_ori_err = 0.0
            self._set_group_in_qpos(self._ik_data.qpos, LEFT_WRIST_JOINTS, l_wrist_q)

        if r_wr_conf >= 0.45:
            R_r_target = self._compute_target_hand_rotation(
                pose_3d, R_world_from_mp, robot_r_hand_obs, *r_pose_indices, mirror_y=swap_sides
            )
            r_wrist_q, r_ori_err = self._solve_wrist_orientation_ik(
                wrist_yaw_body_id=self._r_wrist_yaw_body_id,
                wrist_qpos_idx=self._r_wrist_qpos_idx,
                wrist_dof_idx=self._r_wrist_dof_idx,
                wrist_lo=self._r_wrist_lo,
                wrist_hi=self._r_wrist_hi,
                R_target=R_r_target,
                wrist_prev=self._last_r_wrist_q,
                wrist_conf=r_wr_conf,
            )
        else:
            r_wrist_q = self._last_r_wrist_q.copy() if self._last_r_wrist_q is not None else np.zeros(3, dtype=np.float64)
            r_ori_err = 0.0
            self._set_group_in_qpos(self._ik_data.qpos, RIGHT_WRIST_JOINTS, r_wrist_q)

        self._last_l_wrist_q = l_wrist_q.copy()
        self._last_r_wrist_q = r_wrist_q.copy()

        # 6. Revo 5-finger hand joints + Explicit Continuity State Machine
        l_hand_ok, l_hand_adapt_rad, l_hand_viol, l_hand_reasons = _assess_revo_hand_feasibility(
            robot_l_hand_obs, "left", self._l_hand_lo, self._l_hand_hi, self.left_hand_joint_names
        )
        r_hand_ok, r_hand_adapt_rad, r_hand_viol, r_hand_reasons = _assess_revo_hand_feasibility(
            robot_r_hand_obs, "right", self._r_hand_lo, self._r_hand_hi, self.right_hand_joint_names
        )

        # Compute filtered candidate only when fresh valid observation is present; hold via state machine otherwise
        if robot_l_hand_obs is not None and getattr(robot_l_hand_obs, "is_fresh", True) and not getattr(robot_l_hand_obs, "identity_ambiguous", False):
            l_hand_cand, _ = self._smooth_hand_update(robot_l_hand_obs, "left", self._last_l_hand_q, 0)
        else:
            l_hand_cand = self._last_l_hand_q.copy()
        if robot_r_hand_obs is not None and getattr(robot_r_hand_obs, "is_fresh", True) and not getattr(robot_r_hand_obs, "identity_ambiguous", False):
            r_hand_cand, _ = self._smooth_hand_update(robot_r_hand_obs, "right", self._last_r_hand_q, 0)
        else:
            r_hand_cand = self._last_r_hand_q.copy()

        global_ambig = bool(getattr(obs, "hand_identity_ambiguous", False))
        l_hand_q, l_hand_state = self._l_hand_sm.step(
            robot_l_hand_obs,
            l_hand_cand,
            obs.timestamp,
            global_identity_ambiguous=global_ambig,
            ik_failed=(not l_ik_conv),
        )
        r_hand_q, r_hand_state = self._r_hand_sm.step(
            robot_r_hand_obs,
            r_hand_cand,
            obs.timestamp,
            global_identity_ambiguous=global_ambig,
            ik_failed=(not r_ik_conv),
        )

        if is_body_stationary and l_hand_state.state == HandContinuityState.TRACKING:
            l_diff = l_hand_q - self._last_l_hand_q
            l_hand_q = np.where(np.abs(l_diff) < 0.028, self._last_l_hand_q, l_hand_q)
        if is_body_stationary and r_hand_state.state == HandContinuityState.TRACKING:
            r_diff = r_hand_q - self._last_r_hand_q
            r_hand_q = np.where(np.abs(r_diff) < 0.028, self._last_r_hand_q, r_hand_q)

        self._last_l_hand_q = l_hand_q.copy()
        self._last_r_hand_q = r_hand_q.copy()
        self._set_group_in_qpos(self._ik_data.qpos, self.left_hand_joint_names, l_hand_q)
        self._set_group_in_qpos(self._ik_data.qpos, self.right_hand_joint_names, r_hand_q)

        # 6B. Coordinated bimanual fingertip refinement + analytical 25-pair finger penetration guard
        (
            bi_refined,
            finger_col_avoided,
            d_thumb_m,
            d_index_m,
            min_inter_finger_m,
        ) = self._resolve_bimanual_fingertip_coordination_and_collision(
            bimanual_active=bimanual_active,
            l_hand=robot_l_hand_obs if l_hand_state.state in (HandContinuityState.TRACKING, HandContinuityState.RECOVERY) else None,
            r_hand=robot_r_hand_obs if r_hand_state.state in (HandContinuityState.TRACKING, HandContinuityState.RECOVERY) else None,
            R_world_from_mp=R_world_from_mp,
            mirror_y=swap_sides,
            p_l_wr_target=p_l_wr_target,
            p_r_wr_target=p_r_wr_target,
            p_l_el_target=p_l_el_target,
            p_r_el_target=p_r_el_target,
            prev_l_arm_q=prev_l_arm_q,
            prev_r_arm_q=prev_r_arm_q,
            l_el_conf=l_el_conf,
            l_wr_conf=l_wr_conf,
            r_el_conf=r_el_conf,
            r_wr_conf=r_wr_conf,
            p_torso_g1=p_torso_g1,
            R_torso_g1=R_torso_g1,
        )
        self._last_l_wrist_q = self._ik_data.qpos[self._l_wrist_qpos_idx].copy()
        self._last_r_wrist_q = self._ik_data.qpos[self._r_wrist_qpos_idx].copy()

        # Real MuJoCo self-collision verification (after arms, wrists & hands are all set!)
        self_col_detected = bool(h2h_avoided or l_torso_avoid or r_torso_avoid or finger_col_avoided)
        if self._has_upper_body_self_collision():
            self_col_detected = True
            cand_l = self._ik_data.qpos[self._l_arm_qpos_idx].copy()
            cand_r = self._ik_data.qpos[self._r_arm_qpos_idx].copy()
            resolved = False
            for alpha_back in (0.85, 0.65, 0.45, 0.20, 0.0):
                self._ik_data.qpos[self._l_arm_qpos_idx] = (1.0 - alpha_back) * prev_l_arm_q + alpha_back * cand_l
                self._ik_data.qpos[self._r_arm_qpos_idx] = (1.0 - alpha_back) * prev_r_arm_q + alpha_back * cand_r
                if not self._has_upper_body_self_collision():
                    resolved = True
                    break
            if not resolved:
                for alpha_n in (0.35, 0.70, 1.0):
                    self._ik_data.qpos[self._l_arm_qpos_idx] = (1.0 - alpha_n) * prev_l_arm_q + alpha_n * self._l_arm_neutral
                    self._ik_data.qpos[self._r_arm_qpos_idx] = (1.0 - alpha_n) * prev_r_arm_q + alpha_n * self._r_arm_neutral
                    if not self._has_upper_body_self_collision():
                        break
            mujoco.mj_kinematics(self.model, self._ik_data)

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
        dt_step = None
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

            # Verify clamped intermediate step is also collision-free; hold safe previous arms if needed
            self._ik_data.qpos[self.qpos_indices] = q_out
            if self._has_upper_body_self_collision():
                self_col_detected = True
                l_ctrl_slice = slice(3, 7)
                r_ctrl_slice = slice(21, 25)
                q_safe_col = q_out.copy()
                q_safe_col[l_ctrl_slice] = prev_l_arm_q
                q_safe_col[r_ctrl_slice] = prev_r_arm_q
                self._ik_data.qpos[self.qpos_indices] = q_safe_col
                if not self._has_upper_body_self_collision():
                    q_out = q_safe_col
                else:
                    q_out = self._last_q_controlled.copy()

        # Verify final q_out keeps analytical 25-pair fingertip clearance >= MIN_FINGERTIP_CLEARANCE_M
        self._ik_data.qpos[self.qpos_indices] = q_out
        mujoco.mj_kinematics(self.model, self._ik_data)
        wr_dist_fin = float(
            np.linalg.norm(
                self._ik_data.xpos[self._l_wrist_body_id] - self._ik_data.xpos[self._r_wrist_body_id]
            )
        )
        if bimanual_active or wr_dist_fin <= 0.52:
            l_dofs_fin = self._l_arm_wrist_dofs
            r_dofs_fin = self._r_arm_wrist_dofs
            l_qidx_fin = self._l_arm_wrist_qpos
            r_qidx_fin = self._r_arm_wrist_qpos
            l_lo_fin = self._l_aw_lo
            l_hi_fin = self._l_aw_hi
            r_lo_fin = self._r_aw_lo
            r_hi_fin = self._r_aw_hi
            jacp_fin = self._jac_p
            jacp_fin.fill(0.0)
            for _ in range(4):
                mujoco.mj_kinematics(self.model, self._ik_data)
                lt_f, rt_f = self.get_fingertip_positions_world(self._ik_data)
                min_f = float("inf")
                min_lk, min_rk = "index", "index"
                min_v = np.array([0.0, 1.0, 0.0], dtype=np.float64)
                for lk, lp in lt_f.items():
                    for rk, rp in rt_f.items():
                        dlr = lp - rp
                        dval = float(np.linalg.norm(dlr))
                        if dval < min_f:
                            min_f = dval
                            min_lk, min_rk = lk, rk
                            min_v = (dlr / dval) if dval > 1e-5 else (R_torso_g1 @ np.array([0.0, 1.0, 0.0]))
                if min_f >= self.MIN_FINGERTIP_CLEARANCE_M:
                    break
                finger_col_avoided = True
                self_col_detected = True
                e_sep = ((self.MIN_FINGERTIP_CLEARANCE_M + 0.002) - min_f) * min_v
                mujoco.mj_jacBody(self.model, self._ik_data, jacp_fin, None, self._l_tip_body_specs[min_lk][0])
                Jl_f = jacp_fin[:, l_dofs_fin].copy()
                mujoco.mj_jacBody(self.model, self._ik_data, jacp_fin, None, self._r_tip_body_specs[min_rk][0])
                Jr_f = jacp_fin[:, r_dofs_fin].copy()
                J_f = np.hstack([Jl_f, -Jr_f])
                H_f = J_f.T @ J_f + (0.045 ** 2) * np.eye(14)
                dq_f = np.clip(np.linalg.solve(H_f, J_f.T @ e_sep), -0.18, 0.18)
                save_lf = self._ik_data.qpos[l_qidx_fin].copy()
                save_rf = self._ik_data.qpos[r_qidx_fin].copy()
                self._ik_data.qpos[l_qidx_fin] = np.clip(save_lf + dq_f[:7], l_lo_fin, l_hi_fin)
                self._ik_data.qpos[r_qidx_fin] = np.clip(save_rf + dq_f[7:], r_lo_fin, r_hi_fin)
                if self._has_upper_body_self_collision():
                    self._ik_data.qpos[l_qidx_fin] = save_lf
                    self._ik_data.qpos[r_qidx_fin] = save_rf
                    break
            q_out = np.clip(self._ik_data.qpos[self.qpos_indices].copy(), self.lower_limits, self.upper_limits)
            self._ik_data.qpos[self.qpos_indices] = q_out
            mujoco.mj_kinematics(self.model, self._ik_data)
            lt_f, rt_f = self.get_fingertip_positions_world(self._ik_data)
            min_inter_finger_m = min(
                (float(np.linalg.norm(lp - rp)) for lp in lt_f.values() for rp in rt_f.values()),
                default=1.0,
            )
            if min_inter_finger_m < self.MIN_FINGERTIP_CLEARANCE_M and self._has_prev_step:
                for blend_prev in (0.5, 0.0):
                    q_cand = blend_prev * q_out + (1.0 - blend_prev) * self._last_q_controlled
                    self._ik_data.qpos[self.qpos_indices] = q_cand
                    mujoco.mj_kinematics(self.model, self._ik_data)
                    if not self._has_upper_body_self_collision():
                        lt_c, rt_c = self.get_fingertip_positions_world(self._ik_data)
                        mc = min((float(np.linalg.norm(lp - rp)) for lp in lt_c.values() for rp in rt_c.values()), default=1.0)
                        if mc >= min_inter_finger_m:
                            q_out = q_cand
                            min_inter_finger_m = mc
                            lt_f, rt_f = lt_c, rt_c
                            if mc >= self.MIN_FINGERTIP_CLEARANCE_M:
                                break
                self._ik_data.qpos[self.qpos_indices] = q_out
                mujoco.mj_kinematics(self.model, self._ik_data)

            d_thumb_m = float(np.linalg.norm(lt_f["thumb"] - rt_f["thumb"])) if ("thumb" in lt_f and "thumb" in rt_f) else 1.0
            d_index_m = float(np.linalg.norm(lt_f["index"] - rt_f["index"])) if ("index" in lt_f and "index" in rt_f) else 1.0
        else:
            d_thumb_m = max(0.04, wr_dist_fin - 0.30)
            d_index_m = max(0.04, wr_dist_fin - 0.44)
            min_inter_finger_m = max(0.04, wr_dist_fin - 0.44)

        if dt_step is not None:
            self._last_q_vel = (q_out - self._last_q_controlled) / dt_step
            self._last_t_sec = float(obs.timestamp)
        else:
            if obs.timestamp > 0.0:
                self._last_t_sec = float(obs.timestamp)
            self._last_q_vel[:] = 0.0

        self._has_prev_step = True
        self._last_q_controlled = q_out.copy()
        self._last_l_wrist_q = self._ik_data.qpos[self._l_wrist_qpos_idx].copy()
        self._last_r_wrist_q = self._ik_data.qpos[self._r_wrist_qpos_idx].copy()

        if (not l_arm_held) and (l_el_conf >= 0.45 or l_wr_conf >= 0.45):
            l_residual_m = float(np.linalg.norm(p_l_wr_intended - self._ik_data.xpos[self._l_wrist_body_id]))
        if (not r_arm_held) and (r_el_conf >= 0.45 or r_wr_conf >= 0.45):
            r_residual_m = float(np.linalg.norm(p_r_wr_intended - self._ik_data.xpos[self._r_wrist_body_id]))

        achieved_wr_vec = self._ik_data.xpos[self._l_wrist_body_id] - self._ik_data.xpos[self._r_wrist_body_id]
        achieved_wr_dist_m = float(np.linalg.norm(achieved_wr_vec))
        rel_wr_pos_err_m = float(np.linalg.norm(achieved_wr_vec - desired_rel_wr_vec)) if bimanual_active else 0.0
        bimanual_tel = BimanualTelemetry(
            bimanual_active=bimanual_active,
            relative_wrist_pos_error_m=rel_wr_pos_err_m,
            relative_wrist_ori_error_rad=0.5 * (l_ori_err + r_ori_err),
            achieved_wrist_distance_m=achieved_wr_dist_m,
            desired_wrist_distance_m=desired_bimanual_wr_dist_m,
            thumb_tip_distance_m=d_thumb_m,
            index_tip_distance_m=d_index_m,
            min_interhand_finger_distance_m=min_inter_finger_m,
            finger_collision_avoided=finger_col_avoided,
            fingertip_refinement_applied=bi_refined,
        )

        # Assemble explicit PoseFeasibilityReport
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
        if finger_col_avoided:
            reasons.append("finger_collision_avoided")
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

        # Build explicit IKFailureRecord entries whenever an arm solver fails, cannot reach, or holds on missing wrist
        obs_age_s = float(getattr(obs, "hand_result_age_s", 0.0))
        active_cols: list[str] = []
        if h2h_avoided:
            active_cols.append("hand_to_hand")
        if finger_col_avoided:
            active_cols.append("finger_clearance")
        if l_torso_avoid or r_torso_avoid:
            active_cols.append("torso_keepout")
        if self_col_detected:
            active_cols.append("upper_body_self_collision")

        active_arm_limits: list[str] = []
        for j_i, (lo_i, hi_i) in enumerate(zip(self.lower_limits, self.upper_limits)):
            if abs(float(q_out[j_i] - lo_i)) < 1e-3 or abs(float(q_out[j_i] - hi_i)) < 1e-3:
                active_arm_limits.append(self.joint_names[j_i])

        ik_failure_records: list[IKFailureRecord] = []
        for s_name, arm_held, arm_reach_ok, arm_conv, arm_sing, reach_ex, res_m, el_c, wr_c, arm_slice in (
            ("left", l_arm_held, l_arm_reachable, l_ik_conv, l_sing, l_reach_excess, l_residual_m, l_el_conf, l_wr_conf, slice(3, 10)),
            ("right", r_arm_held, r_arm_reachable, r_ik_conv, r_sing, r_reach_excess, r_residual_m, r_el_conf, r_wr_conf, slice(21, 28)),
        ):
            if arm_held or (not arm_reach_ok) or (not arm_conv):
                if arm_held:
                    cause = "out_of_frame_or_occluded_wrist"
                elif reach_ex > 1e-3:
                    cause = "unreachable_target"
                elif len(active_cols) > 0:
                    cause = "collision_constrained"
                elif arm_sing:
                    cause = "singularity"
                elif any((s_name in lim) and ("wrist" in lim or "shoulder" in lim or "elbow" in lim) for lim in active_arm_limits):
                    cause = "joint_limit_active"
                else:
                    cause = "non_converged"
                ik_failure_records.append(
                    IKFailureRecord(
                        timestamp_s=float(obs.timestamp),
                        observation_age_s=obs_age_s,
                        side=s_name,
                        failure_cause=cause,
                        target_joint_config=[round(float(x), 4) for x in q_out[arm_slice]],
                        elbow_confidence=float(el_c),
                        wrist_confidence=float(wr_c),
                        solver_converged=bool(arm_conv),
                        residual_error_m=float(res_m),
                        active_joint_limits=[lim for lim in active_arm_limits if s_name in lim],
                        active_collisions=list(active_cols),
                        held_previous_safe_pose=bool(arm_held or (self_col_detected and not arm_conv)),
                    )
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
            finger_collision_avoided=finger_col_avoided,
            head_actuated=self.has_actuated_head,
            head_imitation_mode=head_imitation_mode,
            head_yaw_error_rad=float(head_yaw_error_rad),
            total_adaptation_error_rad=total_adapt_rad,
            target_residual_m=0.5 * (l_residual_m + r_residual_m),
            reasons=reasons,
            ik_failure_records=ik_failure_records,
        )

        sh_c = float(min(pose_vis[LEFT_SHOULDER], pose_vis[RIGHT_SHOULDER]))
        l_arm_c = 0.5 * (l_el_conf + l_wr_conf) if (l_el_conf >= 0.45 or l_wr_conf >= 0.45 or self._l_arm_missing_s > 2.0) else 0.46
        r_arm_c = 0.5 * (r_el_conf + r_wr_conf) if (r_el_conf >= 0.45 or r_wr_conf >= 0.45 or self._r_arm_missing_s > 2.0) else 0.46
        l_hand_c = float(l_hand_state.effective_confidence)
        r_hand_c = float(r_hand_state.effective_confidence)
        joint_conf = np.concatenate([
            np.full(3, sh_c),
            np.full(4, l_arm_c),
            np.full(3, l_wr_conf if l_wr_conf >= 0.45 else 0.46),
            np.full(len(self.left_hand_joint_names), l_hand_c),
            np.full(4, r_arm_c),
            np.full(3, r_wr_conf if r_wr_conf >= 0.45 else 0.46),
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
            bimanual=bimanual_tel,
            left_hand_state=l_hand_state,
            right_hand_state=r_hand_state,
            head_target_rpy=head_target_rpy,
            torso_yaw_rad=float(waist_q[0]),
        )
