"""Human-to-Humanoid upper-body and Revo 5-finger hand retargeting with temporally-regularized Jacobian IK."""

from __future__ import annotations

from dataclasses import dataclass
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

# Legacy 3-finger fallback list if someone loads the old g1_with_hands.xml
LEFT_HAND_JOINTS_DEX3 = [
    "left_hand_thumb_0_joint",
    "left_hand_thumb_1_joint",
    "left_hand_thumb_2_joint",
    "left_hand_middle_0_joint",
    "left_hand_middle_1_joint",
    "left_hand_index_0_joint",
    "left_hand_index_1_joint",
]

RIGHT_HAND_JOINTS_DEX3 = [
    "right_hand_thumb_0_joint",
    "right_hand_thumb_1_joint",
    "right_hand_thumb_2_joint",
    "right_hand_middle_0_joint",
    "right_hand_middle_1_joint",
    "right_hand_index_0_joint",
    "right_hand_index_1_joint",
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
    """Constructs a stable orthonormal torso basis aligned with humanoid (+X forward, +Y left, +Z up).

    When hips are occluded/low-confidence in upper-body webcam shots, blends with gravity vertical
    (0, -1, 0) so the torso reference frame does not wobble.
    """
    l_sh = pose_3d[LEFT_SHOULDER]
    r_sh = pose_3d[RIGHT_SHOULDER]
    l_hip = pose_3d[LEFT_HIP]
    r_hip = pose_3d[RIGHT_HIP]

    shoulder_center = 0.5 * (l_sh + r_sh)
    hip_center = 0.5 * (l_hip + r_hip)

    hip_conf = 1.0
    if pose_visibility is not None:
        hip_conf = float(np.clip(min(pose_visibility[LEFT_HIP], pose_visibility[RIGHT_HIP]), 0.0, 1.0))

    raw_up = _safe_normalize(shoulder_center - hip_center, np.array([0.0, -1.0, 0.0]))
    gravity_up = np.array([0.0, -1.0, 0.0], dtype=np.float64)
    # Blend with gravity vertical when hip visibility is weak to eliminate upper-body wobble
    w_hip = 0.65 * hip_conf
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
    """Estimates [waist_yaw, waist_roll, waist_pitch] in radians with hip-visibility damping."""
    l_sh = pose_3d[LEFT_SHOULDER]
    r_sh = pose_3d[RIGHT_SHOULDER]
    l_hip = pose_3d[LEFT_HIP]
    r_hip = pose_3d[RIGHT_HIP]

    hip_conf = 1.0
    if pose_visibility is not None:
        hip_conf = float(np.clip(min(pose_visibility[LEFT_HIP], pose_visibility[RIGHT_HIP]), 0.0, 1.0))
    # Attenuate waist motion if hips are out of frame so robot torso stays rock solid
    gain = 0.25 + 0.75 * hip_conf

    shoulder_center = 0.5 * (l_sh + r_sh)
    hip_center = 0.5 * (l_hip + r_hip)

    sh_horiz = np.array([l_sh[0] - r_sh[0], l_sh[2] - r_sh[2]], dtype=np.float64)
    hip_horiz = np.array([l_hip[0] - r_hip[0], l_hip[2] - r_hip[2]], dtype=np.float64)
    sh_angle = math.atan2(sh_horiz[1], sh_horiz[0])
    hip_angle = math.atan2(hip_horiz[1], hip_horiz[0])
    yaw_diff = math.atan2(math.sin(sh_angle - hip_angle), math.cos(sh_angle - hip_angle))
    waist_yaw = float(np.clip(yaw_diff * 0.75 * gain, -0.65, 0.65))

    torso = shoulder_center - hip_center
    up_component = max(-torso[1], 0.20)
    sh_dir = _safe_normalize(l_sh - r_sh, np.array([1.0, 0.0, 0.0]))
    fwd_dir = _safe_normalize(np.cross(sh_dir, np.array([0.0, -1.0, 0.0])), np.array([0.0, 0.0, -1.0]))

    lateral_lean = float(np.dot(torso, sh_dir))
    forward_lean = float(np.dot(torso, fwd_dir))

    waist_roll = float(np.clip(math.atan2(-lateral_lean, up_component) * 0.65 * gain, -0.35, 0.35))
    waist_pitch = float(np.clip(math.atan2(forward_lean, up_component) * 0.60 * gain, -0.30, 0.35))

    if swap_sides:
        waist_yaw = -waist_yaw
        waist_roll = -waist_roll

    return np.array([waist_yaw, waist_roll, waist_pitch], dtype=np.float64)


def _finger_curl_pair(pts: np.ndarray, mcp: int, pip: int, dip: int, tip: int) -> tuple[float, float]:
    """Computes normalized proximal (MCP) and distal (PIP+DIP) curl ratios in [0, 1] for one finger."""
    mcp_ang = _joint_bend_angle(pts[HAND_WRIST], pts[mcp], pts[pip])
    pip_ang = _joint_bend_angle(pts[mcp], pts[pip], pts[dip])
    dip_ang = _joint_bend_angle(pts[pip], pts[dip], pts[tip])
    c0 = float(np.clip((mcp_ang - 0.15) / 1.35, 0.0, 1.0))
    c1 = float(np.clip(((pip_ang + 0.5 * dip_ang) - 0.20) / 1.80, 0.0, 1.0))
    return c0, c1


def _compute_revo_5finger_hand_joints(hand: HandObservation | None, side: str) -> np.ndarray:
    """Maps MediaPipe 21-point 3D hand landmarks to Revo 5-finger 11 hand joints.

    Joint order (11 DoF):
      [thumb_0, thumb_1, thumb_2,
       index_0, index_1,
       middle_0, middle_1,
       ring_0, ring_1,
       pinky_0, pinky_1]
    """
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

    # Four fingers (Index, Middle, Ring, Pinky)
    idx_0, idx_1 = _finger_curl_pair(pts, INDEX_MCP, INDEX_PIP, INDEX_DIP, INDEX_TIP)
    mid_0, mid_1 = _finger_curl_pair(pts, MIDDLE_MCP, MIDDLE_PIP, MIDDLE_DIP, MIDDLE_TIP)
    rng_0, rng_1 = _finger_curl_pair(pts, RING_MCP, RING_PIP, RING_DIP, RING_TIP)
    pnk_0, pnk_1 = _finger_curl_pair(pts, PINKY_MCP, PINKY_PIP, PINKY_DIP, PINKY_TIP)

    # Thumb opposition & flexion
    thumb_mcp_ang = _joint_bend_angle(pts[THUMB_CMC], pts[THUMB_MCP], pts[THUMB_IP])
    thumb_ip_ang = _joint_bend_angle(pts[THUMB_MCP], pts[THUMB_IP], pts[THUMB_TIP])
    thumb_1_curl = float(np.clip((thumb_mcp_ang - 0.12) / 1.05, 0.0, 1.0))
    thumb_2_curl = float(np.clip((thumb_ip_ang - 0.10) / 1.15, 0.0, 1.0))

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


def _compute_dex3_hand_joints(hand: HandObservation | None, side: str) -> np.ndarray:
    """Fallback 7-DoF mapping when using the 3-finger Dex3 XML."""
    full_11 = _compute_revo_5finger_hand_joints(hand, side)
    # Dex3 order: [thumb_0, thumb_1, thumb_2, middle_0, middle_1, index_0, index_1]
    return np.array(
        [full_11[0], full_11[1], full_11[2], full_11[5], full_11[6], full_11[3], full_11[4]],
        dtype=np.float64,
    )


def _estimate_wrist_angles(
    pose_3d: np.ndarray,
    hand: HandObservation | None,
    elbow_idx: int,
    wrist_idx: int,
    index_idx: int,
    pinky_idx: int,
    side: str,
) -> np.ndarray:
    """Estimates [wrist_roll, wrist_pitch, wrist_yaw] relative to the forearm."""
    forearm = _safe_normalize(pose_3d[wrist_idx] - pose_3d[elbow_idx], np.array([1.0, 0.0, 0.0]))

    if hand is not None:
        pts = hand.landmarks_3d
        hand_fwd = _safe_normalize(pts[MIDDLE_MCP] - pts[HAND_WRIST], forearm)
        hand_lat = _safe_normalize(pts[INDEX_MCP] - pts[PINKY_MCP], np.array([0.0, 1.0, 0.0]))
    else:
        hand_center = 0.5 * (pose_3d[index_idx] + pose_3d[pinky_idx])
        hand_fwd = _safe_normalize(hand_center - pose_3d[wrist_idx], forearm)
        hand_lat = _safe_normalize(pose_3d[index_idx] - pose_3d[pinky_idx], np.array([0.0, 1.0, 0.0]))

    palm_normal = _safe_normalize(np.cross(hand_fwd, hand_lat), np.array([0.0, 0.0, 1.0]))
    if side == "right":
        palm_normal = -palm_normal

    ortho_dev = hand_fwd - float(np.dot(hand_fwd, forearm)) * forearm
    ref_up = np.array([0.0, -1.0, 0.0], dtype=np.float64)
    ref_side = _safe_normalize(np.cross(forearm, ref_up), np.array([0.0, 0.0, 1.0]))
    ref_up_ortho = _safe_normalize(np.cross(ref_side, forearm), ref_up)

    pitch = float(np.clip(math.asin(np.clip(np.dot(ortho_dev, ref_up_ortho), -0.9, 0.9)), -1.0, 1.0))
    yaw = float(np.clip(math.asin(np.clip(np.dot(ortho_dev, ref_side), -0.9, 0.9)), -0.9, 0.9))

    roll_y = float(np.dot(palm_normal, ref_up_ortho))
    roll_x = float(np.dot(palm_normal, ref_side))
    roll = float(np.clip(math.atan2(roll_y, roll_x) * 0.50, -1.3, 1.3))
    if side == "right":
        yaw = -yaw
        roll = -roll

    return np.array([roll, pitch, yaw], dtype=np.float64)


@dataclass
class RetargetResult:
    """Output of one human-to-humanoid retargeting step."""

    q_controlled: np.ndarray
    ik_position_error_m: float
    left_wrist_target: np.ndarray | None
    right_wrist_target: np.ndarray | None


class UnitreeG1Retargeter:
    """Maps MediaPipe 3D upper-body & hand landmarks to humanoid + Revo 5-finger joint angles."""

    def __init__(
        self,
        model: mujoco.MjModel,
        *,
        ik_iterations: int = 16,
        ik_damping: float = 0.045,
        mirror_robot: bool = True,
    ) -> None:
        self.model = model
        self._ik_data = mujoco.MjData(model)
        self.ik_iterations = int(ik_iterations)
        self.ik_damping = float(ik_damping)
        self.mirror_robot = bool(mirror_robot)

        # Auto-detect whether the loaded MuJoCo model has Revo 5-finger hands (11 DoF/hand)
        # or legacy 3-finger hands (7 DoF/hand)
        has_revo_5finger = (
            mujoco.mj_name2id(model, mujoco.mjtObj.mjOBJ_JOINT, "left_hand_ring_0_joint") >= 0
            and mujoco.mj_name2id(model, mujoco.mjtObj.mjOBJ_JOINT, "left_hand_pinky_0_joint") >= 0
        )
        self.is_five_finger = has_revo_5finger
        self.left_hand_joint_names = list(LEFT_HAND_JOINTS if has_revo_5finger else LEFT_HAND_JOINTS_DEX3)
        self.right_hand_joint_names = list(RIGHT_HAND_JOINTS if has_revo_5finger else RIGHT_HAND_JOINTS_DEX3)

        self.joint_names = (
            WAIST_JOINTS
            + LEFT_ARM_IK_JOINTS
            + LEFT_WRIST_JOINTS
            + self.left_hand_joint_names
            + RIGHT_ARM_IK_JOINTS
            + RIGHT_WRIST_JOINTS
            + self.right_hand_joint_names
        )
        self.joint_ids = [mujoco.mj_name2id(model, mujoco.mjtObj.mjOBJ_JOINT, n) for n in self.joint_names]
        if any(jid < 0 for jid in self.joint_ids):
            missing = [n for n, jid in zip(self.joint_names, self.joint_ids) if jid < 0]
            raise ValueError(f"Missing joints in humanoid model: {missing}")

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
        init_l_hand = (
            _compute_revo_5finger_hand_joints(None, "left")
            if self.is_five_finger
            else _compute_dex3_hand_joints(None, "left")
        )
        init_r_hand = (
            _compute_revo_5finger_hand_joints(None, "right")
            if self.is_five_finger
            else _compute_dex3_hand_joints(None, "right")
        )
        self._set_group_in_qpos(self._base_qpos, self.left_hand_joint_names, init_l_hand)
        self._set_group_in_qpos(self._base_qpos, self.right_hand_joint_names, init_r_hand)

        # Hold state for hands so brief 1-frame MediaPipe dropouts don't snap fingers open/closed
        self._last_l_hand_q = init_l_hand.copy()
        self._last_r_hand_q = init_r_hand.copy()
        self._l_hand_missing_frames = 0
        self._r_hand_missing_frames = 0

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
    ) -> float:
        """Runs temporally-regularized damped least-squares Jacobian IK on a 4-DoF arm chain."""
        jac_elbow = np.zeros((3, self.model.nv), dtype=np.float64)
        jac_wrist = np.zeros((3, self.model.nv), dtype=np.float64)
        w_elbow = 0.50
        w_wrist = 1.0
        posture_gain = 1.5e-3
        temporal_gain = 4.0e-3  # Penalizes sudden redundant configuration flips between frames
        lam2 = self.ik_damping ** 2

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

            q_curr = self._ik_data.qpos[arm_qpos_idx]
            reg_grad = posture_gain * (arm_neutral - q_curr) + temporal_gain * (arm_prev - q_curr)
            H = J.T @ J + (lam2 + posture_gain + temporal_gain) * np.eye(len(arm_dof_idx))
            g = J.T @ err + reg_grad
            dq = np.linalg.solve(H, g)
            dq = np.clip(dq, -0.35, 0.35)

            self._ik_data.qpos[arm_qpos_idx] = np.clip(q_curr + dq, arm_lo, arm_hi)

        mujoco.mj_kinematics(self.model, self._ik_data)
        return float(np.linalg.norm(wrist_target - self._ik_data.xpos[wrist_body_id]))

    def _smooth_hand_update(
        self,
        hand_obs: HandObservation | None,
        side: str,
        last_hand_q: np.ndarray,
        missing_frames: int,
    ) -> tuple[np.ndarray, int]:
        """Prevents 1-frame hand detection dropouts from snapping fingers open and closed."""
        compute_fn = _compute_revo_5finger_hand_joints if self.is_five_finger else _compute_dex3_hand_joints
        if hand_obs is not None:
            target_q = compute_fn(hand_obs, side=side)
            return target_q, 0

        missing_frames += 1
        neutral_q = compute_fn(None, side=side)
        # Hold last finger pose for brief dropouts (< 10 frames), then gently decay to neutral
        if missing_frames <= 10:
            return last_hand_q.copy(), missing_frames
        blend = 0.12
        return (1.0 - blend) * last_hand_q + blend * neutral_q, missing_frames

    def retarget(self, obs: PerceptionResult) -> RetargetResult:
        """Retargets one frame of MediaPipe pose + hand observations into humanoid joint angles."""
        if not obs.pose_detected or obs.pose_3d is None:
            return RetargetResult(
                q_controlled=self._last_q_controlled.copy(),
                ik_position_error_m=0.0,
                left_wrist_target=None,
                right_wrist_target=None,
            )

        pose_3d = obs.pose_3d
        pose_vis = obs.pose_visibility

        self._ik_data.qpos[:] = self._base_qpos
        self._ik_data.qpos[self.qpos_indices] = self._last_q_controlled
        prev_l_arm_q = self._ik_data.qpos[self._l_arm_qpos_idx].copy()
        prev_r_arm_q = self._ik_data.qpos[self._r_arm_qpos_idx].copy()

        swap_sides = not self.mirror_robot

        # 1. Waist orientation (yaw, roll, pitch) with hip-confidence stabilization
        waist_q = _estimate_waist_angles(pose_3d, pose_visibility=pose_vis, swap_sides=swap_sides)
        self._set_group_in_qpos(self._ik_data.qpos, WAIST_JOINTS, waist_q)
        mujoco.mj_kinematics(self.model, self._ik_data)

        # 2. Construct gravity-stabilized human torso frame & express arm unit vectors in body space
        R_mp_from_body, _, _ = _compute_human_body_frame(pose_3d, pose_visibility=pose_vis)
        R_body_from_mp = R_mp_from_body.T

        def human_arm_dirs_in_body(sh_i: int, el_i: int, wr_i: int) -> tuple[np.ndarray, np.ndarray]:
            ua_mp = _safe_normalize(pose_3d[el_i] - pose_3d[sh_i], np.array([0.0, 1.0, 0.0]))
            fa_mp = _safe_normalize(pose_3d[wr_i] - pose_3d[el_i], ua_mp)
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
        else:
            robot_l_ua, robot_l_fa = l_ua_body, l_fa_body
            robot_r_ua, robot_r_fa = r_ua_body, r_fa_body
            robot_l_hand_obs, robot_r_hand_obs = obs.left_hand, obs.right_hand
            l_pose_indices = (LEFT_ELBOW, LEFT_WRIST, LEFT_INDEX, LEFT_PINKY)
            r_pose_indices = (RIGHT_ELBOW, RIGHT_WRIST, RIGHT_INDEX, RIGHT_PINKY)

        # 3. Project scaled arm targets into humanoid torso world frame
        R_torso_g1 = self._ik_data.xmat[self._torso_body_id].reshape(3, 3)

        p_l_sh = self._ik_data.xpos[self._l_shoulder_body_id].copy()
        p_l_el_target = p_l_sh + self._l_upper_len * (R_torso_g1 @ robot_l_ua)
        p_l_wr_target = p_l_el_target + self._l_fore_len * (R_torso_g1 @ robot_l_fa)

        p_r_sh = self._ik_data.xpos[self._r_shoulder_body_id].copy()
        p_r_el_target = p_r_sh + self._r_upper_len * (R_torso_g1 @ robot_r_ua)
        p_r_wr_target = p_r_el_target + self._r_fore_len * (R_torso_g1 @ robot_r_fa)

        # 4. Solve temporally-regularized 4-DoF Jacobian IK for each arm
        err_l = self._solve_arm_ik(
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
        )
        err_r = self._solve_arm_ik(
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
        )

        # 5. Wrist orientation
        l_wrist_q = _estimate_wrist_angles(pose_3d, robot_l_hand_obs, *l_pose_indices, side="left")
        r_wrist_q = _estimate_wrist_angles(pose_3d, robot_r_hand_obs, *r_pose_indices, side="right")
        self._set_group_in_qpos(self._ik_data.qpos, LEFT_WRIST_JOINTS, l_wrist_q)
        self._set_group_in_qpos(self._ik_data.qpos, RIGHT_WRIST_JOINTS, r_wrist_q)

        # 6. Revo 5-finger hand joints (with dropout hold & smooth decay)
        l_hand_q, self._l_hand_missing_frames = self._smooth_hand_update(
            robot_l_hand_obs, "left", self._last_l_hand_q, self._l_hand_missing_frames
        )
        r_hand_q, self._r_hand_missing_frames = self._smooth_hand_update(
            robot_r_hand_obs, "right", self._last_r_hand_q, self._r_hand_missing_frames
        )
        self._last_l_hand_q = l_hand_q.copy()
        self._last_r_hand_q = r_hand_q.copy()

        self._set_group_in_qpos(self._ik_data.qpos, self.left_hand_joint_names, l_hand_q)
        self._set_group_in_qpos(self._ik_data.qpos, self.right_hand_joint_names, r_hand_q)

        q_out = np.clip(
            self._ik_data.qpos[self.qpos_indices],
            self.lower_limits,
            self.upper_limits,
        )
        self._last_q_controlled = q_out.copy()

        return RetargetResult(
            q_controlled=q_out,
            ik_position_error_m=0.5 * (err_l + err_r),
            left_wrist_target=p_l_wr_target,
            right_wrist_target=p_r_wr_target,
        )
