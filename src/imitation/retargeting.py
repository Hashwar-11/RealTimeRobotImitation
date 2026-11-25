"""Human-to-Unitree-G1 upper-body and Dex3-1 hand retargeting with Jacobian IK."""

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
    PINKY_MCP,
    RIGHT_ELBOW,
    RIGHT_HIP,
    RIGHT_INDEX,
    RIGHT_PINKY,
    RIGHT_SHOULDER,
    RIGHT_WRIST,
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

LEFT_HAND_JOINTS = [
    "left_hand_thumb_0_joint",
    "left_hand_thumb_1_joint",
    "left_hand_thumb_2_joint",
    "left_hand_middle_0_joint",
    "left_hand_middle_1_joint",
    "left_hand_index_0_joint",
    "left_hand_index_1_joint",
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


def _compute_human_body_frame(pose_3d: np.ndarray) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    """Constructs an orthonormal torso basis aligned with G1 (+X forward, +Y left, +Z up).

    Returns:
        R_world_from_body: (3, 3) matrix whose columns are [x_fwd, y_left, z_up] in MediaPipe world coords.
        shoulder_center: (3,) midpoint between left and right shoulders.
        hip_center: (3,) midpoint between left and right hips.
    """
    l_sh = pose_3d[LEFT_SHOULDER]
    r_sh = pose_3d[RIGHT_SHOULDER]
    l_hip = pose_3d[LEFT_HIP]
    r_hip = pose_3d[RIGHT_HIP]

    shoulder_center = 0.5 * (l_sh + r_sh)
    hip_center = 0.5 * (l_hip + r_hip)

    z_up = _safe_normalize(shoulder_center - hip_center, np.array([0.0, -1.0, 0.0]))
    y_left_raw = _safe_normalize(l_sh - r_sh, np.array([1.0, 0.0, 0.0]))
    x_fwd = _safe_normalize(np.cross(y_left_raw, z_up), np.array([0.0, 0.0, -1.0]))
    y_left = _safe_normalize(np.cross(z_up, x_fwd), y_left_raw)

    R_world_from_body = np.column_stack([x_fwd, y_left, z_up])
    return R_world_from_body, shoulder_center, hip_center


def _estimate_waist_angles(pose_3d: np.ndarray, swap_sides: bool = False) -> np.ndarray:
    """Estimates [waist_yaw, waist_roll, waist_pitch] in radians from MediaPipe world pose.

    MediaPipe pose_world_landmarks has:
      -Y roughly UP (gravity aligned), +X right in image, +Z away from camera.
    """
    l_sh = pose_3d[LEFT_SHOULDER]
    r_sh = pose_3d[RIGHT_SHOULDER]
    l_hip = pose_3d[LEFT_HIP]
    r_hip = pose_3d[RIGHT_HIP]

    shoulder_center = 0.5 * (l_sh + r_sh)
    hip_center = 0.5 * (l_hip + r_hip)

    # Relative twist between shoulders and hips in horizontal (x, z) plane
    sh_horiz = np.array([l_sh[0] - r_sh[0], l_sh[2] - r_sh[2]], dtype=np.float64)
    hip_horiz = np.array([l_hip[0] - r_hip[0], l_hip[2] - r_hip[2]], dtype=np.float64)
    sh_angle = math.atan2(sh_horiz[1], sh_horiz[0])
    hip_angle = math.atan2(hip_horiz[1], hip_horiz[0])
    yaw_diff = math.atan2(math.sin(sh_angle - hip_angle), math.cos(sh_angle - hip_angle))
    waist_yaw = float(np.clip(yaw_diff * 0.9, -0.75, 0.75))

    # Torso lean (pitch & roll) relative to vertical up = (0, -1, 0) in MP world coords
    torso = shoulder_center - hip_center
    up_component = max(-torso[1], 0.15)
    sh_dir = _safe_normalize(l_sh - r_sh, np.array([1.0, 0.0, 0.0]))
    fwd_dir = _safe_normalize(np.cross(sh_dir, np.array([0.0, -1.0, 0.0])), np.array([0.0, 0.0, -1.0]))

    lateral_lean = float(np.dot(torso, sh_dir))
    forward_lean = float(np.dot(torso, fwd_dir))

    # G1 waist_roll_joint (+X axis): positive leans toward -Y (screen-left), so negate lateral_lean (+Y)
    waist_roll = float(np.clip(math.atan2(-lateral_lean, up_component) * 0.75, -0.38, 0.38))
    # G1 waist_pitch_joint (+Y axis): positive pitches forward (+X toward -Z)
    waist_pitch = float(np.clip(math.atan2(forward_lean, up_component) * 0.75, -0.35, 0.40))

    if swap_sides:
        waist_yaw = -waist_yaw
        waist_roll = -waist_roll

    return np.array([waist_yaw, waist_roll, waist_pitch], dtype=np.float64)


def _compute_hand_joints(hand: HandObservation | None, side: str) -> np.ndarray:
    """Maps MediaPipe 21-point 3D hand landmarks to G1 Dex3-1 7 hand joints.

    Joint order: [thumb_0, thumb_1, thumb_2, middle_0, middle_1, index_0, index_1]
    """
    # Neutral relaxed open hand pose
    if side == "left":
        neutral = np.array([0.0, 0.25, 0.05, -0.05, -0.05, -0.05, -0.05], dtype=np.float64)
    else:
        neutral = np.array([0.0, -0.25, -0.05, 0.05, 0.05, 0.05, 0.05], dtype=np.float64)

    if hand is None:
        return neutral

    pts = hand.landmarks_3d

    # Index finger curl ratios in [0, 1]
    idx_mcp_ang = _joint_bend_angle(pts[HAND_WRIST], pts[INDEX_MCP], pts[INDEX_PIP])
    idx_pip_ang = _joint_bend_angle(pts[INDEX_MCP], pts[INDEX_PIP], pts[INDEX_DIP])
    idx_dip_ang = _joint_bend_angle(pts[INDEX_PIP], pts[INDEX_DIP], pts[INDEX_TIP])
    idx_0_curl = float(np.clip((idx_mcp_ang - 0.15) / 1.35, 0.0, 1.0))
    idx_1_curl = float(np.clip(((idx_pip_ang + 0.5 * idx_dip_ang) - 0.2) / 1.8, 0.0, 1.0))

    # Middle finger curl (slightly blended with ring so fist gestures look crisp on 3-finger hand)
    mid_mcp_ang = _joint_bend_angle(pts[HAND_WRIST], pts[MIDDLE_MCP], pts[MIDDLE_PIP])
    mid_pip_ang = _joint_bend_angle(pts[MIDDLE_MCP], pts[MIDDLE_PIP], pts[MIDDLE_DIP])
    mid_dip_ang = _joint_bend_angle(pts[MIDDLE_PIP], pts[MIDDLE_DIP], pts[MIDDLE_TIP])
    ring_mcp_ang = _joint_bend_angle(pts[HAND_WRIST], pts[RING_MCP], pts[RING_PIP])
    ring_pip_ang = _joint_bend_angle(pts[RING_MCP], pts[RING_PIP], pts[RING_TIP])

    mid_0_curl = float(
        np.clip((0.75 * mid_mcp_ang + 0.25 * ring_mcp_ang - 0.15) / 1.35, 0.0, 1.0)
    )
    mid_1_curl = float(
        np.clip(
            (0.75 * (mid_pip_ang + 0.5 * mid_dip_ang) + 0.25 * ring_pip_ang - 0.2) / 1.8,
            0.0,
            1.0,
        )
    )

    # Thumb opposition (abduction/rotation across palm) & flexion
    thumb_mcp_ang = _joint_bend_angle(pts[THUMB_CMC], pts[THUMB_MCP], pts[THUMB_IP])
    thumb_ip_ang = _joint_bend_angle(pts[THUMB_MCP], pts[THUMB_IP], pts[THUMB_TIP])
    thumb_1_curl = float(np.clip((thumb_mcp_ang - 0.12) / 1.05, 0.0, 1.0))
    thumb_2_curl = float(np.clip((thumb_ip_ang - 0.10) / 1.15, 0.0, 1.0))

    # Thumb opposition: proximity of thumb tip to pinky/middle MCP normalized by palm width
    palm_width = max(float(np.linalg.norm(pts[INDEX_MCP] - pts[PINKY_MCP])), 0.04)
    tip_to_index = float(np.linalg.norm(pts[THUMB_TIP] - pts[INDEX_MCP])) / palm_width
    # When thumb swings in front of palm (pinch/grasp), tip_to_index decreases
    thumb_oppose = float(np.clip((1.35 - tip_to_index) / 0.95, -0.5, 1.0))

    if side == "left":
        # Left hand ranges from g1_with_hands.xml:
        # thumb_0: [-1.047, 1.047], thumb_1: [-0.724, 1.047], thumb_2: [0, 1.745]
        # middle_0: [-1.571, 0], middle_1: [-1.745, 0]
        # index_0: [-1.571, 0], index_1: [-1.745, 0]
        return np.array(
            [
                np.clip(thumb_oppose * 0.75, -0.8, 0.8),
                np.clip(-0.15 + thumb_1_curl * 1.10, -0.65, 1.0),
                np.clip(thumb_2_curl * 1.60, 0.0, 1.70),
                np.clip(-mid_0_curl * 1.50, -1.55, 0.0),
                np.clip(-mid_1_curl * 1.65, -1.70, 0.0),
                np.clip(-idx_0_curl * 1.50, -1.55, 0.0),
                np.clip(-idx_1_curl * 1.65, -1.70, 0.0),
            ],
            dtype=np.float64,
        )
    else:
        # Right hand ranges (mirrored signs):
        # thumb_0: [-1.047, 1.047], thumb_1: [-1.047, 0.724], thumb_2: [-1.745, 0]
        # middle_0: [0, 1.571], middle_1: [0, 1.745]
        # index_0: [0, 1.571], index_1: [0, 1.745]
        return np.array(
            [
                np.clip(-thumb_oppose * 0.75, -0.8, 0.8),
                np.clip(0.15 - thumb_1_curl * 1.10, -1.0, 0.65),
                np.clip(-thumb_2_curl * 1.60, -1.70, 0.0),
                np.clip(mid_0_curl * 1.50, 0.0, 1.55),
                np.clip(mid_1_curl * 1.65, 0.0, 1.70),
                np.clip(idx_0_curl * 1.50, 0.0, 1.55),
                np.clip(idx_1_curl * 1.65, 0.0, 1.70),
            ],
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

    # Build palm normal orthogonal to hand_fwd and hand_lat
    palm_normal = _safe_normalize(np.cross(hand_fwd, hand_lat), np.array([0.0, 0.0, 1.0]))
    if side == "right":
        palm_normal = -palm_normal

    # Pitch/yaw deviation between forearm direction and hand_fwd
    # Project hand_fwd onto plane orthogonal to forearm
    ortho_dev = hand_fwd - float(np.dot(hand_fwd, forearm)) * forearm
    # Use a stable reference up vector for roll
    ref_up = np.array([0.0, -1.0, 0.0], dtype=np.float64)
    ref_side = _safe_normalize(np.cross(forearm, ref_up), np.array([0.0, 0.0, 1.0]))
    ref_up_ortho = _safe_normalize(np.cross(ref_side, forearm), ref_up)

    pitch = float(np.clip(math.asin(np.clip(np.dot(ortho_dev, ref_up_ortho), -0.9, 0.9)), -1.1, 1.1))
    yaw = float(np.clip(math.asin(np.clip(np.dot(ortho_dev, ref_side), -0.9, 0.9)), -1.0, 1.0))

    # Wrist roll from palm_normal projected onto (ref_side, ref_up_ortho)
    roll_y = float(np.dot(palm_normal, ref_up_ortho))
    roll_x = float(np.dot(palm_normal, ref_side))
    roll = float(np.clip(math.atan2(roll_y, roll_x) * 0.55, -1.5, 1.5))
    if side == "right":
        yaw = -yaw
        roll = -roll

    return np.array([roll, pitch, yaw], dtype=np.float64)


@dataclass
class RetargetResult:
    """Output of one human-to-G1 retargeting step."""

    q_controlled: np.ndarray
    ik_position_error_m: float
    left_wrist_target: np.ndarray | None
    right_wrist_target: np.ndarray | None


class UnitreeG1Retargeter:
    """Maps MediaPipe 3D upper-body & hand landmarks to Unitree G1 joint angles via Jacobian IK."""

    def __init__(
        self,
        model: mujoco.MjModel,
        *,
        ik_iterations: int = 15,
        ik_damping: float = 0.03,
        mirror_robot: bool = True,
    ) -> None:
        self.model = model
        self._ik_data = mujoco.MjData(model)
        self.ik_iterations = int(ik_iterations)
        self.ik_damping = float(ik_damping)
        self.mirror_robot = bool(mirror_robot)

        self.joint_names = list(CONTROLLED_JOINTS)
        self.joint_ids = [mujoco.mj_name2id(model, mujoco.mjtObj.mjOBJ_JOINT, n) for n in self.joint_names]
        if any(jid < 0 for jid in self.joint_ids):
            missing = [n for n, jid in zip(self.joint_names, self.joint_ids) if jid < 0]
            raise ValueError(f"Missing joints in G1 model: {missing}")

        self.qpos_indices = np.array([int(model.jnt_qposadr[jid]) for jid in self.joint_ids], dtype=int)
        self.dof_indices = np.array([int(model.jnt_dofadr[jid]) for jid in self.joint_ids], dtype=int)
        self.lower_limits = np.array([float(model.jnt_range[jid, 0]) for jid in self.joint_ids], dtype=np.float64)
        self.upper_limits = np.array([float(model.jnt_range[jid, 1]) for jid in self.joint_ids], dtype=np.float64)

        self._name_to_ctrl_idx = {name: i for i, name in enumerate(self.joint_names)}

        # Body IDs for kinematic chain measurements and Jacobian IK.
        # Use shoulder_pitch_link (fixed pivot on torso) and wrist_pitch_link (wrist center,
        # invariant to wrist_roll/pitch/yaw) so arm IK decouples cleanly from hand orientation.
        self._torso_body_id = mujoco.mj_name2id(model, mujoco.mjtObj.mjOBJ_BODY, "torso_link")
        self._l_shoulder_body_id = mujoco.mj_name2id(model, mujoco.mjtObj.mjOBJ_BODY, "left_shoulder_pitch_link")
        self._l_elbow_body_id = mujoco.mj_name2id(model, mujoco.mjtObj.mjOBJ_BODY, "left_elbow_link")
        self._l_wrist_body_id = mujoco.mj_name2id(model, mujoco.mjtObj.mjOBJ_BODY, "left_wrist_pitch_link")

        self._r_shoulder_body_id = mujoco.mj_name2id(model, mujoco.mjtObj.mjOBJ_BODY, "right_shoulder_pitch_link")
        self._r_elbow_body_id = mujoco.mj_name2id(model, mujoco.mjtObj.mjOBJ_BODY, "right_elbow_link")
        self._r_wrist_body_id = mujoco.mj_name2id(model, mujoco.mjtObj.mjOBJ_BODY, "right_wrist_pitch_link")

        # Initialize neutral standing qpos from keyframe (clamped strictly inside joint ranges)
        self._base_qpos = np.zeros(model.nq, dtype=np.float64)
        if model.nkey > 0:
            mujoco.mj_resetDataKeyframe(model, self._ik_data, 0)
            self._base_qpos[:] = self._ik_data.qpos
        else:
            self._base_qpos[2] = 0.793
            self._base_qpos[3] = 1.0

        # Clamp controlled joints inside model bounds (fixes Menagerie stand keyframe thumb_1=1.05 > 1.0472)
        self._base_qpos[self.qpos_indices] = np.clip(
            self._base_qpos[self.qpos_indices],
            self.lower_limits + 1e-3,
            self.upper_limits - 1e-3,
        )
        # Set comfortable neutral hands (open) in base_qpos
        self._set_group_in_qpos(self._base_qpos, LEFT_HAND_JOINTS, _compute_hand_joints(None, "left"))
        self._set_group_in_qpos(self._base_qpos, RIGHT_HAND_JOINTS, _compute_hand_joints(None, "right"))

        # Measure G1 upper-arm and forearm lengths directly from rest kinematics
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

        # Warm-start state
        self._last_q_controlled = self._base_qpos[self.qpos_indices].copy()

        # Precompute per-arm IK index arrays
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
    ) -> float:
        """Runs damped least-squares Jacobian IK on a single 4-DoF G1 arm chain."""
        jac_elbow = np.zeros((3, self.model.nv), dtype=np.float64)
        jac_wrist = np.zeros((3, self.model.nv), dtype=np.float64)
        w_elbow = 0.45
        w_wrist = 1.0
        posture_gain = 1e-4
        lam2 = self.ik_damping ** 2

        for _ in range(self.ik_iterations):
            mujoco.mj_kinematics(self.model, self._ik_data)
            mujoco.mj_comPos(self.model, self._ik_data)
            p_elbow = self._ik_data.xpos[elbow_body_id]
            p_wrist = self._ik_data.xpos[wrist_body_id]

            e_elbow = elbow_target - p_elbow
            e_wrist = wrist_target - p_wrist
            if float(np.linalg.norm(e_wrist)) < 0.003 and float(np.linalg.norm(e_elbow)) < 0.006:
                break

            mujoco.mj_jacBody(self.model, self._ik_data, jac_elbow, None, elbow_body_id)
            mujoco.mj_jacBody(self.model, self._ik_data, jac_wrist, None, wrist_body_id)

            J = np.vstack([
                w_elbow * jac_elbow[:, arm_dof_idx],
                w_wrist * jac_wrist[:, arm_dof_idx],
            ])  # (6, 4)
            err = np.concatenate([w_elbow * e_elbow, w_wrist * e_wrist])  # (6,)

            # Damped least-squares normal equations: (J^T J + lam^2 I) dq = J^T err + posture_term
            q_curr = self._ik_data.qpos[arm_qpos_idx]
            posture_grad = posture_gain * (arm_neutral - q_curr)
            H = J.T @ J + (lam2 + posture_gain) * np.eye(len(arm_dof_idx))
            g = J.T @ err + posture_grad
            dq = np.linalg.solve(H, g)
            dq = np.clip(dq, -0.5, 0.5)

            self._ik_data.qpos[arm_qpos_idx] = np.clip(q_curr + dq, arm_lo, arm_hi)

        mujoco.mj_kinematics(self.model, self._ik_data)
        return float(np.linalg.norm(wrist_target - self._ik_data.xpos[wrist_body_id]))

    def retarget(self, obs: PerceptionResult) -> RetargetResult:
        """Retargets one frame of MediaPipe pose + hand observations into G1 joint angles."""
        if not obs.pose_detected or obs.pose_3d is None:
            return RetargetResult(
                q_controlled=self._last_q_controlled.copy(),
                ik_position_error_m=0.0,
                left_wrist_target=None,
                right_wrist_target=None,
            )

        pose_3d = obs.pose_3d

        # Reset IK workspace to fixed standing base + previous upper-body warm start
        self._ik_data.qpos[:] = self._base_qpos
        self._ik_data.qpos[self.qpos_indices] = self._last_q_controlled

        # In selfie-mirrored webcam view, MediaPipe's screen-right arm (LEFT_*) aligns directly
        # with G1's screen-right arm (left_*) when G1 faces the viewer, giving natural mirror motion.
        # Swapping sides gives anatomical mapping (human physical right -> robot physical right).
        swap_sides = not self.mirror_robot

        # 1. Waist orientation (yaw, roll, pitch)
        waist_q = _estimate_waist_angles(pose_3d, swap_sides=swap_sides)
        self._set_group_in_qpos(self._ik_data.qpos, WAIST_JOINTS, waist_q)
        mujoco.mj_kinematics(self.model, self._ik_data)

        # 2. Construct human torso frame & express arm segment unit vectors in body space
        R_mp_from_body, _, _ = _compute_human_body_frame(pose_3d)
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

        # 3. Project scaled arm targets into G1 torso world frame
        R_torso_g1 = self._ik_data.xmat[self._torso_body_id].reshape(3, 3)

        p_l_sh = self._ik_data.xpos[self._l_shoulder_body_id].copy()
        p_l_el_target = p_l_sh + self._l_upper_len * (R_torso_g1 @ robot_l_ua)
        p_l_wr_target = p_l_el_target + self._l_fore_len * (R_torso_g1 @ robot_l_fa)

        p_r_sh = self._ik_data.xpos[self._r_shoulder_body_id].copy()
        p_r_el_target = p_r_sh + self._r_upper_len * (R_torso_g1 @ robot_r_ua)
        p_r_wr_target = p_r_el_target + self._r_fore_len * (R_torso_g1 @ robot_r_fa)

        # 4. Solve 4-DoF Jacobian IK for each arm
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
        )

        # 5. Wrist orientation
        l_wrist_q = _estimate_wrist_angles(pose_3d, robot_l_hand_obs, *l_pose_indices, side="left")
        r_wrist_q = _estimate_wrist_angles(pose_3d, robot_r_hand_obs, *r_pose_indices, side="right")
        self._set_group_in_qpos(self._ik_data.qpos, LEFT_WRIST_JOINTS, l_wrist_q)
        self._set_group_in_qpos(self._ik_data.qpos, RIGHT_WRIST_JOINTS, r_wrist_q)

        # 6. Dex3-1 hand joints (thumb + index + middle)
        l_hand_q = _compute_hand_joints(robot_l_hand_obs, side="left")
        r_hand_q = _compute_hand_joints(robot_r_hand_obs, side="right")
        self._set_group_in_qpos(self._ik_data.qpos, LEFT_HAND_JOINTS, l_hand_q)
        self._set_group_in_qpos(self._ik_data.qpos, RIGHT_HAND_JOINTS, r_hand_q)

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
