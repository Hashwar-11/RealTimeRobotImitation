"""Converts 3D LocalizedObject poses into pre-grasp, grasp, lift, and point targets."""

from __future__ import annotations

from dataclasses import dataclass

import numpy as np

from spatial.spatial_types import LocalizedObject


@dataclass(frozen=True)
class ReachTarget:
    """Cartesian reaching and approach target derived from object 3D pose & hand geometry."""

    arm: str  # "left" | "right"
    object_center_world_m: np.ndarray
    pre_grasp_wrist_world_m: np.ndarray
    grasp_wrist_world_m: np.ndarray
    lift_wrist_world_m: np.ndarray
    target_wrist_rot_world: np.ndarray
    approach_dir_world: np.ndarray


class TargetGenerator:
    """Generates Revo-hand-offset Cartesian wrist targets from localized 3D objects."""

    def __init__(
        self,
        *,
        wrist_to_palm_x_m: float = 0.095,
        palm_lateral_offset_m: float = 0.040,
        pre_grasp_retreat_m: float = 0.055,
        default_lift_height_m: float = 0.115,
    ) -> None:
        self.wrist_to_palm_x_m = float(wrist_to_palm_x_m)
        self.palm_lateral_offset_m = float(palm_lateral_offset_m)
        self.pre_grasp_retreat_m = float(pre_grasp_retreat_m)
        self.default_lift_height_m = float(default_lift_height_m)

    def generate_reach_target(
        self,
        obj: LocalizedObject,
        *,
        arm: str = "right",
        lift_height_m: float | None = None,
        min_wrist_z_m: float = 0.840,
    ) -> ReachTarget:
        arm_norm = arm.lower().strip()
        if arm_norm not in ("left", "right"):
            raise ValueError(f"arm must be 'left' or 'right', got {arm!r}")

        p_obj = obj.world_vector()
        # Compensate for object radius using horizontal estimated size (clamped cleanly).
        obj_r = float(np.clip(0.5 * min(obj.dimensions_m[0], obj.dimensions_m[1]), 0.022, 0.055))
        lat_sign = -1.0 if arm_norm == "right" else 1.0

        # Wrist sits behind the object (-X) and slightly laterally outward so fingers wrap around front/sides
        # while the opposing thumb presses inward.
        grasp_wrist = np.array(
            [
                p_obj[0] - self.wrist_to_palm_x_m,
                p_obj[1] + lat_sign * (obj_r + 0.010),
                max(float(p_obj[2]) + 0.008, float(min_wrist_z_m)),
            ],
            dtype=np.float64,
        )
        approach_dir = np.array([1.0, 0.0, 0.0], dtype=np.float64)
        pre_grasp = grasp_wrist - approach_dir * self.pre_grasp_retreat_m
        pre_grasp[1] += lat_sign * 0.030
        pre_grasp[2] = max(pre_grasp[2], grasp_wrist[2] + 0.012)

        lh = self.default_lift_height_m if lift_height_m is None else float(lift_height_m)
        lift_wrist = grasp_wrist + np.array([-0.015, 0.0, lh], dtype=np.float64)

        # Keep palm upright (local +X forward toward object, local +Z world-up).
        target_rot = np.eye(3, dtype=np.float64)
        return ReachTarget(
            arm=arm_norm,
            object_center_world_m=p_obj,
            pre_grasp_wrist_world_m=pre_grasp,
            grasp_wrist_world_m=grasp_wrist,
            lift_wrist_world_m=lift_wrist,
            target_wrist_rot_world=target_rot,
            approach_dir_world=approach_dir,
        )

    def generate_point_target(
        self,
        shoulder_pos_world_m: np.ndarray,
        obj: LocalizedObject,
        *,
        arm: str = "right",
        extension_m: float = 0.34,
    ) -> tuple[np.ndarray, np.ndarray]:
        """Generates a safe pointing wrist pose aimed toward a potentially distant target (e.g. chair)."""
        del arm
        p_sh = np.asarray(shoulder_pos_world_m, dtype=np.float64)
        vec = obj.world_vector() - p_sh
        norm = float(np.linalg.norm(vec))
        if norm < 1e-4:
            dir_u = np.array([1.0, 0.0, 0.0], dtype=np.float64)
        else:
            dir_u = vec / norm
        wrist_pos = p_sh + dir_u * float(np.clip(extension_m, 0.22, 0.42))
        wrist_pos[2] = max(float(wrist_pos[2]), 0.88)
        # Align local +X along horizontal heading yaw toward target.
        yaw = float(np.arctan2(dir_u[1], dir_u[0]))
        c, s = np.cos(yaw), np.sin(yaw)
        rot = np.array([[c, -s, 0.0], [s, c, 0.0], [0.0, 0.0, 1.0]], dtype=np.float64)
        return wrist_pos, rot
