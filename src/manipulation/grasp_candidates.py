"""Multi-orientation candidate grasp generator tailored to Revo 5-finger palm & thumb geometry."""

from __future__ import annotations

import math

import numpy as np

from manipulation.finger_kinematics import compute_revo_hand_posture
from manipulation.grasp_types import GraspCandidate, ObjectGeometry

_MAX_REVO_GRASP_DIAMETER_M = 0.105


def _rot_z(theta: float) -> np.ndarray:
    c, s = math.cos(theta), math.sin(theta)
    return np.array([[c, -s, 0.0], [s, c, 0.0], [0.0, 0.0, 1.0]], dtype=np.float64)


def _rot_y(theta: float) -> np.ndarray:
    c, s = math.cos(theta), math.sin(theta)
    return np.array([[c, 0.0, s], [0.0, 1.0, 0.0], [-s, 0.0, c]], dtype=np.float64)


def _rot_x(theta: float) -> np.ndarray:
    c, s = math.cos(theta), math.sin(theta)
    return np.array([[1.0, 0.0, 0.0], [0.0, c, -s], [0.0, s, c]], dtype=np.float64)


def _mat_to_tuple(r: np.ndarray) -> tuple[tuple[float, float, float], tuple[float, float, float], tuple[float, float, float]]:
    return tuple(tuple(float(r[row, col]) for col in range(3)) for row in range(3))  # type: ignore[return-value]


class GraspCandidateGenerator:
    """Generates ranked multi-orientation grasp candidates across side and angled top approaches."""

    def generate(
        self,
        geometry: ObjectGeometry,
        joint_names: tuple[str, ...],
        lower_limits: np.ndarray,
        upper_limits: np.ndarray,
        *,
        arm: str = "right",
        shoulder_pos_world_m: tuple[float, float, float] | None = None,
        min_wrist_z_m: float = 0.838,
    ) -> tuple[list[GraspCandidate], str]:
        if geometry.diameter_m > _MAX_REVO_GRASP_DIAMETER_M:
            return [], f"object_too_wide_for_revo_hand:{geometry.diameter_m:.3f}m>{_MAX_REVO_GRASP_DIAMETER_M:.3f}m"

        arm_norm = arm.lower().strip()
        if arm_norm not in ("left", "right"):
            raise ValueError(f"arm must be 'left' or 'right', got {arm!r}")

        is_low_or_lying = bool(geometry.is_lying or geometry.shape_type == "box" or geometry.height_m < 0.068)
        grasp_type = (
            "top_angled_power"
            if geometry.is_lying
            else ("cylindrical_power" if geometry.shape_type == "cylinder" else "box_pinch")
        )
        open_q = compute_revo_hand_posture(arm_norm, "open", joint_names, lower_limits, upper_limits)
        close_q = compute_revo_hand_posture(
            arm_norm,
            "cylindrical_close" if geometry.shape_type == "cylinder" else "box_close",
            joint_names,
            lower_limits,
            upper_limits,
        )

        p = np.asarray(geometry.center_world_m, dtype=np.float64)
        lat_sign = -1.0 if arm_norm == "right" else 1.0

        # Compute natural azimuth from shoulder toward object to bias reachable approach angles.
        radial_yaw = 0.0
        if shoulder_pos_world_m is not None:
            sh = np.asarray(shoulder_pos_world_m, dtype=np.float64)
            dx_sh = float(p[0] - sh[0])
            dy_sh = float(p[1] - sh[1])
            if dx_sh > 0.05:
                radial_yaw = float(np.clip(math.atan2(dy_sh, dx_sh), -0.65, 0.65))

        yaw_candidates_rad: list[tuple[float, float]] = []
        base_angles = [0.0, radial_yaw, math.radians(-18.0), math.radians(18.0), math.radians(-34.0), math.radians(34.0), math.radians(-48.0), math.radians(48.0)]
        seen_deg: set[int] = set()
        for idx_y, y_rad in enumerate(base_angles):
            deg_key = int(round(math.degrees(y_rad)))
            if deg_key in seen_deg:
                continue
            seen_deg.add(deg_key)
            pen = abs(y_rad - 0.5 * radial_yaw) * 0.10 + (0.0 if idx_y == 0 else 0.02)
            yaw_candidates_rad.append((float(y_rad), pen))

        cands: list[GraspCandidate] = []
        cid = 0

        if is_low_or_lying:
            # Align yaw orthogonal to horizontal principal axis if lying cylinder.
            ax = np.asarray(geometry.principal_axis_world, dtype=np.float64)
            if geometry.is_lying and math.hypot(float(ax[0]), float(ax[1])) > 0.25:
                perp_yaw_a = math.atan2(float(ax[1]), float(ax[0])) + 0.5 * math.pi
                perp_yaw_b = perp_yaw_a - math.pi
                for alt in (perp_yaw_a, perp_yaw_b):
                    # Wrap into [-0.95, +0.95] rad if reachable
                    wrapped = ((alt + math.pi) % (2.0 * math.pi)) - math.pi
                    if abs(wrapped) <= 0.95:
                        yaw_candidates_rad.insert(0, (float(wrapped), 0.0))

            # Generate pitched/angled grasps from above-behind + compact side-pinch options.
            # Note: applying full 3D rotation `rot @ local_off` naturally elevates pitched wrists above tabletop.
            pose_configs = [
                (0.42, 0.0, 0.088, 0.034, 0.016, 0.95),
                (0.60, 0.0, 0.084, 0.030, 0.020, 0.92),
                (0.28, lat_sign * 0.14, 0.090, 0.036, 0.014, 0.90),
                (0.16, 0.0, 0.092, 0.038, 0.012, 0.87),
            ]
            for yaw_rad, yaw_pen in yaw_candidates_rad[:5]:
                for pitch_rad, roll_rad, dx, dy_mag, dz_local, base_score in pose_configs:
                    rot = _rot_z(yaw_rad) @ _rot_y(pitch_rad) @ _rot_x(roll_rad)
                    w_off = rot @ np.array([-dx, lat_sign * dy_mag, dz_local], dtype=np.float64)
                    gw_arr = p + w_off
                    gw_arr[2] = max(float(gw_arr[2]), max(min_wrist_z_m, 0.844))
                    # Pre-grasp stays retracted back & above tabletop to avoid knocking low lying objects.
                    pre_dir = _rot_z(yaw_rad) @ np.array([-0.062, lat_sign * 0.028, 0.0], dtype=np.float64)
                    pre_arr = gw_arr + np.array([pre_dir[0], pre_dir[1], 0.058 if pitch_rad >= 0.4 else 0.024], dtype=np.float64)
                    lift_arr = gw_arr + np.array([0.0, 0.0, 0.115], dtype=np.float64)
                    cid += 1
                    cands.append(
                        GraspCandidate(
                            candidate_id=cid,
                            arm=arm_norm,
                            grasp_type=grasp_type,
                            pre_grasp_wrist_world_m=(float(pre_arr[0]), float(pre_arr[1]), float(pre_arr[2])),
                            grasp_wrist_world_m=(float(gw_arr[0]), float(gw_arr[1]), float(gw_arr[2])),
                            lift_wrist_world_m=(float(lift_arr[0]), float(lift_arr[1]), float(lift_arr[2])),
                            wrist_rot_world=_mat_to_tuple(rot),
                            open_hand_joints=open_q,
                            close_hand_joints=close_q,
                            score=float(base_score - yaw_pen),
                        )
                    )
        else:
            # Upright & moderately tilted objects: sweep yaw approach + slight pitch + standoff pairs.
            tilt_pitch = float(np.clip(geometry.tilt_rad * 0.35, 0.0, 0.28))
            standoffs = [
                (0.093, 0.038, 0.008, 0.0, 0.96),
                (0.095, 0.034, 0.012, tilt_pitch, 0.92),
                (0.088, 0.042, 0.006, 0.0, 0.90),
            ]
            for yaw_rad, yaw_pen in yaw_candidates_rad:
                for dx, dy_mag, dz, pitch_r, base_score in standoffs:
                    rot = _rot_z(yaw_rad) @ _rot_y(pitch_r)
                    # Rotate local Revo palm cage offset so palm always wraps toward object center.
                    off_xyz = rot @ np.array([-dx, lat_sign * dy_mag, dz], dtype=np.float64)
                    # Keep pre-grasp almost collinear behind palm (-X) so approach glides along flanks without tipping.
                    pre_xy = _rot_z(yaw_rad) @ np.array([-0.068, lat_sign * 0.012, 0.0], dtype=np.float64)
                    gw = (
                        float(p[0] + off_xyz[0]),
                        float(p[1] + off_xyz[1]),
                        float(max(p[2] + off_xyz[2], min_wrist_z_m)),
                    )
                    pre = (
                        float(gw[0] + pre_xy[0]),
                        float(gw[1] + pre_xy[1]),
                        float(gw[2] + 0.012),
                    )
                    lift = (gw[0], gw[1], gw[2] + 0.115)
                    cid += 1
                    cands.append(
                        GraspCandidate(
                            candidate_id=cid,
                            arm=arm_norm,
                            grasp_type=grasp_type,
                            pre_grasp_wrist_world_m=pre,
                            grasp_wrist_world_m=gw,
                            lift_wrist_world_m=lift,
                            wrist_rot_world=_mat_to_tuple(rot),
                            open_hand_joints=open_q,
                            close_hand_joints=close_q,
                            score=float(base_score - yaw_pen),
                        )
                    )

        return cands, "ok"
