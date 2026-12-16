"""7-DoF arm damped-least-squares IK solver using MuJoCo Jacobians with singularity damping."""

from __future__ import annotations

from dataclasses import asdict, dataclass
from typing import Any

import mujoco
import numpy as np

from imitation.retargeting import (
    CONTROLLED_JOINTS,
    LEFT_ARM_IK_JOINTS,
    LEFT_WRIST_JOINTS,
    RIGHT_ARM_IK_JOINTS,
    RIGHT_WRIST_JOINTS,
)


@dataclass(frozen=True)
class IKResult:
    """Explicit outcome and residual telemetry of an arm IK solve."""

    success: bool
    arm: str
    q_solution: np.ndarray
    pos_error_m: float
    ori_error_rad: float
    sigma_min: float
    near_singularity: bool
    iterations: int
    reason: str

    def to_dict(self) -> dict[str, Any]:
        return {
            "success": bool(self.success),
            "arm": self.arm,
            "pos_error_m": round(float(self.pos_error_m), 5),
            "ori_error_rad": round(float(self.ori_error_rad), 5),
            "sigma_min": round(float(self.sigma_min), 5),
            "near_singularity": bool(self.near_singularity),
            "iterations": int(self.iterations),
            "reason": self.reason,
        }


class ArmIKSolver:
    """Solves 7-DoF G1 arm + wrist IK on an isolated MuJoCo scratch MjData."""

    def __init__(
        self,
        model: mujoco.MjModel,
        base_qpos: np.ndarray,
        qpos_indices: np.ndarray,
        lower_limits: np.ndarray,
        upper_limits: np.ndarray,
        *,
        limit_margin_rad: float = 0.028,
        damping: float = 0.045,
        singularity_sigma_tol: float = 0.025,
    ) -> None:
        self.model = model
        self._ik_data = mujoco.MjData(model)
        base_arr = np.asarray(base_qpos, dtype=np.float64)
        self._base_qpos = np.zeros(model.nq, dtype=np.float64)
        self._base_qpos[: min(len(base_arr), model.nq)] = base_arr[: min(len(base_arr), model.nq)]
        self.qpos_indices = np.asarray(qpos_indices, dtype=int)
        self.safe_lo = np.asarray(lower_limits, dtype=np.float64) + float(limit_margin_rad)
        self.safe_hi = np.asarray(upper_limits, dtype=np.float64) - float(limit_margin_rad)
        invalid = self.safe_lo > self.safe_hi
        self.safe_lo[invalid] = lower_limits[invalid]
        self.safe_hi[invalid] = upper_limits[invalid]
        self.damping = float(damping)
        self.singularity_sigma_tol = float(singularity_sigma_tol)

        self._name_to_idx = {n: i for i, n in enumerate(CONTROLLED_JOINTS)}
        self._arm_ctrl_idx = {
            "left": [self._name_to_idx[n] for n in (LEFT_ARM_IK_JOINTS + LEFT_WRIST_JOINTS)],
            "right": [self._name_to_idx[n] for n in (RIGHT_ARM_IK_JOINTS + RIGHT_WRIST_JOINTS)],
        }
        # Prevent IK from adducting shoulder_roll/shoulder_yaw inward into torso_link
        if "left_shoulder_roll_joint" in self._name_to_idx:
            lsr = self._name_to_idx["left_shoulder_roll_joint"]
            self.safe_lo[lsr] = max(float(self.safe_lo[lsr]), 0.04)
        if "right_shoulder_roll_joint" in self._name_to_idx:
            rsr = self._name_to_idx["right_shoulder_roll_joint"]
            self.safe_hi[rsr] = min(float(self.safe_hi[rsr]), -0.04)
        self._arm_dof_idx = {
            arm: [int(model.jnt_dofadr[mujoco.mj_name2id(model, mujoco.mjtObj.mjOBJ_JOINT, CONTROLLED_JOINTS[ci])]) for ci in idxs]
            for arm, idxs in self._arm_ctrl_idx.items()
        }
        self._waist_ctrl_idx = [
            self._name_to_idx["waist_yaw_joint"],
            self._name_to_idx["waist_pitch_joint"],
        ]
        self._waist_dof_idx = [
            int(model.jnt_dofadr[mujoco.mj_name2id(model, mujoco.mjtObj.mjOBJ_JOINT, CONTROLLED_JOINTS[ci])])
            for ci in self._waist_ctrl_idx
        ]
        self._wrist_body_id = {
            "left": int(mujoco.mj_name2id(model, mujoco.mjtObj.mjOBJ_BODY, "left_wrist_yaw_link")),
            "right": int(mujoco.mj_name2id(model, mujoco.mjtObj.mjOBJ_BODY, "right_wrist_yaw_link")),
        }

        # Natural forward-reach posture regularization prior for clean elbow-down posture
        self._posture_prior = {
            "left": np.array([-0.50, 0.15, 0.0, 0.78, 0.0, 0.0, 0.0], dtype=np.float64),
            "right": np.array([-0.50, -0.15, 0.0, 0.78, 0.0, 0.0, 0.0], dtype=np.float64),
        }

    @staticmethod
    def _ori_error_vec(r_cur: np.ndarray, r_des: np.ndarray) -> np.ndarray:
        """SO(3) vector error in world frame mapping `r_cur` -> `r_des`."""
        r_err = r_des @ r_cur.T
        # Skew-symmetric part * 0.5 for small/moderate rotations
        return 0.5 * np.array(
            [
                r_err[2, 1] - r_err[1, 2],
                r_err[0, 2] - r_err[2, 0],
                r_err[1, 0] - r_err[0, 1],
            ],
            dtype=np.float64,
        )

    def solve_wrist_pose(
        self,
        *,
        arm: str,
        target_pos_world_m: np.ndarray,
        target_rot_world: np.ndarray | None,
        q_seed: np.ndarray,
        pos_tol_m: float = 0.022,
        ori_weight: float = 0.25,
        max_iterations: int = 45,
        allow_waist_fallback: bool = True,
    ) -> IKResult:
        arm_norm = arm.lower().strip()
        if arm_norm not in ("left", "right"):
            raise ValueError(f"Unknown arm {arm!r}")

        ctrl_idx = self._arm_ctrl_idx[arm_norm]
        dof_idx = self._arm_dof_idx[arm_norm]
        bid = self._wrist_body_id[arm_norm]
        lo = self.safe_lo[ctrl_idx]
        hi = self.safe_hi[ctrl_idx]
        prior = np.clip(self._posture_prior[arm_norm], lo, hi)

        q_full = np.asarray(q_seed, dtype=np.float64).copy()
        # Check whether the seed arm is stowed near neutral; if so, start near forward-reach prior.
        self._ik_data.qpos[:] = self._base_qpos
        self._ik_data.qpos[self.qpos_indices] = q_full
        mujoco.mj_kinematics(self.model, self._ik_data)
        p_seed = self._ik_data.xpos[bid].copy()
        q_arm = (
            prior.copy()
            if float(p_seed[0]) < 0.14
            else (0.75 * np.clip(q_full[ctrl_idx], lo, hi) + 0.25 * prior)
        )
        p_des = np.asarray(target_pos_world_m, dtype=np.float64).reshape(3)
        r_des = (
            np.asarray(target_rot_world, dtype=np.float64).reshape(3, 3)
            if target_rot_world is not None
            else None
        )

        jacp = np.zeros((3, self.model.nv), dtype=np.float64)
        jacr = np.zeros((3, self.model.nv), dtype=np.float64)
        sigma_min = 0.0
        pos_err_norm = float("inf")
        ori_err_rad = 0.0
        iters_done = 0

        for it in range(1, max(max_iterations, 60) + 1):
            iters_done = it
            q_full[ctrl_idx] = q_arm
            self._ik_data.qpos[:] = self._base_qpos
            self._ik_data.qpos[self.qpos_indices] = q_full
            mujoco.mj_kinematics(self.model, self._ik_data)
            mujoco.mj_comPos(self.model, self._ik_data)

            p_cur = self._ik_data.xpos[bid]
            r_cur = self._ik_data.xmat[bid].reshape(3, 3)
            e_pos = p_des - p_cur
            pos_err_norm = float(np.linalg.norm(e_pos))

            mujoco.mj_jacBody(self.model, self._ik_data, jacp, jacr, bid)
            jp = jacp[:, dof_idx]
            jr = jacr[:, dof_idx]

            sv = np.linalg.svd(jp, compute_uv=False)
            sigma_min = float(sv[-1]) if len(sv) > 0 else 0.0

            if r_des is not None and ori_weight > 0.0:
                e_ori = self._ori_error_vec(r_cur, r_des)
                ori_err_rad = float(np.linalg.norm(e_ori))
                J = np.vstack([jp, ori_weight * jr])
                e = np.concatenate([e_pos, ori_weight * e_ori])
            else:
                J = jp
                e = e_pos
                ori_err_rad = 0.0

            if pos_err_norm <= 0.004 and (r_des is None or ori_err_rad <= 0.08):
                break

            lam = self.damping if sigma_min >= self.singularity_sigma_tol else max(self.damping * 2.2, 0.09)
            jjt = J @ J.T + (lam ** 2) * np.eye(J.shape[0], dtype=np.float64)
            j_pinv = J.T @ np.linalg.inv(jjt)
            dq_task = j_pinv @ e

            # Null-space posture regularization away from joint stops & awkward elbow flips
            null_proj = np.eye(len(ctrl_idx)) - j_pinv @ J
            dq_null = 0.08 * (prior - q_arm)
            dq = np.clip(dq_task + null_proj @ dq_null, -0.22, 0.22)
            q_arm = np.clip(q_arm + dq, lo, hi)

        q_full[ctrl_idx] = q_arm
        near_sing = bool(sigma_min < self.singularity_sigma_tol)
        converged = bool(pos_err_norm <= pos_tol_m)

        # Bounded waist-assist fallback (waist_yaw + waist_pitch) ONLY when 7-DoF fixed-torso IK falls short.
        if (not converged) and allow_waist_fallback and float(p_des[0]) >= 0.22:
            w_idx = self._waist_ctrl_idx
            ext_ctrl = w_idx + ctrl_idx
            ext_dof = self._waist_dof_idx + dof_idx
            ext_lo = np.concatenate([
                np.maximum(self.safe_lo[w_idx], np.array([-0.68, -0.04], dtype=np.float64)),
                lo,
            ])
            ext_hi = np.concatenate([
                np.minimum(self.safe_hi[w_idx], np.array([0.68, 0.32], dtype=np.float64)),
                hi,
            ])
            ext_prior = np.concatenate([np.zeros(2, dtype=np.float64), prior])
            q_ext = np.clip(np.concatenate([np.clip(q_full[w_idx], ext_lo[:2], ext_hi[:2]), q_arm]), ext_lo, ext_hi)
            q_waist_full = np.asarray(q_seed, dtype=np.float64).copy()

            w_sigma_min = sigma_min
            w_pos_err = pos_err_norm
            w_ori_err = ori_err_rad
            w_iters = iters_done
            w_ori_weight = min(float(ori_weight), 0.12)
            for wit in range(1, 60):
                w_iters = wit
                q_waist_full[ext_ctrl] = q_ext
                self._ik_data.qpos[:] = self._base_qpos
                self._ik_data.qpos[self.qpos_indices] = q_waist_full
                mujoco.mj_kinematics(self.model, self._ik_data)
                mujoco.mj_comPos(self.model, self._ik_data)

                p_cur = self._ik_data.xpos[bid]
                r_cur = self._ik_data.xmat[bid].reshape(3, 3)
                e_pos = p_des - p_cur
                w_pos_err = float(np.linalg.norm(e_pos))

                mujoco.mj_jacBody(self.model, self._ik_data, jacp, jacr, bid)
                jp = jacp[:, ext_dof]
                jr = jacr[:, ext_dof]
                sv = np.linalg.svd(jp, compute_uv=False)
                w_sigma_min = float(sv[-1]) if len(sv) > 0 else 0.0

                if r_des is not None and w_ori_weight > 0.0:
                    e_ori = self._ori_error_vec(r_cur, r_des)
                    w_ori_err = float(np.linalg.norm(e_ori))
                    J_w = np.vstack([jp, w_ori_weight * jr])
                    e_w = np.concatenate([e_pos, w_ori_weight * e_ori])
                else:
                    J_w = jp
                    e_w = e_pos
                    w_ori_err = 0.0

                if w_pos_err <= 0.006 and (r_des is None or w_ori_err <= 0.10):
                    break

                lam = self.damping if w_sigma_min >= self.singularity_sigma_tol else max(self.damping * 2.2, 0.09)
                jjt = J_w @ J_w.T + (lam ** 2) * np.eye(J_w.shape[0], dtype=np.float64)
                j_pinv = J_w.T @ np.linalg.inv(jjt)
                dq_task = j_pinv @ e_w
                null_proj = np.eye(len(ext_ctrl)) - j_pinv @ J_w
                dq_null = 0.08 * (ext_prior - q_ext)
                dq = np.clip(dq_task + null_proj @ dq_null, -0.20, 0.20)
                q_ext = np.clip(q_ext + dq, ext_lo, ext_hi)

            q_waist_full[ext_ctrl] = q_ext
            if w_pos_err <= pos_tol_m and w_pos_err < pos_err_norm:
                q_full = q_waist_full
                pos_err_norm = w_pos_err
                ori_err_rad = w_ori_err
                sigma_min = w_sigma_min
                iters_done = w_iters
                near_sing = bool(sigma_min < self.singularity_sigma_tol)
                converged = True

        reason = "converged" if converged else f"ik_residual_exceeded:{pos_err_norm:.4f}m>{pos_tol_m:.4f}m"
        return IKResult(
            success=converged,
            arm=arm_norm,
            q_solution=q_full,
            pos_error_m=pos_err_norm,
            ori_error_rad=ori_err_rad,
            sigma_min=sigma_min,
            near_singularity=near_sing,
            iterations=iters_done,
            reason=reason,
        )
