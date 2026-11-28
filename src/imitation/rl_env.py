"""Modular Reinforcement Learning Environment Interface for Future PPO / Task-Specific Training.

Wraps the welded-base Revo 5-Finger Humanoid simulator and closed-loop PD controller into a standard
Gymnasium-compatible `reset()` / `step(action)` interface with decomposed, validated reward components:
  - Task-space wrist & elbow tracking error
  - Joint tracking error
  - Smoothness penalties (velocity & acceleration)
  - Joint-limit violation penalty
  - MuJoCo collision penalty
Does NOT use unvalidated kinematic force proxies in the reward function.
"""

from __future__ import annotations

from dataclasses import dataclass
import math
from pathlib import Path
import mujoco
import numpy as np

from imitation.controller import JointPDController
from imitation.retargeting import UnitreeG1Retargeter
from imitation.sim import UnitreeG1Simulator


@dataclass
class RLStepInfo:
    """Decomposed reward breakdown and safety diagnostics for RL training."""

    reward_total: float
    reward_joint_tracking: float
    reward_task_space: float
    penalty_velocity: float
    penalty_acceleration: float
    penalty_joint_limit: float
    penalty_collision: float
    tracking_rmse_rad: float
    wrist_error_m: float
    self_collisions: int


class HumanoidImitationRLEnv:
    """Gym-compatible environment for residual tracking optimization and motion smoothness RL."""

    def __init__(
        self,
        scene_xml_path: str | Path,
        *,
        reference_npz_path: str | Path | None = None,
        residual_action_scale: float = 0.15,
        control_dt: float = 1.0 / 30.0,
    ) -> None:
        self.sim = UnitreeG1Simulator(scene_xml_path, render_width=320, render_height=240)
        self.retargeter = UnitreeG1Retargeter(self.sim.model)
        self.controller = JointPDController(
            joint_names=self.retargeter.joint_names,
            lower_limits=self.retargeter.lower_limits,
            upper_limits=self.retargeter.upper_limits,
        )
        self.action_dim = len(self.retargeter.joint_names)
        self.obs_dim = self.action_dim * 3  # [q_actual, q_dot_actual, q_ref_target]
        self.residual_action_scale = float(residual_action_scale)
        self.control_dt = float(control_dt)

        # Load reference trajectory if provided, else use neutral pose
        if reference_npz_path is not None and Path(reference_npz_path).exists():
            d = np.load(Path(reference_npz_path), allow_pickle=False)
            self._ref_q = d["q_actual"].astype(np.float64)
        else:
            self._ref_q = np.tile(self.retargeter.neutral_controlled_q(), (100, 1))

        self._step_idx = 0
        self._t_sec = 0.0
        self._prev_v = np.zeros(self.action_dim, dtype=np.float64)

    def reset(self) -> np.ndarray:
        self._step_idx = 0
        self._t_sec = 0.0
        q0 = self._ref_q[0].copy()
        self.controller.reset(q0)
        self.sim.apply_controlled_joints(self.retargeter.qpos_indices, q0, dt=self.control_dt)
        self._prev_v = np.zeros(self.action_dim, dtype=np.float64)
        return self._get_obs(q0)

    def _get_obs(self, q_ref: np.ndarray) -> np.ndarray:
        q_act = self.sim.get_controlled_qpos(self.retargeter.qpos_indices)
        v_act = np.zeros_like(q_act) if self.controller._q_vel is None else self.controller._q_vel
        return np.concatenate([q_act, v_act, q_ref])

    def step(self, action: np.ndarray) -> tuple[np.ndarray, float, bool, bool, RLStepInfo]:
        """Applies residual action `delta_q` in [-1, 1] scaled by `residual_action_scale` and computes validated reward."""
        act_clipped = np.clip(np.asarray(action, dtype=np.float64), -1.0, 1.0)
        q_ref = self._ref_q[min(self._step_idx, len(self._ref_q) - 1)]
        q_commanded = q_ref + self.residual_action_scale * act_clipped

        # Check pre-clipping limit violation
        limit_excess = np.maximum(0.0, self.retargeter.lower_limits - q_commanded) + np.maximum(
            0.0, q_commanded - self.retargeter.upper_limits
        )
        pen_limit = float(np.sum(limit_excess ** 2))

        self._t_sec += self.control_dt
        ctrl_res = self.controller.step(q_commanded, timestamp=self._t_sec)
        tel = self.sim.apply_controlled_joints(
            self.retargeter.qpos_indices,
            ctrl_res.q_actual,
            dt=self.control_dt,
        )

        # Compute forward kinematics wrist distance to reference configuration
        self.retargeter._ik_data.qpos[:] = self.retargeter._base_qpos
        self.retargeter._ik_data.qpos[self.retargeter.qpos_indices] = q_ref
        mujoco.mj_kinematics(self.sim.model, self.retargeter._ik_data)
        ref_l_w = self.retargeter._ik_data.xpos[self.retargeter._l_wrist_body_id].copy()
        ref_r_w = self.retargeter._ik_data.xpos[self.retargeter._r_wrist_body_id].copy()

        act_l_w = self.sim.data.xpos[self.retargeter._l_wrist_body_id]
        act_r_w = self.sim.data.xpos[self.retargeter._r_wrist_body_id]
        wrist_err_m = 0.5 * (
            float(np.linalg.norm(ref_l_w - act_l_w)) + float(np.linalg.norm(ref_r_w - act_r_w))
        )

        joint_err = q_ref - ctrl_res.q_actual
        joint_rmse = float(np.sqrt(np.mean(joint_err ** 2)))

        acc = (ctrl_res.q_dot_actual - self._prev_v) / self.control_dt
        self._prev_v = ctrl_res.q_dot_actual.copy()

        rew_joint = math.exp(-5.0 * (joint_rmse ** 2))
        rew_task = math.exp(-40.0 * (wrist_err_m ** 2))
        pen_vel = 0.002 * float(np.mean(ctrl_res.q_dot_actual ** 2))
        pen_acc = 0.0001 * float(np.mean(acc ** 2))
        pen_col = 0.25 * float(tel.self_collision_count)

        total_reward = 0.5 * rew_joint + 0.5 * rew_task - pen_vel - pen_acc - 0.5 * pen_limit - pen_col

        self._step_idx += 1
        terminated = False
        truncated = self._step_idx >= len(self._ref_q)
        next_ref = self._ref_q[min(self._step_idx, len(self._ref_q) - 1)]

        info = RLStepInfo(
            reward_total=float(total_reward),
            reward_joint_tracking=float(rew_joint),
            reward_task_space=float(rew_task),
            penalty_velocity=float(pen_vel),
            penalty_acceleration=float(pen_acc),
            penalty_joint_limit=float(pen_limit),
            penalty_collision=float(pen_col),
            tracking_rmse_rad=joint_rmse,
            wrist_error_m=wrist_err_m,
            self_collisions=tel.self_collision_count,
        )
        return self._get_obs(next_ref), float(total_reward), terminated, truncated, info

    def close(self) -> None:
        self.sim.close()
