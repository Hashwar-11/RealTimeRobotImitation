"""Dedicated five-finger Revo hand controller managing open, pre-grasp, close, hold, and release."""

from __future__ import annotations

from typing import Callable

import numpy as np

from manipulation.finger_kinematics import compute_revo_hand_posture
from motion_planning.trajectory_planner import _quintic_segment
from robot.robot_interface import RobotInterface
from robot.robot_state import ExecutionFeedback, RobotState
from safety.emergency_stop import EmergencyStopController


class RevoHandController:
    """Executes verified five-finger Revo hand sequences with joint-limit and sign safety."""

    def __init__(self, robot: RobotInterface, *, margin_rad: float = 0.025) -> None:
        self.robot = robot
        self.margin_rad = float(margin_rad)

    def build_posture_targets(self, arm: str, posture: str) -> dict[str, float]:
        names = self.robot.get_joint_names()
        lo, hi = self.robot.get_joint_limits()
        return compute_revo_hand_posture(
            arm,
            posture,
            names,
            lo,
            hi,
            margin_rad=self.margin_rad,
        )

    def apply_posture_to_vector(self, q_vec: np.ndarray, arm: str, posture: str) -> np.ndarray:
        names = self.robot.get_joint_names()
        n2i = {n: i for i, n in enumerate(names)}
        q_out = np.asarray(q_vec, dtype=np.float64).copy()
        for jn, val in self.build_posture_targets(arm, posture).items():
            q_out[n2i[jn]] = val
        return q_out

    def move_to_posture(
        self,
        arm: str,
        posture: str,
        *,
        duration_s: float = 0.65,
        hold_steps: int = 12,
        dt_s: float = 0.02,
        estop: EmergencyStopController | None = None,
        cancel_check: Callable[[], bool] | None = None,
        on_step: Callable[[int, RobotState], None] | None = None,
    ) -> tuple[ExecutionFeedback, np.ndarray]:
        q_start = self.robot.get_joint_positions()
        q_goal = self.apply_posture_to_vector(q_start, arm, posture)
        n_steps = max(8, int(round(max(duration_s, 0.16) / dt_s)))
        waypoints = _quintic_segment(q_start, q_goal, n_steps)
        if hold_steps > 0:
            waypoints.extend(q_goal.copy() for _ in range(int(hold_steps)))
        fb = self.robot.execute_trajectory(
            waypoints,
            dt_s=dt_s,
            estop=estop,
            cancel_check=cancel_check,
            on_step=on_step,
        )
        return fb, q_goal
