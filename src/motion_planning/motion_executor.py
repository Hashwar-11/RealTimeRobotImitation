"""Closed-loop motion execution wrapper verifying actual achieved MuJoCo end-effector pose."""

from __future__ import annotations

from dataclasses import dataclass
from typing import Callable

import numpy as np

from motion_planning.collision_checker import MotionCollisionChecker
from motion_planning.path_planner import CollisionAwarePathPlanner
from motion_planning.trajectory_planner import TrajectoryPlanner
from robot.robot_interface import RobotInterface
from robot.robot_state import ExecutionFeedback, RobotState
from safety.emergency_stop import EmergencyStopController


@dataclass
class MotionExecutionResult:
    """Verified outcome of planning and executing a joint-space/Cartesian motion."""

    success: bool
    planner_strategy: str
    feedback: ExecutionFeedback | None
    final_ee_pos_m: np.ndarray | None
    final_ee_error_m: float
    failure_reason: str = ""


class MotionExecutor:
    """Executes collision-free planned trajectories through RobotInterface with EE verification."""

    def __init__(
        self,
        robot: RobotInterface,
        path_planner: CollisionAwarePathPlanner,
        traj_planner: TrajectoryPlanner | None = None,
        collision_checker: MotionCollisionChecker | None = None,
    ) -> None:
        self.robot = robot
        self.path_planner = path_planner
        self.traj_planner = traj_planner or TrajectoryPlanner()
        self.collision_checker = collision_checker or path_planner.collision_checker

    def move_to_joint_goal(
        self,
        q_goal: np.ndarray,
        *,
        arm: str = "right",
        target_ee_pos_m: np.ndarray | None = None,
        ee_tol_m: float = 0.045,
        speed_scale: float = 1.0,
        hold_steps: int = 8,
        allowed_object_names: set[str] | None = None,
        carried_object: tuple[str, str, np.ndarray, np.ndarray] | None = None,
        allow_carried_table_contact: bool = False,
        preserve_joints: dict[str, float] | None = None,
        estop: EmergencyStopController | None = None,
        cancel_check: Callable[[], bool] | None = None,
        timeout_s: float | None = 12.0,
        on_step: Callable[[int, RobotState], None] | None = None,
    ) -> MotionExecutionResult:
        q_start = self.robot.get_joint_positions()
        planned = self.path_planner.plan(
            q_start,
            q_goal,
            allowed_object_names=allowed_object_names,
            carried_object=carried_object,
            allow_carried_table_contact=allow_carried_table_contact,
        )
        if not planned.success:
            return MotionExecutionResult(
                success=False,
                planner_strategy=planned.planner_strategy,
                feedback=None,
                final_ee_pos_m=None,
                final_ee_error_m=float("inf"),
                failure_reason=planned.reason,
            )

        waypoints = self.traj_planner.plan_trajectory(
            planned.waypoints_q,
            speed_scale=speed_scale,
            hold_steps_at_end=hold_steps,
        )
        if preserve_joints:
            n2i = {n: i for i, n in enumerate(self.robot.get_joint_names())}
            for wp in waypoints:
                for jn, val in preserve_joints.items():
                    if jn in n2i:
                        wp[n2i[jn]] = val

        # Re-check dense trajectory against collision checker before submitting to robot
        dense_col = self.collision_checker.check_path(
            waypoints[:: max(1, len(waypoints) // 16)],
            allowed_object_names=allowed_object_names,
            carried_object=carried_object,
            allow_carried_table_contact=allow_carried_table_contact,
        )
        if not dense_col.collision_free or not dense_col.joint_limit_ok:
            return MotionExecutionResult(
                success=False,
                planner_strategy=planned.planner_strategy,
                feedback=None,
                final_ee_pos_m=None,
                final_ee_error_m=float("inf"),
                failure_reason=f"trajectory_collision_rejected:{dense_col.reason}",
            )

        exec_kwargs: dict[str, object] = {
            "dt_s": self.traj_planner.dt_s,
            "estop": estop,
            "cancel_check": cancel_check,
            "timeout_s": timeout_s,
            "on_step": on_step,
        }
        if allowed_object_names is not None or carried_object is not None:
            # Strict runtime contact policy: whitelist allowed grasp/carried objects (or empty set during free reach).
            whitelist = set(allowed_object_names or ())
            if carried_object is not None:
                whitelist.add(carried_object[0])
            exec_kwargs["allowed_object_names"] = whitelist

        try:
            fb = self.robot.execute_trajectory(waypoints, **exec_kwargs)  # type: ignore[arg-type]
        except TypeError:
            exec_kwargs.pop("allowed_object_names", None)
            fb = self.robot.execute_trajectory(waypoints, **exec_kwargs)  # type: ignore[arg-type]

        st = self.robot.get_state()
        ee_pos = st.ee_positions_m.get(f"{arm}_wrist_yaw_link")
        ee_err = 0.0
        if target_ee_pos_m is not None and ee_pos is not None:
            ee_err = float(np.linalg.norm(ee_pos - np.asarray(target_ee_pos_m, dtype=np.float64)))

        if not fb.success:
            return MotionExecutionResult(
                success=False,
                planner_strategy=planned.planner_strategy,
                feedback=fb,
                final_ee_pos_m=ee_pos,
                final_ee_error_m=ee_err,
                failure_reason=fb.reason,
            )

        if target_ee_pos_m is not None and ee_err > ee_tol_m:
            return MotionExecutionResult(
                success=False,
                planner_strategy=planned.planner_strategy,
                feedback=fb,
                final_ee_pos_m=ee_pos,
                final_ee_error_m=ee_err,
                failure_reason=f"end_effector_tolerance_exceeded:{ee_err:.4f}m>{ee_tol_m:.4f}m",
            )

        return MotionExecutionResult(
            success=True,
            planner_strategy=planned.planner_strategy,
            feedback=fb,
            final_ee_pos_m=ee_pos,
            final_ee_error_m=ee_err,
        )
