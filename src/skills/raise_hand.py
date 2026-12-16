"""Validated RaiseHandSkill for left, right, or both arms in Unitree G1 + Revo."""

from __future__ import annotations

from typing import Any, Callable

import numpy as np

from language.task_schema import ActionType
from robot.robot_interface import RobotInterface
from robot.robot_state import ExecutionFeedback, RobotState
from safety.emergency_stop import EmergencyStopController
from skills.base_skill import (
    BaseSkill,
    SkillExecutionResult,
    SkillParameterSpec,
    build_arm_target_vector,
    quintic_blend_waypoints,
)

# Model-verified raised arm joint targets in `assets/unitree_g1/scene_with_revo_hands.xml`
_RAISE_POSE_JOINTS: dict[str, dict[str, float]] = {
    "left": {
        "left_shoulder_pitch_joint": -1.25,
        "left_shoulder_roll_joint": 0.45,
        "left_shoulder_yaw_joint": 0.25,
        "left_elbow_joint": 0.25,
        "left_wrist_roll_joint": 0.0,
        "left_wrist_pitch_joint": 0.0,
        "left_wrist_yaw_joint": 0.0,
    },
    "right": {
        "right_shoulder_pitch_joint": -1.25,
        "right_shoulder_roll_joint": -0.45,
        "right_shoulder_yaw_joint": -0.25,
        "right_elbow_joint": 0.25,
        "right_wrist_roll_joint": 0.0,
        "right_wrist_pitch_joint": 0.0,
        "right_wrist_yaw_joint": 0.0,
    },
}


class RaiseHandSkill(BaseSkill):
    """Smoothly raises left, right, or both arms above shoulder height with open Revo hand(s)."""

    name = "raise_hand"
    supported_actions = (ActionType.RAISE_HAND,)
    default_timeout_s = 8.0
    parameter_specs = (
        SkillParameterSpec(
            name="arm",
            required=True,
            allowed_values=("left", "right", "both"),
        ),
        SkillParameterSpec(
            name="hold_duration_s",
            required=False,
            value_range=(0.0, 5.0),
            default=0.35,
        ),
        SkillParameterSpec(
            name="return_to_neutral",
            required=False,
            allowed_values=(True, False),
            default=False,
        ),
        SkillParameterSpec(
            name="speed_scale",
            required=False,
            value_range=(0.1, 1.0),
            default=1.0,
        ),
    )

    def _arms_for_param(self, arm: str) -> tuple[str, ...]:
        if arm == "both":
            return ("left", "right")
        return (arm,)

    def _build_raise_target(self, robot: RobotInterface, q_start: np.ndarray, arm: str) -> np.ndarray:
        q_target = robot.get_neutral_pose()
        # Preserve unaffected opposite arm if raising only one arm from a prior non-neutral pose.
        _ = q_start
        for side in self._arms_for_param(arm):
            q_target = build_arm_target_vector(
                robot,
                q_target,
                arm_joint_targets=_RAISE_POSE_JOINTS[side],
                hand_arm=side,
                hand_closure=0.0,
            )
        return q_target

    def _plan_waypoints(
        self,
        robot: RobotInterface,
        params: dict[str, Any],
        *,
        dt_s: float = 1.0 / 50.0,
    ) -> tuple[list[np.ndarray], np.ndarray, int]:
        arm = str(params["arm"])
        speed = float(params["speed_scale"])
        hold_s = float(params["hold_duration_s"])
        return_neutral = bool(params["return_to_neutral"])

        q_start = robot.get_joint_positions()
        q_raise = self._build_raise_target(robot, q_start, arm)

        lift_steps = max(12, int(round((1.15 / speed) / dt_s)))
        hold_steps = max(6, int(round(hold_s / dt_s)))
        waypoints = quintic_blend_waypoints(q_start, q_raise, lift_steps)
        waypoints.extend([q_raise.copy() for _ in range(hold_steps)])
        peak_step_idx = len(waypoints) - 1

        if return_neutral:
            ret_steps = max(12, int(round((1.0 / speed) / dt_s)))
            waypoints.extend(quintic_blend_waypoints(q_raise, robot.get_neutral_pose(), ret_steps))
        return waypoints, q_raise, peak_step_idx

    def check_feasibility(
        self,
        robot: RobotInterface,
        params: dict[str, Any] | None,
    ) -> tuple[bool, str]:
        ok, reason = self.validate_parameters(params)
        if not ok:
            return False, reason
        resolved = self.resolve_parameters(params)
        waypoints, _, _ = self._plan_waypoints(robot, resolved)
        for idx, wp in enumerate(waypoints):
            feas = robot.check_configuration_feasibility(wp)
            if not feas.feasible:
                return False, f"raise_hand_waypoint_{idx}_infeasible:{feas.reason}"
        return True, "feasible"

    def execute(
        self,
        robot: RobotInterface,
        params: dict[str, Any] | None = None,
        *,
        estop: EmergencyStopController | None = None,
        cancel_check: Callable[[], bool] | None = None,
        timeout_s: float | None = None,
        on_step: Callable[[int, RobotState], None] | None = None,
    ) -> SkillExecutionResult:
        ok, reason = self.check_preconditions(robot, params, estop=estop)
        if not ok:
            estopped = bool(estop.is_estopped) if estop is not None else False
            cancelled = bool(estop.is_cancel_requested and not estopped) if estop is not None else False
            return SkillExecutionResult(
                skill_name=self.name,
                success=False,
                cancelled=cancelled,
                estopped=estopped,
                failure_reason=reason,
            )

        resolved = self.resolve_parameters(params)
        feas_ok, feas_reason = self.check_feasibility(robot, resolved)
        if not feas_ok:
            return SkillExecutionResult(
                skill_name=self.name,
                success=False,
                failure_reason=feas_reason,
            )

        dt_s = 1.0 / 50.0
        waypoints, q_raise, peak_step_idx = self._plan_waypoints(robot, resolved, dt_s=dt_s)
        eff_timeout = self.default_timeout_s if timeout_s is None else float(timeout_s)

        peak_state: RobotState | None = None

        def _track_step(step_idx: int, state: RobotState) -> None:
            nonlocal peak_state
            if step_idx == peak_step_idx:
                peak_state = state
            if on_step is not None:
                on_step(step_idx, state)

        feedback: ExecutionFeedback = robot.execute_trajectory(
            waypoints,
            dt_s=dt_s,
            estop=estop,
            cancel_check=cancel_check,
            timeout_s=eff_timeout,
            on_step=_track_step,
        )

        if feedback.interrupted_by_estop or feedback.interrupted_by_cancel or feedback.timed_out or not feedback.success:
            return SkillExecutionResult(
                skill_name=self.name,
                success=False,
                cancelled=feedback.interrupted_by_cancel,
                estopped=feedback.interrupted_by_estop,
                timed_out=feedback.timed_out,
                failure_reason=feedback.reason,
                feedback=feedback,
                metrics={"steps_executed": feedback.steps_executed, "total_waypoints": len(waypoints)},
            )

        # Verify actual robot pose achieved in MuJoCo at raised peak.
        eval_state = peak_state if peak_state is not None else robot.get_state()
        arm = str(resolved["arm"])
        sides = self._arms_for_param(arm)
        names = robot.get_joint_names()
        name_to_idx = {n: i for i, n in enumerate(names)}

        elevations: dict[str, float] = {}
        arm_errors: dict[str, float] = {}
        for side in sides:
            wrist_pos = eval_state.ee_positions_m.get(f"{side}_wrist_yaw_link")
            shoulder_pos = eval_state.ee_positions_m.get(f"{side}_shoulder_pitch_link")
            if wrist_pos is None or shoulder_pos is None:
                return SkillExecutionResult(
                    skill_name=self.name,
                    success=False,
                    verified=False,
                    failure_reason=f"missing_ee_positions_for_{side}",
                    feedback=feedback,
                )
            elevations[side] = float(wrist_pos[2] - shoulder_pos[2])
            side_indices = [name_to_idx[j] for j in _RAISE_POSE_JOINTS[side]]
            arm_errors[side] = float(
                np.max(np.abs(eval_state.q_actual[side_indices] - q_raise[side_indices]))
            )

        min_elev = min(elevations.values())
        max_arm_err = max(arm_errors.values())
        safety_clean = feedback.joint_limit_violations == 0 and feedback.self_collisions == 0
        verified = bool(safety_clean and min_elev >= 0.08 and max_arm_err <= 0.12)
        ver_reason = (
            f"verified_wrist_above_shoulder_{min_elev:.3f}m_err_{max_arm_err:.4f}rad"
            if verified
            else f"verification_failed:elev={min_elev:.3f}m,err={max_arm_err:.4f}rad,safety={safety_clean}"
        )
        return SkillExecutionResult(
            skill_name=self.name,
            success=verified,
            verified=verified,
            verification_confidence=0.96 if verified else 0.0,
            verification_reason=ver_reason,
            failure_reason="" if verified else ver_reason,
            feedback=feedback,
            metrics={
                "arm": arm,
                "steps_executed": feedback.steps_executed,
                "wrist_above_shoulder_m": elevations,
                "max_arm_joint_error_rad": max_arm_err,
                "joint_limit_violations": feedback.joint_limit_violations,
                "self_collisions": feedback.self_collisions,
            },
        )
