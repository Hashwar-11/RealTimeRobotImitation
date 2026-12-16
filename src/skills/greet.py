"""Composite GreetSkill composing validated RaiseHandSkill + WaveSkill without duplication."""

from __future__ import annotations

import time
from typing import Any, Callable

from language.task_schema import ActionType
from robot.robot_interface import RobotInterface
from robot.robot_state import ExecutionFeedback, RobotState
from safety.emergency_stop import EmergencyStopController
from skills.base_skill import (
    BaseSkill,
    SkillExecutionResult,
    SkillParameterSpec,
    verify_remaining_timeout,
)
from skills.raise_hand import RaiseHandSkill
from skills.wave import WaveSkill


class GreetSkill(BaseSkill):
    """Composes RaiseHandSkill and WaveSkill into a cohesive, cancellable greeting sequence."""

    name = "greet"
    supported_actions = (ActionType.GREET,)
    default_timeout_s = 16.0
    parameter_specs = (
        SkillParameterSpec(
            name="arm",
            required=False,
            allowed_values=("right", "left"),
            default="right",
        ),
        SkillParameterSpec(
            name="speed_scale",
            required=False,
            value_range=(0.1, 1.0),
            default=1.0,
        ),
    )

    def __init__(
        self,
        *,
        raise_skill: RaiseHandSkill | None = None,
        wave_skill: WaveSkill | None = None,
    ) -> None:
        self._raise_skill = raise_skill if raise_skill is not None else RaiseHandSkill()
        self._wave_skill = wave_skill if wave_skill is not None else WaveSkill()

    def check_feasibility(
        self,
        robot: RobotInterface,
        params: dict[str, Any] | None,
    ) -> tuple[bool, str]:
        ok, reason = self.validate_parameters(params)
        if not ok:
            return False, reason
        resolved = self.resolve_parameters(params)
        ok_r, r_reason = self._raise_skill.check_feasibility(
            robot,
            {
                "arm": resolved["arm"],
                "hold_duration_s": 0.25,
                "return_to_neutral": False,
                "speed_scale": resolved["speed_scale"],
            },
        )
        if not ok_r:
            return False, f"greet_raise_phase_infeasible:{r_reason}"
        ok_w, w_reason = self._wave_skill.check_feasibility(
            robot,
            {
                "arm": resolved["arm"],
                "duration_s": 1.6,
                "amplitude_rad": 0.26,
                "cycles": 2.0,
                "return_to_neutral": True,
                "speed_scale": resolved["speed_scale"],
            },
        )
        if not ok_w:
            return False, f"greet_wave_phase_infeasible:{w_reason}"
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

        eff_timeout = self.default_timeout_s if timeout_s is None else float(timeout_s)
        start_wall = time.monotonic()

        total_steps_offset = 0

        def _forward_raise(step_idx: int, state: RobotState) -> None:
            if on_step is not None:
                on_step(step_idx, state)

        raise_res = self._raise_skill.execute(
            robot,
            {
                "arm": resolved["arm"],
                "hold_duration_s": 0.25,
                "return_to_neutral": False,
                "speed_scale": resolved["speed_scale"],
            },
            estop=estop,
            cancel_check=cancel_check,
            timeout_s=verify_remaining_timeout(start_wall, eff_timeout),
            on_step=_forward_raise,
        )
        total_steps_offset += raise_res.feedback.steps_executed if raise_res.feedback else 0
        if not raise_res.success:
            return SkillExecutionResult(
                skill_name=self.name,
                success=False,
                cancelled=raise_res.cancelled,
                estopped=raise_res.estopped,
                timed_out=raise_res.timed_out,
                failure_reason=f"greet_raise_failed:{raise_res.failure_reason}",
                feedback=raise_res.feedback,
                metrics={"sub_skills": [raise_res.to_dict()]},
            )

        rem_timeout = verify_remaining_timeout(start_wall, eff_timeout)
        if rem_timeout is not None and rem_timeout <= 0.0:
            return SkillExecutionResult(
                skill_name=self.name,
                success=False,
                timed_out=True,
                failure_reason="greet_timeout_before_wave_phase",
                feedback=raise_res.feedback,
                metrics={"sub_skills": [raise_res.to_dict()]},
            )

        def _forward_wave(step_idx: int, state: RobotState) -> None:
            if on_step is not None:
                on_step(total_steps_offset + step_idx, state)

        wave_res = self._wave_skill.execute(
            robot,
            {
                "arm": resolved["arm"],
                "duration_s": 1.6,
                "amplitude_rad": 0.26,
                "cycles": 2.0,
                "return_to_neutral": True,
                "speed_scale": resolved["speed_scale"],
            },
            estop=estop,
            cancel_check=cancel_check,
            timeout_s=rem_timeout,
            on_step=_forward_wave,
        )

        fb1 = raise_res.feedback
        fb2 = wave_res.feedback
        merged_fb = ExecutionFeedback(
            success=bool(raise_res.success and wave_res.success),
            steps_executed=(fb1.steps_executed if fb1 else 0) + (fb2.steps_executed if fb2 else 0),
            duration_s=(fb1.duration_s if fb1 else 0.0) + (fb2.duration_s if fb2 else 0.0),
            final_tracking_rmse_rad=fb2.final_tracking_rmse_rad if fb2 else 0.0,
            max_tracking_error_rad=max(
                fb1.max_tracking_error_rad if fb1 else 0.0,
                fb2.max_tracking_error_rad if fb2 else 0.0,
            ),
            joint_limit_violations=(fb1.joint_limit_violations if fb1 else 0)
            + (fb2.joint_limit_violations if fb2 else 0),
            self_collisions=(fb1.self_collisions if fb1 else 0) + (fb2.self_collisions if fb2 else 0),
            collision_guard_interventions=(fb1.collision_guard_interventions if fb1 else 0)
            + (fb2.collision_guard_interventions if fb2 else 0),
            interrupted_by_cancel=wave_res.cancelled,
            interrupted_by_estop=wave_res.estopped,
            timed_out=wave_res.timed_out,
            reason=wave_res.failure_reason if not wave_res.success else "ok",
        )

        verified = bool(raise_res.verified and wave_res.verified)
        return SkillExecutionResult(
            skill_name=self.name,
            success=verified,
            cancelled=wave_res.cancelled,
            estopped=wave_res.estopped,
            timed_out=wave_res.timed_out,
            verified=verified,
            verification_confidence=(
                min(raise_res.verification_confidence, wave_res.verification_confidence)
                if verified
                else 0.0
            ),
            verification_reason=(
                "verified_composite_raise_and_wave"
                if verified
                else f"greet_wave_failed:{wave_res.failure_reason}"
            ),
            failure_reason="" if verified else f"greet_wave_failed:{wave_res.failure_reason}",
            feedback=merged_fb,
            metrics={
                "arm": resolved["arm"],
                "steps_executed": merged_fb.steps_executed,
                "sub_skills": [raise_res.to_dict(), wave_res.to_dict()],
            },
        )
