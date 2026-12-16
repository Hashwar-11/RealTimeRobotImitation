"""Validated WaveSkill for smooth left/right waving with open Revo hand in MuJoCo."""

from __future__ import annotations

import math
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

# Model-verified raised-wave nominal arm postures in `scene_with_revo_hands.xml`
_WAVE_BASE_JOINTS: dict[str, dict[str, float]] = {
    "left": {
        "left_shoulder_pitch_joint": -1.20,
        "left_shoulder_roll_joint": 0.68,
        "left_shoulder_yaw_joint": 0.20,
        "left_elbow_joint": 0.55,
        "left_wrist_roll_joint": 0.0,
        "left_wrist_pitch_joint": 0.0,
        "left_wrist_yaw_joint": 0.0,
    },
    "right": {
        "right_shoulder_pitch_joint": -1.20,
        "right_shoulder_roll_joint": -0.68,
        "right_shoulder_yaw_joint": -0.20,
        "right_elbow_joint": 0.55,
        "right_wrist_roll_joint": 0.0,
        "right_wrist_pitch_joint": 0.0,
        "right_wrist_yaw_joint": 0.0,
    },
}


def _raised_cosine_envelope(u: float, edge_frac: float = 0.15) -> float:
    if u <= 0.0 or u >= 1.0:
        return 0.0
    if u < edge_frac:
        return 0.5 * (1.0 - math.cos(math.pi * (u / edge_frac)))
    if u > 1.0 - edge_frac:
        return 0.5 * (1.0 - math.cos(math.pi * ((1.0 - u) / edge_frac)))
    return 1.0


class WaveSkill(BaseSkill):
    """Generates and executes a smooth, collision-free waving gesture for left or right arm."""

    name = "wave"
    supported_actions = (ActionType.WAVE,)
    default_timeout_s = 12.0
    parameter_specs = (
        SkillParameterSpec(
            name="arm",
            required=True,
            allowed_values=("left", "right"),
        ),
        SkillParameterSpec(
            name="duration_s",
            required=False,
            value_range=(0.6, 8.0),
            default=2.0,
        ),
        SkillParameterSpec(
            name="amplitude_rad",
            required=False,
            value_range=(0.10, 0.45),
            default=0.26,
        ),
        SkillParameterSpec(
            name="cycles",
            required=False,
            value_range=(1.0, 6.0),
            default=2.5,
        ),
        SkillParameterSpec(
            name="return_to_neutral",
            required=False,
            allowed_values=(True, False),
            default=True,
        ),
        SkillParameterSpec(
            name="speed_scale",
            required=False,
            value_range=(0.1, 1.0),
            default=1.0,
        ),
    )

    def _plan_waypoints(
        self,
        robot: RobotInterface,
        params: dict[str, Any],
        *,
        dt_s: float = 1.0 / 50.0,
    ) -> tuple[list[np.ndarray], int, int]:
        arm = str(params["arm"])
        duration_s = float(params["duration_s"]) / float(params["speed_scale"])
        amplitude = float(params["amplitude_rad"])
        cycles = float(params["cycles"])
        return_neutral = bool(params["return_to_neutral"])
        speed = float(params["speed_scale"])

        names = robot.get_joint_names()
        name_to_idx = {n: i for i, n in enumerate(names)}
        q_start = robot.get_joint_positions()

        q_wave_base = build_arm_target_vector(
            robot,
            robot.get_neutral_pose(),
            arm_joint_targets=_WAVE_BASE_JOINTS[arm],
            hand_arm=arm,
            hand_closure=0.0,
        )

        # Phase 1: Abduct outward & elevate slightly (`sh_r=±1.05, sh_p=-0.35`) to clear tabletop before waving.
        sign = 1.0 if arm == "left" else -1.0
        sh_pitch_idx = name_to_idx[f"{arm}_shoulder_pitch_joint"]
        sh_roll_idx = name_to_idx[f"{arm}_shoulder_roll_joint"]
        wr_yaw_idx = name_to_idx[f"{arm}_wrist_yaw_joint"]

        q_out = build_arm_target_vector(
            robot,
            q_start,
            arm_joint_targets={},
            hand_arm=arm,
            hand_closure=0.0,
        )
        q_out[sh_roll_idx] = sign * 1.05
        q_out[sh_pitch_idx] = -0.35
        abduct_steps = max(12, int(round((0.50 / speed) / dt_s)))
        lift_steps = max(18, int(round((0.90 / speed) / dt_s)))
        waypoints = quintic_blend_waypoints(q_start, q_out, abduct_steps) + quintic_blend_waypoints(
            q_out, q_wave_base, lift_steps
        )
        wave_start_idx = len(waypoints)

        # Phase 2: Sinusoidal lateral wave oscillation on shoulder_roll & wrist_yaw.
        wave_steps = max(20, int(round(duration_s / dt_s)))
        for s in range(1, wave_steps + 1):
            u = float(s) / float(wave_steps)
            env = _raised_cosine_envelope(u, edge_frac=0.15)
            osc = math.sin(2.0 * math.pi * cycles * u) * env
            wp = q_wave_base.copy()
            wp[sh_roll_idx] += sign * amplitude * osc
            wp[wr_yaw_idx] += sign * (0.60 * amplitude) * osc
            waypoints.append(wp)
        wave_end_idx = len(waypoints) - 1

        # Phase 3: Return smoothly via outboard clearance so hand never clips tabletop.
        if return_neutral:
            q_neu = robot.get_neutral_pose()
            ret_steps = max(18, int(round((0.90 / speed) / dt_s)))
            inward_steps = max(12, int(round((0.50 / speed) / dt_s)))
            waypoints.extend(quintic_blend_waypoints(waypoints[-1], q_out, ret_steps))
            waypoints.extend(quintic_blend_waypoints(q_out, q_neu, inward_steps))
        return waypoints, wave_start_idx, wave_end_idx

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
                return False, f"wave_waypoint_{idx}_infeasible:{feas.reason}"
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
        waypoints, wave_start_idx, wave_end_idx = self._plan_waypoints(robot, resolved, dt_s=dt_s)
        eff_timeout = self.default_timeout_s if timeout_s is None else float(timeout_s)

        arm = str(resolved["arm"])
        names = robot.get_joint_names()
        sh_roll_idx = names.index(f"{arm}_shoulder_roll_joint")

        sh_roll_samples: list[float] = []
        wrist_y_samples: list[float] = []
        wrist_above_shoulder_samples: list[float] = []

        def _monitor_step(step_idx: int, state: RobotState) -> None:
            if wave_start_idx <= step_idx <= wave_end_idx:
                sh_roll_samples.append(float(state.q_actual[sh_roll_idx]))
                w_pos = state.ee_positions_m.get(f"{arm}_wrist_yaw_link")
                s_pos = state.ee_positions_m.get(f"{arm}_shoulder_pitch_link")
                if w_pos is not None and s_pos is not None:
                    wrist_y_samples.append(float(w_pos[1]))
                    wrist_above_shoulder_samples.append(float(w_pos[2] - s_pos[2]))
            if on_step is not None:
                on_step(step_idx, state)

        feedback: ExecutionFeedback = robot.execute_trajectory(
            waypoints,
            dt_s=dt_s,
            estop=estop,
            cancel_check=cancel_check,
            timeout_s=eff_timeout,
            on_step=_monitor_step,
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

        roll_sweep_rad = (
            float(max(sh_roll_samples) - min(sh_roll_samples)) if len(sh_roll_samples) >= 2 else 0.0
        )
        wrist_y_sweep_m = (
            float(max(wrist_y_samples) - min(wrist_y_samples)) if len(wrist_y_samples) >= 2 else 0.0
        )
        peak_elev_m = float(max(wrist_above_shoulder_samples)) if wrist_above_shoulder_samples else -1.0
        safety_clean = feedback.joint_limit_violations == 0 and feedback.self_collisions == 0

        verified = bool(
            safety_clean
            and peak_elev_m >= 0.08
            and roll_sweep_rad >= 0.18
            and wrist_y_sweep_m >= 0.04
        )
        ver_reason = (
            f"verified_wave_roll_sweep_{roll_sweep_rad:.3f}rad_wrist_y_sweep_{wrist_y_sweep_m:.3f}m_elev_{peak_elev_m:.3f}m"
            if verified
            else (
                f"wave_verification_failed:elev={peak_elev_m:.3f}m,"
                f"roll_sweep={roll_sweep_rad:.3f}rad,y_sweep={wrist_y_sweep_m:.3f}m,safety={safety_clean}"
            )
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
                "shoulder_roll_sweep_rad": roll_sweep_rad,
                "wrist_lateral_sweep_m": wrist_y_sweep_m,
                "peak_wrist_above_shoulder_m": peak_elev_m,
                "joint_limit_violations": feedback.joint_limit_violations,
                "self_collisions": feedback.self_collisions,
            },
        )
