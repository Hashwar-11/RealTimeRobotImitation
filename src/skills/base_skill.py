"""Base skill contract, parameter validation, trajectory helpers, and execution result schema."""

from __future__ import annotations

from abc import ABC, abstractmethod
from dataclasses import asdict, dataclass, field
import time
from typing import Any, Callable

import numpy as np

from language.task_schema import ActionType
from robot.robot_interface import RobotInterface
from robot.robot_state import ExecutionFeedback, RobotState
from safety.emergency_stop import EmergencyStopController


def quintic_blend_waypoints(
    q_start: np.ndarray,
    q_end: np.ndarray,
    num_steps: int,
) -> list[np.ndarray]:
    """Generates a minimum-jerk quintic interpolation trajectory (zero start/end vel & acc)."""
    start = np.asarray(q_start, dtype=np.float64)
    end = np.asarray(q_end, dtype=np.float64)
    n = max(int(num_steps), 1)
    waypoints: list[np.ndarray] = []
    for i in range(1, n + 1):
        u = float(i) / float(n)
        s = 10.0 * (u ** 3) - 15.0 * (u ** 4) + 6.0 * (u ** 5)
        waypoints.append((1.0 - s) * start + s * end)
    return waypoints


def build_arm_target_vector(
    robot: RobotInterface,
    q_base: np.ndarray,
    *,
    arm_joint_targets: dict[str, float],
    hand_arm: str | None = None,
    hand_closure: float = 0.0,
) -> np.ndarray:
    """Clones `q_base` and applies named arm joints plus model-verified Revo hand posture."""
    names = robot.get_joint_names()
    name_to_idx = {name: i for i, name in enumerate(names)}
    q_out = np.asarray(q_base, dtype=np.float64).copy()
    for jname, val in arm_joint_targets.items():
        if jname not in name_to_idx:
            raise KeyError(f"Unknown arm joint {jname!r}")
        q_out[name_to_idx[jname]] = float(val)
    if hand_arm is not None:
        for jname, val in robot.get_hand_pose(hand_arm, hand_closure).items():
            q_out[name_to_idx[jname]] = float(val)
    return q_out


@dataclass(frozen=True)
class SkillParameterSpec:
    """Typed schema specification for a single skill input parameter."""

    name: str
    required: bool = False
    allowed_values: tuple[Any, ...] | None = None
    value_range: tuple[float, float] | None = None
    default: Any = None


@dataclass
class SkillExecutionResult:
    """Structured result emitted after running and verifying any skill."""

    skill_name: str
    success: bool
    cancelled: bool = False
    estopped: bool = False
    timed_out: bool = False
    verified: bool = False
    verification_confidence: float = 0.0
    verification_reason: str = ""
    failure_reason: str = ""
    metrics: dict[str, Any] = field(default_factory=dict)
    feedback: ExecutionFeedback | None = None

    def to_dict(self) -> dict[str, Any]:
        return {
            "skill_name": self.skill_name,
            "success": bool(self.success),
            "cancelled": bool(self.cancelled),
            "estopped": bool(self.estopped),
            "timed_out": bool(self.timed_out),
            "verified": bool(self.verified),
            "verification_confidence": round(float(self.verification_confidence), 4),
            "verification_reason": self.verification_reason,
            "failure_reason": self.failure_reason,
            "metrics": dict(self.metrics),
            "feedback": self.feedback.to_dict() if self.feedback is not None else None,
        }


class BaseSkill(ABC):
    """Reusable skill interface separating preconditions, feasibility, execution, and verification."""

    name: str = "base"
    supported_actions: tuple[ActionType, ...] = ()
    parameter_specs: tuple[SkillParameterSpec, ...] = ()
    default_timeout_s: float = 10.0

    def resolve_parameters(self, params: dict[str, Any] | None) -> dict[str, Any]:
        """Fills defaults for missing optional parameters without hiding invalid ones."""
        raw = dict(params or {})
        resolved: dict[str, Any] = {}
        spec_names = {s.name for s in self.parameter_specs}
        for k in raw:
            if k not in spec_names:
                raise ValueError(f"unknown_parameter:{k}")
        for spec in self.parameter_specs:
            if spec.name in raw and raw[spec.name] is not None:
                val = raw[spec.name]
            elif spec.required:
                raise ValueError(f"missing_required_parameter:{spec.name}")
            else:
                val = spec.default
            if isinstance(val, str):
                val = val.lower().strip()
            if spec.allowed_values is not None and val not in spec.allowed_values:
                raise ValueError(
                    f"invalid_parameter_value:{spec.name}={val!r};expected_{spec.allowed_values}"
                )
            if spec.value_range is not None:
                lo, hi = spec.value_range
                num = float(val)
                if not np.isfinite(num) or num < lo or num > hi:
                    raise ValueError(
                        f"parameter_out_of_range:{spec.name}={num};expected_in_[{lo},{hi}]"
                    )
                val = num
            resolved[spec.name] = val
        return resolved

    def validate_parameters(self, params: dict[str, Any] | None) -> tuple[bool, str]:
        try:
            self.resolve_parameters(params)
            return True, "ok"
        except (ValueError, TypeError) as exc:
            return False, str(exc)

    def check_preconditions(
        self,
        robot: RobotInterface,
        params: dict[str, Any] | None,
        *,
        estop: EmergencyStopController | None = None,
    ) -> tuple[bool, str]:
        if estop is not None:
            allowed, block_reason = estop.check_allowed()
            if not allowed:
                return False, block_reason or "estop_active"
        status = robot.backend_status()
        if not status.available or not status.ready:
            return False, f"robot_backend_not_ready:{status.reason}"
        state = robot.get_state()
        if not state.valid:
            return False, "invalid_robot_state"
        if state.self_collision:
            return False, "robot_already_in_self_collision"
        return self.validate_parameters(params)

    @abstractmethod
    def check_feasibility(
        self,
        robot: RobotInterface,
        params: dict[str, Any] | None,
    ) -> tuple[bool, str]:
        """Verifies that the planned trajectory respects joint limits and collision constraints."""

    @abstractmethod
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
        """Executes and verifies the skill under safety, cancellation, and timeout supervision."""


def verify_remaining_timeout(start_wall_s: float, timeout_s: float | None) -> float | None:
    if timeout_s is None:
        return None
    rem = float(timeout_s) - (time.monotonic() - start_wall_s)
    return max(rem, 0.0)
