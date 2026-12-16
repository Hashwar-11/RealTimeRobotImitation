"""Typed robot state, feasibility, backend status, and execution feedback dataclasses."""

from __future__ import annotations

from dataclasses import asdict, dataclass, field
from typing import Any

import numpy as np


@dataclass(frozen=True)
class BackendStatus:
    """Explicit operational and simulation-fidelity status of a robot backend."""

    backend_name: str
    simulation_mode: str  # "kinematic_mujoco" | "disabled_hardware"
    is_dynamic_physics: bool
    available: bool
    ready: bool
    estopped: bool
    has_actuated_head: bool
    controlled_dof: int
    reason: str = ""

    def to_dict(self) -> dict[str, Any]:
        return asdict(self)


@dataclass
class RobotState:
    """Snapshot of the controlled robot configuration and end-effector links."""

    timestamp_s: float
    joint_names: tuple[str, ...]
    q_actual: np.ndarray
    q_dot_actual: np.ndarray
    ee_positions_m: dict[str, np.ndarray] = field(default_factory=dict)
    self_collision: bool = False
    joint_limit_violation: bool = False
    valid: bool = True

    def to_dict(self) -> dict[str, Any]:
        return {
            "timestamp_s": round(float(self.timestamp_s), 4),
            "joint_names": list(self.joint_names),
            "q_actual": [round(float(x), 5) for x in self.q_actual],
            "q_dot_actual": [round(float(x), 5) for x in self.q_dot_actual],
            "ee_positions_m": {
                k: [round(float(v), 5) for v in pos]
                for k, pos in self.ee_positions_m.items()
            },
            "self_collision": bool(self.self_collision),
            "joint_limit_violation": bool(self.joint_limit_violation),
            "valid": bool(self.valid),
        }


@dataclass(frozen=True)
class FeasibilityCheckResult:
    """Result of pre-execution joint-limit and collision feasibility validation."""

    feasible: bool
    non_finite: bool = False
    limit_violations: tuple[str, ...] = ()
    self_collision: bool = False
    min_margin_rad: float = 0.0
    reason: str = ""

    def to_dict(self) -> dict[str, Any]:
        return {
            "feasible": bool(self.feasible),
            "non_finite": bool(self.non_finite),
            "limit_violations": list(self.limit_violations),
            "self_collision": bool(self.self_collision),
            "min_margin_rad": round(float(self.min_margin_rad), 5),
            "reason": self.reason,
        }


@dataclass
class ExecutionFeedback:
    """Structured telemetry returned after submitting a joint target or trajectory."""

    success: bool
    steps_executed: int = 0
    duration_s: float = 0.0
    final_tracking_rmse_rad: float = 0.0
    max_tracking_error_rad: float = 0.0
    joint_limit_violations: int = 0
    self_collisions: int = 0
    collision_guard_interventions: int = 0
    interrupted_by_cancel: bool = False
    interrupted_by_estop: bool = False
    timed_out: bool = False
    reason: str = ""

    def to_dict(self) -> dict[str, Any]:
        return asdict(self)
