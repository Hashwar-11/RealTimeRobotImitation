"""Abstract robot backend contract decoupling skills and task execution from simulator/SDK details."""

from __future__ import annotations

from abc import ABC, abstractmethod
from typing import Callable, Sequence

import numpy as np

from robot.robot_state import (
    BackendStatus,
    ExecutionFeedback,
    FeasibilityCheckResult,
    RobotState,
)
from safety.emergency_stop import EmergencyStopController


class RobotInterface(ABC):
    """Common control, sensing, and feasibility-checking interface for simulation and future hardware."""

    @abstractmethod
    def backend_status(self) -> BackendStatus:
        """Reports backend availability, simulation fidelity, and safety latch state."""

    @abstractmethod
    def get_state(self) -> RobotState:
        """Returns the current robot joint state and key end-effector positions."""

    @abstractmethod
    def get_joint_names(self) -> tuple[str, ...]:
        """Returns ordered controlled joint names."""

    @abstractmethod
    def get_joint_positions(self) -> np.ndarray:
        """Returns a copy of current controlled joint angles (rad)."""

    @abstractmethod
    def get_joint_velocities(self) -> np.ndarray:
        """Returns a copy of current controlled joint velocities (rad/s)."""

    @abstractmethod
    def get_joint_limits(self) -> tuple[np.ndarray, np.ndarray]:
        """Returns `(lower_limits, upper_limits)` in radians matching `get_joint_names()`."""

    @abstractmethod
    def get_neutral_pose(self) -> np.ndarray:
        """Returns a verified feasible neutral upper-body configuration."""

    @abstractmethod
    def get_hand_pose(self, arm: str, closure_ratio: float) -> dict[str, float]:
        """Returns model-verified Revo finger joint targets for `arm` ('left'|'right') and closure in [0, 1]."""

    @abstractmethod
    def check_configuration_feasibility(self, q_target: np.ndarray) -> FeasibilityCheckResult:
        """Validates numerical finiteness, physical joint limits, and self-collision safety."""

    @abstractmethod
    def submit_joint_target(
        self,
        q_target: np.ndarray,
        *,
        timestamp_s: float | None = None,
        estop: EmergencyStopController | None = None,
        enforce_feasibility: bool = True,
    ) -> ExecutionFeedback:
        """Validates and executes a single joint-space target step."""

    @abstractmethod
    def execute_trajectory(
        self,
        waypoints: Sequence[np.ndarray],
        *,
        dt_s: float = 1.0 / 50.0,
        estop: EmergencyStopController | None = None,
        cancel_check: Callable[[], bool] | None = None,
        timeout_s: float | None = None,
        on_step: Callable[[int, RobotState], None] | None = None,
    ) -> ExecutionFeedback:
        """Pre-validates and executes a sequence of joint waypoints with step-level safety checks."""

    @abstractmethod
    def set_hand_closure(
        self,
        arm: str,
        closure_ratio: float,
        *,
        duration_s: float = 0.4,
        estop: EmergencyStopController | None = None,
        cancel_check: Callable[[], bool] | None = None,
    ) -> ExecutionFeedback:
        """Smoothly opens (`closure_ratio=0.0`) or closes (`closure_ratio=1.0`) the requested Revo hand."""

    @abstractmethod
    def stop(self) -> None:
        """Immediately signals any active trajectory execution to halt."""

    @abstractmethod
    def reset(self) -> RobotState:
        """Resets the robot back to its feasible neutral configuration (does not clear an E-Stop latch)."""

    @abstractmethod
    def close(self) -> None:
        """Releases backend resources cleanly."""
