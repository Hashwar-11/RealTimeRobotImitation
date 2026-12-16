"""Conservative physical Unitree G1 hardware backend interface with staged validation & watchdog.

Safety architecture (Phase 9):
- Remains explicitly DISABLED by default (`allow_physical_motion=False`).
- Checks actual installation of `unitree_sdk2py` via `importlib.util.find_spec`;
  never guesses or invents unpublished DDS topic names or SDK calls.
- Requires all four locks before emitting any physical actuator command:
  1. Valid `unitree_sdk2py` installation & live communication connection.
  2. Explicit configuration opt-in (`allow_physical_motion=True`) and operator confirmation.
  3. Unlatched `EmergencyStopController` + physical E-Stop readiness.
  4. Active non-expired `HardwareWatchdog` heartbeat.
"""

from __future__ import annotations

from dataclasses import asdict, dataclass
import importlib.util
import time
from typing import Any, Callable, Sequence

import numpy as np

from robot.robot_interface import RobotInterface
from robot.robot_state import (
    BackendStatus,
    ExecutionFeedback,
    FeasibilityCheckResult,
    RobotState,
)
from safety.emergency_stop import EmergencyStopController

VALIDATION_STAGES: tuple[dict[str, str], ...] = (
    {"stage": "1", "name": "hardware_connection_without_motion", "pass_condition": "DDS link healthy, 0 motion commands emitted"},
    {"stage": "2", "name": "read_only_robot_state_verification", "pass_condition": "Joint positions/velocities/IMU within nominal bounds"},
    {"stage": "3", "name": "single_joint_low_risk_validation", "pass_condition": "Requested small step matches encoder response within 0.05 rad"},
    {"stage": "4", "name": "individual_arm_movement", "pass_condition": "Left and right arm trajectories track cleanly with E-Stop tested"},
    {"stage": "5", "name": "revo_hand_movement", "pass_condition": "Open/close asymmetric left/right finger commands verified visually"},
    {"stage": "6", "name": "reaching_without_object_contact", "pass_condition": "Workspace target reached cleanly without table/self contact"},
    {"stage": "7", "name": "controlled_lightweight_grasp", "pass_condition": "Stable grasp on empty plastic bottle under operator supervision"},
    {"stage": "8", "name": "supervised_lift", "pass_condition": "Bottle lifted >= 0.08m without slip or over-current fault"},
    {"stage": "9", "name": "supervised_pick_and_place", "pass_condition": "End-to-end pick, transport, release verified at operator distance"},
)


@dataclass(frozen=True)
class HardwareSafetyConfig:
    """Explicit safety parameters governing physical Unitree G1 deployment."""

    allow_physical_motion: bool = False
    operator_confirmed: bool = False
    network_interface: str = "eth0"
    command_timeout_s: float = 0.25
    watchdog_timeout_s: float = 0.50
    max_joint_velocity_rad_s: float = 1.50
    max_joint_step_rad: float = 0.08
    require_physical_estop_ready: bool = True

    def to_dict(self) -> dict[str, Any]:
        return asdict(self)


class HardwareWatchdog:
    """Command/communication heartbeat watchdog halting hardware motion on expiry."""

    def __init__(self, timeout_s: float = 0.50) -> None:
        self.timeout_s = float(timeout_s)
        self._last_heartbeat_s: float | None = None
        self._tripped = False

    def feed(self) -> None:
        self._last_heartbeat_s = time.monotonic()
        self._tripped = False

    def check(self) -> tuple[bool, str]:
        if self._tripped:
            return False, "hardware_watchdog_tripped"
        if self._last_heartbeat_s is None:
            return False, "hardware_watchdog_never_fed"
        age = time.monotonic() - self._last_heartbeat_s
        if age > self.timeout_s:
            self._tripped = True
            return False, f"hardware_watchdog_expired:{age:.3f}s>{self.timeout_s:.3f}s"
        return True, "ok"


class UnitreeG1HardwareBackend(RobotInterface):
    """Safely isolated physical Unitree G1 + Revo backend requiring verified SDK2 & operator opt-in."""

    def __init__(
        self,
        *,
        config: HardwareSafetyConfig | None = None,
        estop: EmergencyStopController | None = None,
    ) -> None:
        self.config = config or HardwareSafetyConfig()
        self._estop = estop
        self.watchdog = HardwareWatchdog(timeout_s=self.config.watchdog_timeout_s)
        self._connected = False

    @staticmethod
    def sdk_installed() -> bool:
        return importlib.util.find_spec("unitree_sdk2py") is not None

    def staged_validation_protocol(self) -> tuple[dict[str, str], ...]:
        return VALIDATION_STAGES

    def backend_status(self) -> BackendStatus:
        sdk_ok = self.sdk_installed()
        estopped = True if self._estop is None else bool(self._estop.is_estopped)
        ready = bool(
            sdk_ok
            and (self._estop is not None)
            and self.config.allow_physical_motion
            and self.config.operator_confirmed
            and self._connected
            and (not estopped)
        )
        if not sdk_ok:
            reason = (
                "unitree_sdk2py is not installed; physical Unitree G1 backend disabled "
                "(simulation-only environment)."
            )
        elif self._estop is None:
            reason = "estop_controller_missing_fail_closed"
        elif not (self.config.allow_physical_motion and self.config.operator_confirmed):
            reason = "physical_motion_disabled_by_default_requires_operator_confirmation"
        elif not self._connected:
            reason = "hardware_not_connected"
        elif estopped:
            reason = "estop_active"
        else:
            reason = "ok"

        return BackendStatus(
            backend_name="unitree_g1_hardware",
            simulation_mode="disabled_hardware" if not sdk_ok or not self.config.allow_physical_motion else "physical_hardware",
            is_dynamic_physics=False,
            available=sdk_ok,
            ready=ready,
            estopped=estopped,
            has_actuated_head=False,
            controlled_dof=39,
            reason=reason,
        )

    def _assert_hardware_command_authorized(self) -> None:
        if not self.sdk_installed():
            raise RuntimeError(
                "Physical Unitree G1 command refused (disabled in Phase 2-10 until `unitree_sdk2py` is installed and validated)."
            )
        if self._estop is None:
            raise RuntimeError(
                "Physical Unitree G1 command refused: EmergencyStopController is required (fail-closed)."
            )
        if not self.config.allow_physical_motion or not self.config.operator_confirmed:
            raise RuntimeError(
                "Physical Unitree G1 command refused: explicit `allow_physical_motion=True` and `operator_confirmed=True` required."
            )
        allowed, reason = self._estop.check_allowed()
        if not allowed:
            raise RuntimeError(f"Physical Unitree G1 command refused: {reason}")
        wd_ok, wd_reason = self.watchdog.check()
        if not wd_ok:
            raise RuntimeError(f"Physical Unitree G1 command refused: {wd_reason}")
        if not self._connected:
            raise RuntimeError("Physical Unitree G1 command refused: hardware connection not established.")

    def get_state(self) -> RobotState:
        self._assert_hardware_command_authorized()
        raise NotImplementedError("Read-only SDK2 subscriber awaits verified G1 firmware/topic config.")

    def get_joint_names(self) -> tuple[str, ...]:
        self._assert_hardware_command_authorized()
        raise NotImplementedError("Requires live SDK2 joint mapping validation.")

    def get_joint_positions(self) -> np.ndarray:
        self._assert_hardware_command_authorized()
        raise NotImplementedError("Requires live SDK2 joint state stream.")

    def get_joint_velocities(self) -> np.ndarray:
        self._assert_hardware_command_authorized()
        raise NotImplementedError("Requires live SDK2 joint velocity stream.")

    def get_joint_limits(self) -> tuple[np.ndarray, np.ndarray]:
        self._assert_hardware_command_authorized()
        raise NotImplementedError("Requires hardware URDF/actuator bound verification.")

    def get_neutral_pose(self) -> np.ndarray:
        self._assert_hardware_command_authorized()
        raise NotImplementedError("Requires hardware neutral verification.")

    def get_hand_pose(self, arm: str, closure_ratio: float) -> dict[str, float]:
        del arm, closure_ratio
        self._assert_hardware_command_authorized()
        raise NotImplementedError("Requires Stage 5 Revo hand hardware calibration.")

    def check_configuration_feasibility(self, q_target: np.ndarray) -> FeasibilityCheckResult:
        del q_target
        return FeasibilityCheckResult(
            feasible=False,
            reason=self.backend_status().reason,
        )

    def submit_joint_target(
        self,
        q_target: np.ndarray,
        *,
        timestamp_s: float | None = None,
        estop: EmergencyStopController | None = None,
        enforce_feasibility: bool = True,
    ) -> ExecutionFeedback:
        del q_target, timestamp_s, estop, enforce_feasibility
        self._assert_hardware_command_authorized()
        raise NotImplementedError("Stage 3 physical lowcmd transmission requires verified unitree_sdk2py.")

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
        del waypoints, dt_s, estop, cancel_check, timeout_s, on_step
        self._assert_hardware_command_authorized()
        raise NotImplementedError("Stage 4 trajectory execution requires verified unitree_sdk2py.")

    def set_hand_closure(
        self,
        arm: str,
        closure_ratio: float,
        *,
        duration_s: float = 0.4,
        estop: EmergencyStopController | None = None,
        cancel_check: Callable[[], bool] | None = None,
    ) -> ExecutionFeedback:
        del arm, closure_ratio, duration_s, estop, cancel_check
        self._assert_hardware_command_authorized()
        raise NotImplementedError("Stage 5 hand hardware control requires verified unitree_sdk2py.")

    def stop(self) -> None:
        return None

    def reset(self) -> RobotState:
        self._assert_hardware_command_authorized()
        raise NotImplementedError("Hardware reset requires operator approval.")

    def close(self) -> None:
        self._connected = False
