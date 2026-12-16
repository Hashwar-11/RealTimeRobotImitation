"""Unit and MuJoCo simulation tests for Phase 2 Robot Abstraction, Motion Skills, and 15-state FSM."""

from __future__ import annotations

from pathlib import Path
import sys
import threading
import time

import numpy as np
import pytest

PROJECT_ROOT = Path(__file__).resolve().parents[2]
SRC_DIR = PROJECT_ROOT / "src"
if str(SRC_DIR) not in sys.path:
    sys.path.insert(0, str(SRC_DIR))

from language import ActionType, CommandValidator, NaturalLanguageCommandParser
from robot import (
    BackendStatus,
    FeasibilityCheckResult,
    MuJoCoKinematicRobotBackend,
    RobotState,
    UnitreeG1HardwareBackend,
)
from safety import EmergencyStopController
from skills import (
    GreetSkill,
    RaiseHandSkill,
    SkillRegistry,
    WaveSkill,
    create_default_skill_registry,
)
from task_manager import (
    InvalidStateTransitionError,
    TaskExecutionManager,
    TaskState,
    TaskStateMachine,
)


@pytest.fixture()
def mujoco_robot():
    backend = MuJoCoKinematicRobotBackend()
    try:
        yield backend
    finally:
        backend.close()


def test_robot_interface_and_backend_status_reporting(mujoco_robot: MuJoCoKinematicRobotBackend) -> None:
    status: BackendStatus = mujoco_robot.backend_status()
    assert status.available is True
    assert status.ready is True
    assert status.simulation_mode == "kinematic_mujoco"
    assert status.is_dynamic_physics is False
    assert status.controlled_dof == 39
    assert status.has_actuated_head is False

    state: RobotState = mujoco_robot.get_state()
    assert state.valid is True
    assert state.self_collision is False
    assert state.joint_limit_violation is False
    assert len(state.q_actual) == 39
    assert "right_wrist_yaw_link" in state.ee_positions_m
    assert "left_wrist_yaw_link" in state.ee_positions_m

    # Verify asymmetric left vs right Revo finger closure conventions from MJCF model ranges.
    left_closed = mujoco_robot.get_hand_pose("left", 1.0)
    right_closed = mujoco_robot.get_hand_pose("right", 1.0)
    assert left_closed["left_hand_index_0_joint"] < -1.0
    assert right_closed["right_hand_index_0_joint"] > 1.0

    # Verify physical Unitree hardware backend remains explicitly disabled.
    hw = UnitreeG1HardwareBackend()
    hw_status = hw.backend_status()
    assert hw_status.available is False
    assert hw_status.ready is False
    assert hw_status.simulation_mode == "disabled_hardware"
    with pytest.raises(RuntimeError, match="disabled in Phase 2"):
        hw.submit_joint_target(np.zeros(39))


def test_skill_registration_and_duplicate_guard() -> None:
    reg = create_default_skill_registry()
    assert set(reg.list_skills()) == {"greet", "raise_hand", "wave"}
    assert isinstance(reg.get_for_action(ActionType.WAVE), WaveSkill)
    assert isinstance(reg.get_for_action(ActionType.RAISE_HAND), RaiseHandSkill)
    assert isinstance(reg.get_for_action(ActionType.GREET), GreetSkill)
    assert isinstance(reg.get_by_name("wave"), WaveSkill)

    with pytest.raises(KeyError):
        reg.get_by_name("nonexistent")
    with pytest.raises(ValueError, match="Duplicate skill"):
        reg.register(WaveSkill())


@pytest.mark.parametrize("arm", ["left", "right"])
def test_wave_skill_left_and_right_in_mujoco(
    mujoco_robot: MuJoCoKinematicRobotBackend,
    arm: str,
) -> None:
    skill = WaveSkill()
    res = skill.execute(mujoco_robot, {"arm": arm, "duration_s": 1.4, "cycles": 2.0})
    assert res.success is True
    assert res.verified is True
    assert res.feedback is not None
    assert res.feedback.joint_limit_violations == 0
    assert res.feedback.self_collisions == 0
    assert res.metrics["peak_wrist_above_shoulder_m"] >= 0.08
    assert res.metrics["shoulder_roll_sweep_rad"] >= 0.18
    assert res.metrics["wrist_lateral_sweep_m"] >= 0.04


@pytest.mark.parametrize("arm", ["left", "right"])
def test_raise_hand_skill_left_and_right_in_mujoco(
    mujoco_robot: MuJoCoKinematicRobotBackend,
    arm: str,
) -> None:
    skill = RaiseHandSkill()
    res = skill.execute(mujoco_robot, {"arm": arm, "hold_duration_s": 0.25})
    assert res.success is True
    assert res.verified is True
    assert res.feedback is not None
    assert res.feedback.joint_limit_violations == 0
    assert res.feedback.self_collisions == 0
    assert res.metrics["wrist_above_shoulder_m"][arm] >= 0.10
    assert res.metrics["max_arm_joint_error_rad"] <= 0.05


def test_greet_skill_composes_raise_and_wave_in_mujoco(
    mujoco_robot: MuJoCoKinematicRobotBackend,
) -> None:
    skill = GreetSkill()
    res = skill.execute(mujoco_robot, {"arm": "right"})
    assert res.success is True
    assert res.verified is True
    assert res.feedback is not None
    assert res.feedback.joint_limit_violations == 0
    assert res.feedback.self_collisions == 0
    subs = res.metrics["sub_skills"]
    assert len(subs) == 2
    assert subs[0]["skill_name"] == "raise_hand" and subs[0]["verified"] is True
    assert subs[1]["skill_name"] == "wave" and subs[1]["verified"] is True


def test_joint_limit_and_collision_feasibility_rejection(
    mujoco_robot: MuJoCoKinematicRobotBackend,
) -> None:
    q_neutral = mujoco_robot.get_neutral_pose()
    _, upper = mujoco_robot.get_joint_limits()

    # 1. Joint-limit violation strictly rejected.
    q_oob = q_neutral.copy()
    r_sh_idx = mujoco_robot.get_joint_index("right_shoulder_pitch_joint")
    q_oob[r_sh_idx] = float(upper[r_sh_idx]) + 0.50
    feas_oob: FeasibilityCheckResult = mujoco_robot.check_configuration_feasibility(q_oob)
    assert feas_oob.feasible is False
    assert "right_shoulder_pitch_joint" in feas_oob.limit_violations

    fb_oob = mujoco_robot.submit_joint_target(q_oob, enforce_feasibility=True)
    assert fb_oob.success is False
    assert fb_oob.joint_limit_violations >= 1

    # 2. Genuine MuJoCo self-collision configuration strictly rejected.
    q_col = q_neutral.copy()
    colliding_joints = {
        "left_shoulder_pitch_joint": -0.35,
        "left_shoulder_roll_joint": -1.40,
        "left_shoulder_yaw_joint": -0.80,
        "left_elbow_joint": 1.70,
        "right_shoulder_pitch_joint": -0.35,
        "right_shoulder_roll_joint": 1.40,
        "right_shoulder_yaw_joint": 0.80,
        "right_elbow_joint": 1.70,
    }
    for jname, val in colliding_joints.items():
        q_col[mujoco_robot.get_joint_index(jname)] = val
    feas_col = mujoco_robot.check_configuration_feasibility(q_col)
    assert feas_col.feasible is False
    assert feas_col.self_collision is True

    fb_col = mujoco_robot.execute_trajectory([q_neutral, q_col])
    assert fb_col.success is False
    assert fb_col.self_collisions >= 1


def test_cancellation_during_execution(mujoco_robot: MuJoCoKinematicRobotBackend) -> None:
    estop = EmergencyStopController()
    reg = create_default_skill_registry()
    mgr = TaskExecutionManager(robot=mujoco_robot, registry=reg, estop=estop)

    seen_steps = 0

    def _cancel_mid_wave(step_idx: int, _state: RobotState) -> None:
        nonlocal seen_steps
        seen_steps = step_idx + 1
        if step_idx >= 12:
            mgr.cancel_active_task(reason="test_mid_wave_cancel")

    rec = mgr.execute_text("Wave your right hand.", on_step=_cancel_mid_wave)
    assert rec.final_state == TaskState.CANCELLED.value
    assert rec.execution_result is not None
    assert rec.execution_result["cancelled"] is True
    assert 12 <= seen_steps < 100
    # Cancellation does NOT latch E-Stop; manager returns safely to IDLE.
    assert estop.is_estopped is False
    assert mgr.state == TaskState.IDLE


def test_task_timeout_handling(mujoco_robot: MuJoCoKinematicRobotBackend) -> None:
    mgr = TaskExecutionManager(robot=mujoco_robot, registry=create_default_skill_registry())

    def _slow_step(_step_idx: int, _state: RobotState) -> None:
        time.sleep(0.015)

    rec = mgr.execute_text("Wave your left hand.", timeout_s=0.05, on_step=_slow_step)
    assert rec.final_state == TaskState.FAILED.value
    assert rec.execution_result is not None
    assert rec.execution_result["timed_out"] is True
    assert mgr.state == TaskState.IDLE


def test_invalid_fsm_transitions_raise() -> None:
    fsm = TaskStateMachine(TaskState.IDLE)
    with pytest.raises(InvalidStateTransitionError):
        fsm.transition(TaskState.EXECUTING, reason="skip_validation")

    fsm.transition(TaskState.LISTENING, reason="start")
    with pytest.raises(InvalidStateTransitionError):
        fsm.transition(TaskState.COMPLETED, reason="skip_pipeline")

    fsm.enter_emergency_stop("estop")
    with pytest.raises(InvalidStateTransitionError):
        fsm.transition(TaskState.EXECUTING, reason="bypass_reset")
    with pytest.raises(PermissionError):
        fsm.reset_to_idle(operator_confirmed=False)

    fsm.reset_to_idle(operator_confirmed=True)
    assert fsm.state == TaskState.IDLE


def test_duplicate_concurrent_motion_rejection(mujoco_robot: MuJoCoKinematicRobotBackend) -> None:
    mgr = TaskExecutionManager(robot=mujoco_robot, registry=create_default_skill_registry())
    started_evt = threading.Event()
    release_evt = threading.Event()

    def _hold_on_step(step_idx: int, _state: RobotState) -> None:
        if step_idx == 5:
            started_evt.set()
            release_evt.wait(timeout=3.0)

    first_records = []

    def _run_first() -> None:
        first_records.append(mgr.execute_text("Raise your right hand.", on_step=_hold_on_step))

    worker = threading.Thread(target=_run_first, daemon=True)
    worker.start()
    assert started_evt.wait(timeout=3.0)

    dup_rec = mgr.execute_text("Wave your left hand.")
    release_evt.set()
    worker.join(timeout=5.0)

    assert dup_rec.final_state == TaskState.FAILED.value
    assert "concurrent_motion_command_rejected" in dup_rec.failure_reason
    assert len(first_records) == 1
    assert first_records[0].final_state == TaskState.COMPLETED.value


def test_emergency_stop_interruption_and_operator_reset(
    mujoco_robot: MuJoCoKinematicRobotBackend,
) -> None:
    estop = EmergencyStopController()
    mgr = TaskExecutionManager(robot=mujoco_robot, registry=create_default_skill_registry(), estop=estop)

    def _trigger_estop_midway(step_idx: int, _state: RobotState) -> None:
        if step_idx == 10:
            mgr.trigger_emergency_stop(reason="operator_panel_estop", source="hardware_button")

    halted = mgr.execute_text("Wave your right hand.", on_step=_trigger_estop_midway)
    assert halted.final_state == TaskState.EMERGENCY_STOP.value
    assert mgr.state == TaskState.EMERGENCY_STOP
    assert estop.is_estopped is True

    # Subsequent motion commands must be rejected while latched.
    blocked = mgr.execute_text("Raise your left hand.")
    assert blocked.final_state == TaskState.EMERGENCY_STOP.value
    assert "estop_active" in blocked.failure_reason

    # Unconfirmed reset fails cleanly.
    with pytest.raises(PermissionError):
        mgr.reset_emergency_stop(operator_confirmed=False)
    assert mgr.state == TaskState.EMERGENCY_STOP

    # Confirmed reset returns safely to IDLE and re-enables validated skills.
    mgr.reset_emergency_stop(operator_confirmed=True)
    assert mgr.state == TaskState.IDLE
    assert estop.is_estopped is False

    resumed = mgr.execute_text("Raise your left hand.")
    assert resumed.final_state == TaskState.COMPLETED.value
    assert resumed.verification_result is not None
    assert resumed.verification_result["verified"] is True
