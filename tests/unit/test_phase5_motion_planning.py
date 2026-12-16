"""Tests for Phase 5 target generation, workspace reachability, 7-DoF IK, collisions, and reaching."""

from __future__ import annotations

from pathlib import Path
import sys

import numpy as np
import pytest

PROJECT_ROOT = Path(__file__).resolve().parents[2]
SRC_DIR = PROJECT_ROOT / "src"
if str(SRC_DIR) not in sys.path:
    sys.path.insert(0, str(SRC_DIR))

from motion_planning import (
    ArmIKSolver,
    CollisionAwarePathPlanner,
    MotionCollisionChecker,
    MotionExecutor,
    ReachabilityChecker,
    TargetGenerator,
    TrajectoryPlanner,
    WorkspaceAnalyzer,
)
from robot import MuJoCoDynamicRobotBackend
from safety import EmergencyStopController
from spatial import LocalizedObject


@pytest.fixture()
def dynamic_backend():
    b = MuJoCoDynamicRobotBackend()
    try:
        yield b
    finally:
        b.close()


def _make_local_bottle(pos_w: tuple[float, float, float]) -> LocalizedObject:
    return LocalizedObject(
        track_id=1,
        object_class="bottle",
        color="red",
        position_world_m=pos_w,
        position_base_m=(pos_w[0], pos_w[1], pos_w[2] - 0.79),
        dimensions_m=(0.06, 0.06, 0.16),
        distance_from_base_m=float(np.linalg.norm([pos_w[0], pos_w[1], pos_w[2] - 0.79])),
        confidence=0.92,
        localization_uncertainty_m=0.015,
        timestamp_s=0.1,
        metric_valid=True,
        depth_source="mujoco_depth",
        valid_point_count=200,
        support_surface="table",
    )


def test_reachable_bottle_ik_planning_and_execution_in_mujoco(
    dynamic_backend: MuJoCoDynamicRobotBackend,
) -> None:
    bottle_st = dynamic_backend.object_manager.get_state("red_bottle")
    loc_bottle = _make_local_bottle(bottle_st.position_world_m)

    ws = WorkspaceAnalyzer(dynamic_backend.model, dynamic_backend.data)
    ik = ArmIKSolver(
        dynamic_backend.model,
        dynamic_backend.bundle.g1_base_qpos,
        dynamic_backend.qpos_indices,
        dynamic_backend.lower_limits,
        dynamic_backend.upper_limits,
    )
    checker = ReachabilityChecker(ws, ik)
    col_chk = MotionCollisionChecker(
        dynamic_backend.model,
        dynamic_backend.bundle.g1_base_qpos,
        dynamic_backend.qpos_indices,
        dynamic_backend.lower_limits,
        dynamic_backend.upper_limits,
        object_qpos_snapshot=dynamic_backend.data.qpos,
    )
    planner = CollisionAwarePathPlanner(col_chk)
    executor = MotionExecutor(dynamic_backend, planner, TrajectoryPlanner(dt_s=0.02))

    arm = ws.choose_arm(loc_bottle.world_vector(), requested_arm="auto")
    assert arm == "right"

    target = TargetGenerator().generate_reach_target(loc_bottle, arm=arm)
    reach_chk = checker.check_target(target, dynamic_backend.get_joint_positions(), wrist_point="pre_grasp")
    assert reach_chk.feasible is True and reach_chk.ik_result is not None
    assert reach_chk.ik_result.pos_error_m < 0.02

    exec_res = executor.move_to_joint_goal(
        reach_chk.ik_result.q_solution,
        arm=arm,
        target_ee_pos_m=target.pre_grasp_wrist_world_m,
        ee_tol_m=0.04,
    )
    assert exec_res.success is True
    assert exec_res.final_ee_error_m < 0.035
    assert exec_res.feedback is not None
    assert exec_res.feedback.joint_limit_violations == 0
    assert exec_res.feedback.self_collisions == 0


def test_unreachable_and_table_collision_targets_rejected(
    dynamic_backend: MuJoCoDynamicRobotBackend,
) -> None:
    ws = WorkspaceAnalyzer(dynamic_backend.model, dynamic_backend.data)
    ik = ArmIKSolver(
        dynamic_backend.model,
        dynamic_backend.bundle.g1_base_qpos,
        dynamic_backend.qpos_indices,
        dynamic_backend.lower_limits,
        dynamic_backend.upper_limits,
    )
    checker = ReachabilityChecker(ws, ik)
    col_chk = MotionCollisionChecker(
        dynamic_backend.model,
        dynamic_backend.bundle.g1_base_qpos,
        dynamic_backend.qpos_indices,
        dynamic_backend.lower_limits,
        dynamic_backend.upper_limits,
        object_qpos_snapshot=dynamic_backend.data.qpos,
    )

    # 1. Target beyond robot reach (1.35 m forward)
    far_bottle = _make_local_bottle((1.35, -0.10, 0.86))
    far_target = TargetGenerator().generate_reach_target(far_bottle, arm="right")
    far_chk = checker.check_target(far_target, dynamic_backend.get_joint_positions(), wrist_point="grasp")
    assert far_chk.feasible is False
    assert "beyond_arm_reach" in far_chk.reason

    # 2. Target inside/below the tabletop surface -> rejected by collision & table clearance
    q_low_table = ik.solve_wrist_pose(
        arm="right",
        target_pos_world_m=np.array([0.42, -0.10, 0.72]),
        target_rot_world=np.eye(3),
        q_seed=dynamic_backend.get_joint_positions(),
        ori_weight=0.0,
    )
    if q_low_table.success:
        col_res = col_chk.check_configuration(q_low_table.q_solution)
        assert col_res.collision_free is False
        assert col_res.environment_collision is True


def test_motion_smoothness_and_cancellation(
    dynamic_backend: MuJoCoDynamicRobotBackend,
) -> None:
    bottle_st = dynamic_backend.object_manager.get_state("red_bottle")
    loc_bottle = _make_local_bottle(bottle_st.position_world_m)
    ws = WorkspaceAnalyzer(dynamic_backend.model, dynamic_backend.data)
    ik = ArmIKSolver(
        dynamic_backend.model,
        dynamic_backend.bundle.g1_base_qpos,
        dynamic_backend.qpos_indices,
        dynamic_backend.lower_limits,
        dynamic_backend.upper_limits,
    )
    col_chk = MotionCollisionChecker(
        dynamic_backend.model,
        dynamic_backend.bundle.g1_base_qpos,
        dynamic_backend.qpos_indices,
        dynamic_backend.lower_limits,
        dynamic_backend.upper_limits,
        object_qpos_snapshot=dynamic_backend.data.qpos,
    )
    executor = MotionExecutor(dynamic_backend, CollisionAwarePathPlanner(col_chk), TrajectoryPlanner())
    target = TargetGenerator().generate_reach_target(loc_bottle, arm="right")
    q_goal = ik.solve_wrist_pose(
        arm="right",
        target_pos_world_m=target.pre_grasp_wrist_world_m,
        target_rot_world=target.target_wrist_rot_world,
        q_seed=dynamic_backend.get_joint_positions(),
    ).q_solution

    # Smoothness: quintic interpolation bounded in velocity
    wps = TrajectoryPlanner(dt_s=0.02).plan_trajectory([dynamic_backend.get_joint_positions(), q_goal])
    diffs = np.abs(np.diff(np.stack(wps), axis=0)) / 0.02
    assert float(np.max(diffs)) <= 2.2

    # Cancellation during reach
    estop = EmergencyStopController()
    exec_res = executor.move_to_joint_goal(
        q_goal,
        arm="right",
        estop=estop,
        on_step=lambda idx, _st: estop.request_cancel("test_cancel") if idx >= 6 else None,
    )
    assert exec_res.success is False
    assert exec_res.feedback is not None and exec_res.feedback.interrupted_by_cancel is True
