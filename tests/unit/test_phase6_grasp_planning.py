"""Tests for Phase 6 Revo five-finger grasp planning, limits/signs, and simulated contact verification."""

from __future__ import annotations

from pathlib import Path
import sys

import numpy as np
import pytest

PROJECT_ROOT = Path(__file__).resolve().parents[2]
SRC_DIR = PROJECT_ROOT / "src"
if str(SRC_DIR) not in sys.path:
    sys.path.insert(0, str(SRC_DIR))

from manipulation import (
    GraspPlanner,
    GraspVerifier,
    RevoHandController,
    compute_revo_hand_posture,
)
from motion_planning import (
    ArmIKSolver,
    CollisionAwarePathPlanner,
    MotionCollisionChecker,
    MotionExecutor,
    TrajectoryPlanner,
    WorkspaceAnalyzer,
)
from robot import MuJoCoDynamicRobotBackend
from skills.base_skill import quintic_blend_waypoints
from spatial import LocalizedObject


@pytest.fixture()
def dyn_backend():
    b = MuJoCoDynamicRobotBackend()
    try:
        yield b
    finally:
        b.close()


def _loc(name: str, cls: str, color: str, pos_w: tuple[float, float, float], dims=(0.06, 0.06, 0.16)) -> LocalizedObject:
    return LocalizedObject(
        track_id=1,
        object_class=cls,
        color=color,
        position_world_m=pos_w,
        position_base_m=(pos_w[0], pos_w[1], pos_w[2] - 0.79),
        dimensions_m=dims,
        distance_from_base_m=float(np.linalg.norm([pos_w[0], pos_w[1], pos_w[2] - 0.79])),
        confidence=0.92,
        localization_uncertainty_m=0.015,
        timestamp_s=0.1,
        metric_valid=True,
        depth_source="mujoco_depth",
        valid_point_count=180,
        support_surface="table",
    )


def test_left_right_revo_sign_asymmetry_and_joint_limits(
    dyn_backend: MuJoCoDynamicRobotBackend,
) -> None:
    names = dyn_backend.get_joint_names()
    lo, hi = dyn_backend.get_joint_limits()
    s_lo, s_hi = dyn_backend.get_safe_joint_limits()
    n2i = {n: i for i, n in enumerate(names)}

    for arm in ("left", "right"):
        for posture in ("open", "cylindrical_close", "box_close", "hold", "release"):
            targets = compute_revo_hand_posture(arm, posture, names, lo, hi)
            for jn, val in targets.items():
                idx = n2i[jn]
                assert s_lo[idx] <= val <= s_hi[idx], f"{jn}={val} outside safe [{s_lo[idx]}, {s_hi[idx]}]"

    l_close = compute_revo_hand_posture("left", "cylindrical_close", names, lo, hi)
    r_close = compute_revo_hand_posture("right", "cylindrical_close", names, lo, hi)
    assert l_close["left_hand_index_0_joint"] < -0.7
    assert r_close["right_hand_index_0_joint"] > 0.7
    assert l_close["left_hand_thumb_2_joint"] > 0.8
    assert r_close["right_hand_thumb_2_joint"] < -0.8


def test_grasp_planning_for_supported_and_infeasible_objects(
    dyn_backend: MuJoCoDynamicRobotBackend,
) -> None:
    ws = WorkspaceAnalyzer(dyn_backend.model, dyn_backend.data)
    ik = ArmIKSolver(
        dyn_backend.model,
        dyn_backend.bundle.g1_base_qpos,
        dyn_backend.qpos_indices,
        dyn_backend.lower_limits,
        dyn_backend.upper_limits,
    )
    cc = MotionCollisionChecker(
        dyn_backend.model,
        dyn_backend.bundle.g1_base_qpos,
        dyn_backend.qpos_indices,
        dyn_backend.lower_limits,
        dyn_backend.upper_limits,
        object_qpos_snapshot=dyn_backend.data.qpos,
    )
    planner = GraspPlanner(
        ws,
        ik,
        cc,
        dyn_backend.get_joint_names(),
        dyn_backend.lower_limits,
        dyn_backend.upper_limits,
    )

    bottle_st = dyn_backend.object_manager.get_state("red_bottle")
    plan_b = planner.plan_grasp(
        _loc("red_bottle", "bottle", "red", bottle_st.position_world_m),
        dyn_backend.get_joint_positions(),
        object_name="red_bottle",
    )
    assert plan_b.feasible is True and plan_b.selected_candidate is not None
    assert plan_b.selected_candidate.arm == "right"

    cup_st = dyn_backend.object_manager.get_state("blue_cup")
    plan_c = planner.plan_grasp(
        _loc("blue_cup", "cup", "blue", cup_st.position_world_m, dims=(0.056, 0.056, 0.104)),
        dyn_backend.get_joint_positions(),
        object_name="blue_cup",
    )
    assert plan_c.feasible is True and plan_c.selected_candidate is not None
    assert plan_c.selected_candidate.arm == "left"

    # Reject oversized object
    plan_wide = planner.plan_grasp(
        _loc("huge_box", "box", "red", (0.40, -0.10, 0.86), dims=(0.18, 0.18, 0.12)),
        dyn_backend.get_joint_positions(),
        object_name="green_box",
    )
    assert plan_wide.feasible is False
    assert "too_wide" in plan_wide.reason

    # Reject unreachable object
    plan_far = planner.plan_grasp(
        _loc("far_bottle", "bottle", "red", (1.35, -0.10, 0.86)),
        dyn_backend.get_joint_positions(),
        object_name="red_bottle",
    )
    assert plan_far.feasible is False


def test_simulated_contact_verification_and_empty_air_failure_detection(
    dyn_backend: MuJoCoDynamicRobotBackend,
) -> None:
    ws = WorkspaceAnalyzer(dyn_backend.model, dyn_backend.data)
    ik = ArmIKSolver(
        dyn_backend.model,
        dyn_backend.bundle.g1_base_qpos,
        dyn_backend.qpos_indices,
        dyn_backend.lower_limits,
        dyn_backend.upper_limits,
    )
    cc = MotionCollisionChecker(
        dyn_backend.model,
        dyn_backend.bundle.g1_base_qpos,
        dyn_backend.qpos_indices,
        dyn_backend.lower_limits,
        dyn_backend.upper_limits,
        object_qpos_snapshot=dyn_backend.data.qpos,
    )
    planner = GraspPlanner(
        ws,
        ik,
        cc,
        dyn_backend.get_joint_names(),
        dyn_backend.lower_limits,
        dyn_backend.upper_limits,
    )
    executor = MotionExecutor(dyn_backend, CollisionAwarePathPlanner(cc), TrajectoryPlanner())
    hand_ctrl = RevoHandController(dyn_backend)
    verifier = GraspVerifier(dyn_backend.contact_monitor, dyn_backend.object_manager)

    # 1. Closing hand in empty air at neutral must report grasp failure (never fake success!)
    hand_ctrl.move_to_posture("right", "cylindrical_close", duration_s=0.35, hold_steps=5)
    empty_res = verifier.verify_contact_grasp(arm="right", object_name="red_bottle")
    assert empty_res.success is False
    assert empty_res.contact_detected is False
    assert empty_res.verification_source == "mujoco_simulated_contact"
    assert empty_res.has_physical_tactile_sensors is False

    # 2. Reset, execute planned grasp on red_bottle, close fingers, verify real contact
    dyn_backend.reset()
    cc.sync_scene_qpos(dyn_backend.data.qpos)
    bottle_st = dyn_backend.object_manager.get_state("red_bottle")
    plan = planner.plan_grasp(
        _loc("red_bottle", "bottle", "red", bottle_st.position_world_m),
        dyn_backend.get_joint_positions(),
        object_name="red_bottle",
    )
    assert plan.feasible is True and plan.q_pre_grasp is not None and plan.q_grasp is not None and plan.q_close is not None

    r1 = executor.move_to_joint_goal(plan.q_pre_grasp, arm="right", allowed_object_names=None)
    assert r1.success is True
    cc.sync_scene_qpos(dyn_backend.data.qpos)
    r2 = executor.move_to_joint_goal(plan.q_grasp, arm="right", allowed_object_names={"red_bottle"})
    assert r2.success is True

    fb_close = dyn_backend.execute_trajectory(
        quintic_blend_waypoints(dyn_backend.get_joint_positions(), plan.q_close, 30) + [plan.q_close] * 10
    )
    assert fb_close.success is True

    grasp_ver = verifier.verify_contact_grasp(arm="right", object_name="red_bottle")
    assert grasp_ver.success is True
    assert grasp_ver.contact_detected is True
    assert grasp_ver.contact_count >= 2
    assert grasp_ver.normal_force_n > 1.0
    assert grasp_ver.verification_source == "mujoco_simulated_contact"
    assert grasp_ver.has_physical_tactile_sensors is False
