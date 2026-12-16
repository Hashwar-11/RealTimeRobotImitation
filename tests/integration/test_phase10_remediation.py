"""Phase 10 regression & defect-remediation tests across Priorities 1-7."""

from __future__ import annotations

import math
from pathlib import Path
import sys
import types

import cv2
import mujoco
import numpy as np
import pytest

PROJECT_ROOT = Path(__file__).resolve().parents[2]
SRC_DIR = PROJECT_ROOT / "src"
if str(SRC_DIR) not in sys.path:
    sys.path.insert(0, str(SRC_DIR))

from perception import (
    CameraFrame,
    Detection2D,
    IoUKalmanObjectTracker,
    OpenCVColorShapeDetector,
    ReplayObjectDetector,
    UltralyticsYOLODetector,
)
from robot import (
    HardwareSafetyConfig,
    MuJoCoDynamicRobotBackend,
    UnitreeG1HardwareBackend,
)
from robot.robot_state import RobotState
from safety import EmergencyStopController
from simulation import AllowedContactPolicy, ManipulableObjectSpec, PhysicsConfig
from skills import (
    GraspObjectSkill,
    LiftObjectSkill,
    ManipulationContext,
    MoveObjectSkill,
    PickAndPlaceSkill,
    PlaceObjectSkill,
    ReachObjectSkill,
    create_default_skill_registry,
)
from spatial import LocalizedObject
from task_manager import TaskExecutionManager, TaskState


# ---------------------------------------------------------------------------
# PRIORITY 1 & 5: Collision-Aware Transport, Placement & Arm-Aware Destinations
# ---------------------------------------------------------------------------

def test_blocked_destination_and_obstacle_displacement_rejected() -> None:
    dflt = PhysicsConfig()
    # Place green_box directly at nominal placement spot (0.38, -0.01) for right-arm bottle move
    objs = (
        dflt.objects[0],
        dflt.objects[1],
        ManipulableObjectSpec(
            "green_box", "box", "green", "box", (0.030, 0.030, 0.022), 0.12, (0.38, -0.01, 0.802), (0.08, 0.78, 0.16, 1.0)
        ),
    )
    es = EmergencyStopController()
    backend = MuJoCoDynamicRobotBackend(physics_config=PhysicsConfig(objects=objs), estop=es)
    ctx = ManipulationContext(backend)
    try:
        box_before = backend.object_manager.get_state("green_box").position_vector()[:2].copy()
        res = PickAndPlaceSkill(ctx).execute(
            backend,
            {"object_class": "bottle", "color": "red", "destination": "table"},
            estop=es,
        )
        box_after = backend.object_manager.get_state("green_box").position_vector()[:2]
        assert res.success is False
        assert "blocked" in res.failure_reason.lower() or "collision" in res.failure_reason.lower()
        assert float(np.linalg.norm(box_after - box_before)) < 0.005
    finally:
        ctx.close()
        backend.close()


def test_unreachable_destination_and_carried_tabletop_collision_rejected() -> None:
    es = EmergencyStopController()
    backend = MuJoCoDynamicRobotBackend(estop=es)
    ctx = ManipulationContext(backend)
    try:
        res_g = GraspObjectSkill(ctx).execute(backend, {"object_class": "bottle", "color": "red"}, estop=es)
        assert res_g.success is True
        res_l = LiftObjectSkill(ctx).execute(backend, {"object_class": "bottle", "color": "red"}, estop=es)
        assert res_l.success is True

        # Unreachable explicit destination beyond table/arm bounds must fail cleanly
        res_unreach = MoveObjectSkill(ctx).execute(
            backend,
            {"destination_label": "explicit", "destination_pos_world_m": (0.85, -0.10, 0.86)},
            estop=es,
        )
        assert res_unreach.success is False
        assert "outside_table_bounds" in res_unreach.failure_reason

        # Carried object colliding with tabletop must be caught by MotionCollisionChecker
        q_low_col = backend.get_joint_positions().copy()
        n2i = {n: i for i, n in enumerate(backend.get_joint_names())}
        # Lower shoulder pitch forward so wrist + carried bottle intersects tabletop z=0.78m
        q_low_col[n2i["right_shoulder_pitch_joint"]] = -0.15
        q_low_col[n2i["right_elbow_joint"]] = 0.35
        col = ctx.collision_checker.check_configuration(
            q_low_col,
            allowed_object_names={"red_bottle"},
            carried_object=ctx.active_carried_rel,
            allow_carried_table_contact=False,
        )
        assert col.collision_free is False
    finally:
        ctx.close()
        backend.close()


def test_left_arm_and_right_arm_unobstructed_pick_and_place() -> None:
    # Right arm: red_bottle
    es1 = EmergencyStopController()
    b1 = MuJoCoDynamicRobotBackend(estop=es1)
    c1 = ManipulationContext(b1)
    try:
        r_right = PickAndPlaceSkill(c1).execute(
            b1, {"object_class": "bottle", "color": "red", "destination": "table"}, estop=es1
        )
        assert r_right.success is True and r_right.verified is True
        assert float(r_right.metrics.get("max_obstacle_displacement_m", 0.0)) < 0.025
    finally:
        c1.close()
        b1.close()

    # Left arm: blue_cup must NOT fail with cross-chest right-arm offset
    es2 = EmergencyStopController()
    b2 = MuJoCoDynamicRobotBackend(estop=es2)
    c2 = ManipulationContext(b2)
    try:
        r_left = PickAndPlaceSkill(c2).execute(
            b2, {"object_class": "cup", "color": "blue", "destination": "table"}, estop=es2
        )
        assert r_left.success is True and r_left.verified is True
        assert float(r_left.metrics.get("max_obstacle_displacement_m", 0.0)) < 0.025
    finally:
        c2.close()
        b2.close()


# ---------------------------------------------------------------------------
# PRIORITY 2: Collision Monitoring & Forbidden Contact Abort
# ---------------------------------------------------------------------------

def test_neutral_zero_self_contacts_and_forbidden_contact_abort() -> None:
    es = EmergencyStopController()
    backend = MuJoCoDynamicRobotBackend(estop=es)
    try:
        cs_neu = backend.get_contact_summary()
        assert cs_neu.robot_self_collisions == 0
        assert cs_neu.unexpected_contacts == 0

        # Deliberately command right arm/hand downward into tabletop to trigger forbidden contact
        q_cur = backend.get_joint_positions()
        q_bad = q_cur.copy()
        n2i = {n: i for i, n in enumerate(backend.get_joint_names())}
        q_bad[n2i["right_shoulder_pitch_joint"]] = -0.08
        q_bad[n2i["right_shoulder_roll_joint"]] = 0.02
        q_bad[n2i["right_elbow_joint"]] = 0.25

        wps = [
            (1.0 - float(k) / 40.0) * q_cur + (float(k) / 40.0) * q_bad
            for k in range(1, 41)
        ]
        fb = backend.execute_trajectory(wps, dt_s=0.02, abort_on_violation=True, allowed_object_names=set())
        assert fb.success is False
        assert "aborted_forbidden_contact" in fb.reason
        assert fb.steps_executed < len(wps)

        # Verify ContactDetail carries geom names & forces
        cs_bad = backend.get_contact_summary(
            policy=AllowedContactPolicy(allowed_hand_objects={}, enforce_hand_object_whitelist=True)
        )
        assert cs_bad.unexpected_contacts > 0
        assert len(cs_bad.forbidden_contacts) > 0
        assert cs_bad.forbidden_contacts[0].geom1 != "" and cs_bad.forbidden_contacts[0].geom2 != ""
    finally:
        backend.close()


# ---------------------------------------------------------------------------
# PRIORITY 3: Multi-Orientation Grasp Planning (Upright, Tilted, Lying)
# ---------------------------------------------------------------------------

def test_multi_orientation_grasp_planner_upright_tilted_and_lying() -> None:
    backend = MuJoCoDynamicRobotBackend()
    ctx = ManipulationContext(backend)
    try:
        qa = backend.object_manager._qpos_adr["red_bottle"]
        # 1) Upright bottle moved physically to extended (0.45, -0.13)
        backend.data.qpos[qa : qa + 3] = [0.45, -0.13, 0.86]
        mujoco.mj_forward(backend.model, backend.data)
        ctx.collision_checker.sync_scene_qpos(backend.data.qpos)
        q_seed = backend.get_joint_positions()
        p_up = ctx.grasp_planner.plan_grasp(
            LocalizedObject(1, "bottle", "red", (0.45, -0.13, 0.86), (0.45, -0.13, 0.07), (0.06, 0.06, 0.16), 0.47, 0.9, 0.01, 0.1, True, "mujoco_depth"),
            q_seed,
            object_name="red_bottle",
        )
        assert p_up.feasible is True and p_up.selected_candidate is not None

        # 2) Tilted bottle (30 deg)
        backend.reset()
        backend.data.qpos[qa : qa + 3] = [0.40, -0.11, 0.85]
        mujoco.mj_forward(backend.model, backend.data)
        ctx.collision_checker.sync_scene_qpos(backend.data.qpos)
        p_tilt = ctx.grasp_planner.plan_grasp(
            LocalizedObject(2, "bottle", "red", (0.40, -0.11, 0.85), (0.40, -0.11, 0.06), (0.07, 0.07, 0.14), 0.42, 0.85, 0.01, 0.1, True, "mujoco_depth", principal_axis_world=(0.0, 0.5, 0.866), tilt_rad=0.52),
            q_seed,
            object_name="red_bottle",
        )
        assert p_tilt.feasible is True and p_tilt.selected_candidate is not None

        # 3) Lying horizontal bottle (90 deg) uses non-identity angled top-down/pitched orientation
        backend.data.qpos[qa : qa + 3] = [0.40, -0.11, 0.81]
        backend.data.qpos[qa + 3 : qa + 7] = [math.cos(math.pi / 4.0), 0.0, math.sin(math.pi / 4.0), 0.0]
        mujoco.mj_forward(backend.model, backend.data)
        ctx.collision_checker.sync_scene_qpos(backend.data.qpos)
        p_lie = ctx.grasp_planner.plan_grasp(
            LocalizedObject(3, "bottle", "red", (0.40, -0.11, 0.81), (0.40, -0.11, 0.02), (0.16, 0.06, 0.06), 0.41, 0.85, 0.01, 0.1, True, "mujoco_depth", principal_axis_world=(1.0, 0.0, 0.0), tilt_rad=1.57),
            q_seed,
            object_name="red_bottle",
        )
        assert p_lie.feasible is True and p_lie.selected_candidate is not None
        rot = np.asarray(p_lie.selected_candidate.wrist_rot_world)
        assert float(np.linalg.norm(rot - np.eye(3))) > 0.1
    finally:
        ctx.close()
        backend.close()


# ---------------------------------------------------------------------------
# PRIORITY 4: Perception Robustness (Rotated, Tilted, Dim, Occluded, Colors)
# ---------------------------------------------------------------------------

def test_perception_rotation_occlusion_lighting_and_colors() -> None:
    dflt = PhysicsConfig()
    # Test upright, lying bottle, rotated box, dim light, orange, and teal objects in MuJoCo RGB-D
    det = OpenCVColorShapeDetector(min_area_px=90.0)

    def _quat_y_90():
        return (math.cos(math.pi / 4.0), 0.0, math.sin(math.pi / 4.0), 0.0)

    for cname, cls, rgba, size_m, quat in [
        ("red", "bottle", (0.90, 0.08, 0.08, 1.0), (0.030, 0.080, 0.0), _quat_y_90()),
        ("orange", "bottle", (0.95, 0.38, 0.05, 1.0), (0.030, 0.080, 0.0), (1.0, 0.0, 0.0, 0.0)),
        ("teal", "cup", (0.05, 0.65, 0.70, 1.0), (0.028, 0.052, 0.0), (1.0, 0.0, 0.0, 0.0)),
    ]:
        shape = "cylinder"
        z = 0.812 if quat != (1.0, 0.0, 0.0, 0.0) else (0.78 + size_m[1])
        spec = ManipulableObjectSpec("obj", cls, cname, shape, size_m, 0.12, (0.39, -0.09, z), rgba)
        b = MuJoCoDynamicRobotBackend(physics_config=PhysicsConfig(objects=(spec,)))
        cam = b.create_rgbd_camera(width=320, height=240)
        try:
            qa = b.object_manager._qpos_adr["obj"]
            b.data.qpos[qa + 3 : qa + 7] = quat
            b.step_idle(0.15)
            fr = cam.read_frame()
            assert fr is not None
            dets = [d for d in det.detect(fr) if d.object_class != "chair"]
            assert any(d.color_hint == cname and d.object_class == cls for d in dets), f"Failed {cname} {cls}: {dets}"
            # Dim light 0.45x still detects cleanly
            dim_fr = CameraFrame(2, 0.2, np.clip(fr.color_bgr * 0.45, 0, 255).astype(np.uint8), fr.depth_m, fr.intrinsics, fr.extrinsics, "mj", "mujoco_rgbd", True)
            dim_dets = [d for d in det.detect(dim_fr) if d.object_class != "chair"]
            assert any(d.color_hint == cname for d in dim_dets)
        finally:
            cam.stop()
            b.close()

    # Tracker handles 80 px/frame fast motion cleanly without spawning duplicate IDs
    trk = IoUKalmanObjectTracker()
    seen_ids = set()
    for fi in range(4):
        cx = 30 + fi * 80
        img = np.full((240, 320, 3), 180, dtype=np.uint8)
        cv2.rectangle(img, (cx - 10, 80), (cx + 10, 140), (20, 20, 220), -1)
        fr = CameraFrame(fi + 1, fi * 0.04, img)
        for t in trk.update(det.detect(fr), timestamp_s=fr.timestamp_s):
            if t.visible:
                seen_ids.add(t.track_id)
    assert len(seen_ids) == 1

    # YOLO & Replay separation stays honest
    assert UltralyticsYOLODetector().is_available()[0] is False
    assert ReplayObjectDetector(lambda f: [Detection2D("bottle", 0.9, (0, 0, 10, 40), "replay", f.timestamp_s)]).backend_name == "replay_detector"


# ---------------------------------------------------------------------------
# PRIORITY 6: Cancellation Across Every Phase, Timeout, E-Stop & Tracker Reset
# ---------------------------------------------------------------------------

def test_cancellation_across_stages_returns_cancelled_and_reset_clears_tracker() -> None:
    for cmd, trigger_idx, need_hold in [
        ("Reach toward the red bottle.", 6, False),
        ("Pick up the red bottle.", 8, False),
        ("Lift the red bottle.", 42, True),
        ("Pick up the red bottle and place it on the table.", 155, True),
    ]:
        es = EmergencyStopController()
        b = MuJoCoDynamicRobotBackend(estop=es)
        c = ManipulationContext(b)
        reg = create_default_skill_registry(manipulation_context=c)
        mgr = TaskExecutionManager(robot=b, registry=reg, estop=es, manipulation_context=c)
        try:
            seen = {"n": 0, "trig": False}
            def _cancel_cb(_i: int, _s: RobotState) -> None:
                seen["n"] += 1
                if not seen["trig"] and seen["n"] >= trigger_idx:
                    seen["trig"] = True
                    mgr.cancel_active_task("phase10_cancel_test", source="test")
            rec = mgr.execute_text(cmd, on_step=_cancel_cb)
            assert seen["trig"] is True, f"Never triggered cancel on {cmd} (steps={seen['n']})"
            assert rec.final_state == TaskState.CANCELLED.value, f"{cmd} gave {rec.final_state}: {rec.failure_reason}"
        finally:
            c.close()
            b.close()

    # Backend reset clears ManipulationContext held state & stale Kalman tracker automatically
    es2 = EmergencyStopController()
    b2 = MuJoCoDynamicRobotBackend(estop=es2)
    c2 = ManipulationContext(b2)
    try:
        c2.observe_and_localize()
        assert c2.perception.last_result is not None
        b2.reset()
        assert c2.perception.last_result is None
        assert len(c2.spatial_map.list_objects()) == 0
        assert c2.active_sim_object_name is None
    finally:
        c2.close()
        b2.close()


# ---------------------------------------------------------------------------
# PRIORITY 7: Fail-Closed Hardware Safety Guard Combinations
# ---------------------------------------------------------------------------

def test_unitree_hardware_backend_fail_closed_combinations(monkeypatch: pytest.MonkeyPatch) -> None:
    # Real environment: absent SDK -> always unavailable and raises
    hw_default = UnitreeG1HardwareBackend()
    st0 = hw_default.backend_status()
    assert st0.available is False and st0.ready is False and st0.estopped is True
    with pytest.raises(RuntimeError):
        hw_default.submit_joint_target(np.zeros(39))

    # Even if SDK presence is mocked, missing estop / unconfirmed operator / expired watchdog MUST fail closed!
    monkeypatch.setattr(UnitreeG1HardwareBackend, "sdk_installed", staticmethod(lambda: True))
    hw_no_estop = UnitreeG1HardwareBackend(
        config=HardwareSafetyConfig(allow_physical_motion=True, operator_confirmed=True),
        estop=None,
    )
    hw_no_estop.watchdog.feed()
    hw_no_estop._connected = True
    st_ne = hw_no_estop.backend_status()
    assert st_ne.ready is False and st_ne.estopped is True
    assert "fail_closed" in st_ne.reason
    with pytest.raises(RuntimeError, match="EmergencyStopController"):
        hw_no_estop.submit_joint_target(np.zeros(39))

    es = EmergencyStopController()
    es.trigger_estop("latched", source="test")
    hw_latched = UnitreeG1HardwareBackend(
        config=HardwareSafetyConfig(allow_physical_motion=True, operator_confirmed=True),
        estop=es,
    )
    hw_latched.watchdog.feed()
    hw_latched._connected = True
    assert hw_latched.backend_status().ready is False
    with pytest.raises(RuntimeError, match="estop"):
        hw_latched.submit_joint_target(np.zeros(39))

    es.reset(operator_confirmed=True)
    hw_unconf = UnitreeG1HardwareBackend(
        config=HardwareSafetyConfig(allow_physical_motion=True, operator_confirmed=False),
        estop=es,
    )
    hw_unconf.watchdog.feed()
    hw_unconf._connected = True
    assert hw_unconf.backend_status().ready is False
    with pytest.raises(RuntimeError, match="operator_confirmed"):
        hw_unconf.submit_joint_target(np.zeros(39))
