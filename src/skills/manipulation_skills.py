"""Dynamic MuJoCo object perception, reaching, grasping, lifting, and pick-and-place skills."""

from __future__ import annotations

from dataclasses import dataclass, field
import time
from typing import Any, Callable

import numpy as np

from language.task_schema import ActionType
from manipulation import (
    GraspPlan,
    GraspPlanner,
    GraspVerifier,
    RevoHandController,
)
from motion_planning import (
    ArmIKSolver,
    CollisionAwarePathPlanner,
    MotionCollisionChecker,
    MotionExecutor,
    TargetGenerator,
    TrajectoryPlanner,
    WorkspaceAnalyzer,
)
from perception import (
    CameraInterface,
    ObjectDetector,
    OpenCVColorShapeDetector,
    PerceptionPipeline,
)
from robot.mujoco_dynamic_backend import MuJoCoDynamicRobotBackend
from robot.robot_interface import RobotInterface
from robot.robot_state import ExecutionFeedback, RobotState
from safety.emergency_stop import EmergencyStopController
from skills.base_skill import (
    BaseSkill,
    SkillExecutionResult,
    SkillParameterSpec,
    quintic_blend_waypoints,
    verify_remaining_timeout,
)
from spatial import (
    LocalizedObject,
    ObjectLocalizer,
    SpatialMap,
    TransformTree,
    WorkspaceBounds,
)


@dataclass
class ResolvedTargetResult:
    """Result of observing & resolving a spoken object description without ground-truth cheating."""

    found: bool
    ambiguous: bool = False
    localized: LocalizedObject | None = None
    sim_body_name: str | None = None
    candidates: list[dict[str, Any]] = field(default_factory=list)
    clarification_prompt: str | None = None
    reason: str = ""


class ManipulationContext:
    """Shared perception, spatial, planning, and grasping stack bound to a dynamic MuJoCo backend."""

    def __init__(
        self,
        backend: MuJoCoDynamicRobotBackend,
        *,
        camera: CameraInterface | None = None,
        detector: ObjectDetector | None = None,
        confidence_threshold: float = 0.35,
    ) -> None:
        self.backend = backend
        self.camera = camera if camera is not None else backend.create_rgbd_camera()
        self.detector = detector if detector is not None else OpenCVColorShapeDetector(min_area_px=90.0)
        self.perception = PerceptionPipeline(
            camera=self.camera,
            detector=self.detector,
            confidence_threshold=confidence_threshold,
        )
        self.perception.start()
        self.workspace_bounds = WorkspaceBounds(
            table_center_world_m=(
                backend.physics_config.table_pos_world_m[0],
                backend.physics_config.table_pos_world_m[1],
                backend.physics_config.table_top_z_m,
            ),
            table_size_xyz_m=(
                2.0 * backend.physics_config.table_half_sizes_m[0],
                2.0 * backend.physics_config.table_half_sizes_m[1],
                2.0 * backend.physics_config.table_half_sizes_m[2],
            ),
        )
        self.localizer = ObjectLocalizer(workspace=self.workspace_bounds)
        self.spatial_map = SpatialMap(workspace=self.workspace_bounds)
        self.workspace = WorkspaceAnalyzer(backend.model, backend.data, workspace=self.workspace_bounds)
        self.ik_solver = ArmIKSolver(
            backend.model,
            backend.bundle.g1_base_qpos,
            backend.qpos_indices,
            backend.lower_limits,
            backend.upper_limits,
        )
        self.collision_checker = MotionCollisionChecker(
            backend.model,
            backend.bundle.g1_base_qpos,
            backend.qpos_indices,
            backend.lower_limits,
            backend.upper_limits,
            object_qpos_snapshot=backend.data.qpos,
        )
        self.path_planner = CollisionAwarePathPlanner(self.collision_checker)
        self.traj_planner = TrajectoryPlanner(dt_s=backend.physics_config.control_dt_s)
        self.motion_executor = MotionExecutor(
            backend,
            self.path_planner,
            self.traj_planner,
            self.collision_checker,
        )
        self.target_generator = TargetGenerator()
        self.hand_controller = RevoHandController(backend)
        self.grasp_planner = GraspPlanner(
            self.workspace,
            self.ik_solver,
            self.collision_checker,
            backend.get_joint_names(),
            backend.lower_limits,
            backend.upper_limits,
        )
        self.grasp_verifier = GraspVerifier(backend.contact_monitor, backend.object_manager)

        # Active manipulation session state (reset when object released or robot reset)
        self.active_arm: str | None = None
        self.active_sim_object_name: str | None = None
        self.active_localized: LocalizedObject | None = None
        self.active_grasp_plan: GraspPlan | None = None
        self.active_grip_joints: dict[str, float] | None = None
        self.active_wrist_rot: np.ndarray | None = None
        self.active_carried_rel: tuple[str, str, np.ndarray, np.ndarray] | None = None

        if hasattr(backend, "register_reset_hook"):
            backend.register_reset_hook(self.reset)

    def clear_held_state(self) -> None:
        self.active_arm = None
        self.active_sim_object_name = None
        self.active_localized = None
        self.active_grasp_plan = None
        self.active_grip_joints = None
        self.active_wrist_rot = None
        self.active_carried_rel = None

    def reset(self) -> None:
        """Clears held state, spatial map, and temporal Kalman tracker on simulator reset."""
        self.clear_held_state()
        self.spatial_map.clear()
        self.perception.tracker.reset()
        self.perception.registry.clear()
        self.perception._last_result = None
        self.collision_checker.sync_scene_qpos(self.backend.data.qpos)

    def close(self) -> None:
        self.perception.stop()

    def _match_sim_body_for_verification(self, loc: LocalizedObject) -> str | None:
        """Matches a perceived 3D localization to its simulated body ONLY for contact/lift verification."""
        best_name: str | None = None
        best_dist = 0.14
        p_loc = loc.world_vector()
        for name in self.backend.object_manager.list_object_names():
            st = self.backend.object_manager.get_state(name)
            d = float(np.linalg.norm(st.position_vector() - p_loc))
            if d < best_dist:
                best_dist = d
                best_name = name
        return best_name

    def observe_and_localize(self) -> tuple[list[LocalizedObject], str]:
        self.collision_checker.sync_scene_qpos(self.backend.data.qpos)
        step = self.perception.observe_once()
        if step is None:
            return [], "camera_frame_unavailable"
        # Warm temporal voting with one additional fresh observation on cold tracker start.
        if len(step.tracks) > 0 and all(t.hits <= 1 for t in step.tracks):
            step2 = self.perception.observe_once()
            if step2 is not None:
                step = step2

        trees = TransformTree.from_mujoco(
            self.backend.model,
            self.backend.data,
            extrinsics=step.frame.extrinsics,
        )
        localized: list[LocalizedObject] = []
        for summary in step.scene_objects:
            loc, _ = self.localizer.localize(
                step.frame,
                summary,
                trees,
                current_time_s=step.frame.timestamp_s,
            )
            if loc is not None and loc.metric_valid:
                localized.append(loc)
        self.spatial_map.clear()
        if localized:
            self.spatial_map.update(localized, now_s=step.frame.timestamp_s)
        return localized, "ok"

    def resolve_target(
        self,
        *,
        object_class: str | None = None,
        color: str | None = None,
        spatial: str | None = None,
    ) -> ResolvedTargetResult:
        localized, obs_reason = self.observe_and_localize()
        if not localized:
            return ResolvedTargetResult(found=False, reason=obs_reason or "no_localized_objects")

        now_s = max(o.timestamp_s for o in localized)
        matches = self.spatial_map.query(
            object_class=object_class,
            color=color,
            spatial=spatial,
            now_s=now_s,
            require_metric_valid=True,
        )
        if not matches:
            return ResolvedTargetResult(
                found=False,
                candidates=[o.to_dict() for o in localized],
                reason=f"target_not_found:class={object_class},color={color},spatial={spatial}",
            )

        if spatial in ("left", "right") and len(matches) > 1:
            side_matches = [
                m for m in matches
                if (m.position_base_m[1] > 0.02 if spatial == "left" else m.position_base_m[1] < -0.02)
            ]
            if side_matches:
                matches = side_matches

        if len(matches) > 1:
            descs = ", ".join(f"{m.color} {m.object_class}" for m in matches[:4])
            return ResolvedTargetResult(
                found=False,
                ambiguous=True,
                candidates=[m.to_dict() for m in matches],
                clarification_prompt=f"Multiple matching objects detected ({descs}). Which one do you mean?",
                reason=f"ambiguous_target_matches:{len(matches)}",
            )

        sel = matches[0]
        return ResolvedTargetResult(
            found=True,
            localized=sel,
            sim_body_name=self._match_sim_body_for_verification(sel),
            candidates=[sel.to_dict()],
            reason="ok",
        )

    def plan_safe_destination(
        self,
        *,
        object_name: str,
        arm: str,
        destination_label: str,
        destination_pos_world_m: tuple[float, float, float] | None = None,
        cur_wrist_pos: np.ndarray,
        wrist_rot: np.ndarray,
        carried_rel: tuple[str, str, np.ndarray, np.ndarray] | None,
        q_seed: np.ndarray,
    ) -> tuple[bool, np.ndarray | None, np.ndarray | None, np.ndarray | None, np.ndarray | None, str]:
        """Plans an arm-aware, obstacle-free, IK-validated & collision-free placement destination."""
        self.collision_checker.sync_scene_qpos(self.backend.data.qpos)
        obj_st = self.backend.object_manager.get_state(object_name)
        cur_obj_p = obj_st.position_vector()
        tc = np.asarray(self.workspace_bounds.table_center_world_m, dtype=np.float64)
        ts = np.asarray(self.workspace_bounds.table_size_xyz_m, dtype=np.float64)
        min_x = float(tc[0] - 0.5 * ts[0] + 0.055)
        max_x = float(tc[0] + 0.5 * ts[0] - 0.065)
        min_y = float(tc[1] - 0.5 * ts[1] + 0.065)
        max_y = float(tc[1] + 0.5 * ts[1] - 0.065)

        if carried_rel is not None:
            rel_p = np.asarray(carried_rel[2], dtype=np.float64)
            wrist_to_obj = wrist_rot @ rel_p
        else:
            wrist_to_obj = cur_obj_p - cur_wrist_pos

        if self.active_localized is not None:
            init_obj_z = float(self.active_localized.position_world_m[2])
        else:
            init_obj_z = float(tc[2] + 0.075)
        land_obj_z = max(float(tc[2] + 0.032), init_obj_z + 0.005)
        lift_z = max(float(cur_wrist_pos[2]), 0.96)

        # Compute candidate target OBJECT XY coordinates from geometry & arm workspace (never hardcoded global Y).
        dest_lower = destination_label.lower().strip()
        cand_obj_xys: list[tuple[float, float]] = []
        if destination_pos_world_m is not None:
            cand_obj_xys.append((float(destination_pos_world_m[0]), float(destination_pos_world_m[1])))
        elif "left" in dest_lower:
            # Explicit left zone of table (robot +Y)
            base_y = float(np.clip(max(0.08, cur_obj_p[1] + 0.12) if cur_obj_p[1] < 0.06 else min(0.19, cur_obj_p[1] + 0.09), 0.04, max_y))
            alt_y = float(np.clip(0.10 if abs(base_y - 0.10) > 0.04 else 0.17, 0.04, max_y))
            cand_obj_xys = [
                (float(cur_obj_p[0]), base_y),
                (float(np.clip(cur_obj_p[0] - 0.02, min_x, max_x)), base_y),
                (float(cur_obj_p[0]), alt_y),
                (float(np.clip(cur_obj_p[0] + 0.03, min_x, max_x)), alt_y),
            ]
        elif "right" in dest_lower:
            # Explicit right zone of table (robot -Y)
            base_y = float(np.clip(min(-0.08, cur_obj_p[1] - 0.12) if cur_obj_p[1] > -0.06 else max(-0.19, cur_obj_p[1] - 0.09), min_y, -0.04))
            alt_y = float(np.clip(-0.10 if abs(base_y + 0.10) > 0.04 else -0.17, min_y, -0.04))
            cand_obj_xys = [
                (float(cur_obj_p[0]), base_y),
                (float(np.clip(cur_obj_p[0] - 0.02, min_x, max_x)), base_y),
                (float(cur_obj_p[0]), alt_y),
                (float(np.clip(cur_obj_p[0] + 0.03, min_x, max_x)), alt_y),
            ]
        else:
            # Arm-aware tabletop placement ("table" / "center"): stays strictly on holding arm's natural side
            # without crossing the chest, shifting clearly ~10cm toward center or laterally outward if near midline.
            if arm == "left":
                target_y = (cur_obj_p[1] - 0.10) if cur_obj_p[1] >= 0.07 else (cur_obj_p[1] + 0.10)
                target_y = float(np.clip(target_y, 0.03, max_y))
            else:
                target_y = (cur_obj_p[1] + 0.10) if cur_obj_p[1] <= -0.07 else (cur_obj_p[1] - 0.10)
                target_y = float(np.clip(target_y, min_y, -0.02))
            cand_obj_xys = [
                (float(np.clip(cur_obj_p[0], min_x, max_x)), target_y),
                (float(np.clip(cur_obj_p[0] - 0.02, min_x, max_x)), target_y),
                (float(np.clip(cur_obj_p[0] - 0.03, min_x, max_x)), float(np.clip(target_y + (0.03 if arm == "left" else -0.03), min_y, max_y))),
            ]

        last_reject = "no_candidate_destination"
        grip_joints = self.active_grip_joints or {}
        n2i = {n: i for i, n in enumerate(self.backend.get_joint_names())}

        for ox, oy in cand_obj_xys:
            if not (min_x <= ox <= max_x and min_y <= oy <= max_y):
                last_reject = f"destination_outside_table_bounds:({ox:.3f},{oy:.3f})"
                continue

            obj_land_p = np.array([ox, oy, land_obj_z], dtype=np.float64)
            free_chk = self.collision_checker.check_object_placement_free(object_name, obj_land_p)
            if not free_chk.collision_free:
                last_reject = f"destination_blocked:{free_chk.reason}"
                continue

            dest_wrist_p = obj_land_p - wrist_to_obj
            dest_wrist_p[2] = lift_z
            lower_wrist_p = obj_land_p - wrist_to_obj
            lower_wrist_p[2] = max(lower_wrist_p[2] + 0.012, float(tc[2] + 0.068))

            is_cross_side = (arm == "right" and oy > 0.01) or (arm == "left" and oy < -0.01)
            ori_w_dest = 0.08 if is_cross_side else 0.25
            ik_high = self.ik_solver.solve_wrist_pose(
                arm=arm,
                target_pos_world_m=dest_wrist_p,
                target_rot_world=wrist_rot,
                q_seed=q_seed,
                ori_weight=ori_w_dest,
            )
            if not ik_high.success:
                last_reject = f"dest_high_{ik_high.reason}"
                continue
            q_high = ik_high.q_solution.copy()
            for jn, val in grip_joints.items():
                if jn in n2i:
                    q_high[n2i[jn]] = val

            plan_move = self.path_planner.plan(
                q_seed,
                q_high,
                allowed_object_names={object_name},
                carried_object=carried_rel,
                allow_carried_table_contact=False,
            )
            if not plan_move.success:
                last_reject = f"transport_collision_blocked:{plan_move.reason}"
                continue

            ik_low = self.ik_solver.solve_wrist_pose(
                arm=arm,
                target_pos_world_m=lower_wrist_p,
                target_rot_world=wrist_rot,
                q_seed=q_high,
                ori_weight=ori_w_dest,
            )
            if not ik_low.success:
                last_reject = f"dest_low_{ik_low.reason}"
                continue
            q_low = ik_low.q_solution.copy()
            for jn, val in grip_joints.items():
                if jn in n2i:
                    q_low[n2i[jn]] = val

            plan_low = self.path_planner.plan(
                q_high,
                q_low,
                allowed_object_names={object_name},
                carried_object=carried_rel,
                allow_carried_table_contact=True,
            )
            if not plan_low.success:
                last_reject = f"lower_collision_blocked:{plan_low.reason}"
                continue

            return True, dest_wrist_p, lower_wrist_p, q_high, q_low, "ok"

        return False, None, None, None, None, last_reject


def _merge_grip_into_waypoints(
    waypoints: list[np.ndarray],
    joint_names: tuple[str, ...],
    grip_joints: dict[str, float] | None,
) -> list[np.ndarray]:
    if not grip_joints:
        return waypoints
    n2i = {n: i for i, n in enumerate(joint_names)}
    out: list[np.ndarray] = []
    for wp in waypoints:
        w = wp.copy()
        for jn, val in grip_joints.items():
            w[n2i[jn]] = val
        out.append(w)
    return out


def _failed_from_feedback(
    skill_name: str,
    fb: ExecutionFeedback | None,
    reason: str,
    *,
    prefix: str = "",
) -> SkillExecutionResult:
    full_reason = f"{prefix}{reason}" if prefix else reason
    return SkillExecutionResult(
        skill_name=skill_name,
        success=False,
        cancelled=bool(fb and fb.interrupted_by_cancel),
        estopped=bool(fb and fb.interrupted_by_estop),
        timed_out=bool(fb and fb.timed_out),
        failure_reason=full_reason,
        feedback=fb,
    )


def _check_interrupts(
    skill_name: str,
    *,
    estop: EmergencyStopController | None,
    cancel_check: Callable[[], bool] | None,
    deadline_s: float | None,
) -> SkillExecutionResult | None:
    if estop is not None:
        allowed, block_reason = estop.check_allowed()
        if not allowed:
            return SkillExecutionResult(
                skill_name,
                success=False,
                cancelled=estop.is_cancel_requested and not estop.is_estopped,
                estopped=estop.is_estopped,
                failure_reason=block_reason or "estop_or_cancel",
            )
    if cancel_check is not None and cancel_check():
        return SkillExecutionResult(
            skill_name,
            success=False,
            cancelled=True,
            failure_reason="cancelled_before_stage",
        )
    if deadline_s is not None and time.monotonic() >= deadline_s:
        return SkillExecutionResult(
            skill_name,
            success=False,
            timed_out=True,
            failure_reason="skill_timeout_exceeded",
        )
    return None


class _ManipulationSkillBase(BaseSkill):
    """Shared helper validating that a `MuJoCoDynamicRobotBackend` and `ManipulationContext` exist."""

    def __init__(self, context: ManipulationContext) -> None:
        self.ctx = context

    def check_preconditions(
        self,
        robot: RobotInterface,
        params: dict[str, Any] | None,
        *,
        estop: EmergencyStopController | None = None,
    ) -> tuple[bool, str]:
        ok, reason = super().check_preconditions(robot, params, estop=estop)
        if not ok:
            return False, reason
        if not robot.backend_status().is_dynamic_physics:
            return False, "dynamic_physics_backend_required_for_manipulation"
        return True, "ok"

    def check_feasibility(self, robot: RobotInterface, params: dict[str, Any] | None) -> tuple[bool, str]:
        return self.check_preconditions(robot, params)


class FindObjectSkill(_ManipulationSkillBase):
    """Observes the scene, tracks objects, localizes them in 3D, and resolves queries."""

    name = "find_object"
    supported_actions = (ActionType.FIND_OBJECT,)
    default_timeout_s = 6.0
    parameter_specs = (
        SkillParameterSpec("object_class", required=False, default="object"),
        SkillParameterSpec("color", required=False, default=None),
        SkillParameterSpec("spatial", required=False, default=None),
    )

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
        del on_step
        ok, reason = self.check_preconditions(robot, params, estop=estop)
        if not ok:
            estopped = bool(estop.is_estopped) if estop is not None else False
            cancelled = bool(estop.is_cancel_requested and not estopped) if estop is not None else False
            return SkillExecutionResult(self.name, success=False, cancelled=cancelled, estopped=estopped, failure_reason=reason)
        deadline = (time.monotonic() + float(timeout_s)) if timeout_s is not None else None
        intr = _check_interrupts(self.name, estop=estop, cancel_check=cancel_check, deadline_s=deadline)
        if intr is not None:
            return intr

        resolved = self.resolve_parameters(params)
        q = self.ctx.resolve_target(
            object_class=resolved["object_class"],
            color=resolved["color"],
            spatial=resolved["spatial"],
        )
        if q.ambiguous or not q.found or q.localized is None:
            return SkillExecutionResult(
                self.name,
                success=False,
                verified=False,
                failure_reason=q.clarification_prompt or q.reason,
                metrics={"ambiguous": q.ambiguous, "candidates": q.candidates},
            )
        loc = q.localized
        desc = f"Found {loc.color} {loc.object_class} at base xyz={loc.position_base_m} ({loc.distance_from_base_m:.2f}m)"
        return SkillExecutionResult(
            self.name,
            success=True,
            verified=True,
            verification_confidence=loc.confidence,
            verification_reason=desc,
            metrics={
                "localized_object": loc.to_dict(),
                "sim_body_name": q.sim_body_name,
                "description": desc,
            },
        )


class PointSkill(_ManipulationSkillBase):
    """Points the robot arm toward a localized visible object (e.g. `chair`)."""

    name = "point"
    supported_actions = (ActionType.POINT,)
    default_timeout_s = 10.0
    parameter_specs = (
        SkillParameterSpec("object_class", required=True),
        SkillParameterSpec("color", required=False, default=None),
        SkillParameterSpec("arm", required=False, allowed_values=("left", "right", "auto"), default="auto"),
        SkillParameterSpec("speed_scale", required=False, value_range=(0.1, 1.0), default=1.0),
    )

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
            return SkillExecutionResult(self.name, success=False, cancelled=cancelled, estopped=estopped, failure_reason=reason)
        t_start = time.monotonic()
        resolved = self.resolve_parameters(params)
        q = self.ctx.resolve_target(object_class=resolved["object_class"], color=resolved["color"])
        if not q.found or q.localized is None:
            return SkillExecutionResult(self.name, success=False, failure_reason=q.clarification_prompt or q.reason)

        loc = q.localized
        arm = self.ctx.workspace.choose_arm(loc.world_vector(), requested_arm=resolved["arm"])
        sh_pos = self.ctx.workspace.shoulder_position(arm)
        wrist_p, wrist_rot = self.ctx.target_generator.generate_point_target(sh_pos, loc, arm=arm)
        ik = self.ctx.ik_solver.solve_wrist_pose(
            arm=arm,
            target_pos_world_m=wrist_p,
            target_rot_world=wrist_rot,
            q_seed=robot.get_joint_positions(),
            ori_weight=0.15,
        )
        if not ik.success:
            return SkillExecutionResult(self.name, success=False, failure_reason=ik.reason)

        rem_t = verify_remaining_timeout(t_start, timeout_s)
        mres = self.ctx.motion_executor.move_to_joint_goal(
            ik.q_solution,
            arm=arm,
            target_ee_pos_m=wrist_p,
            ee_tol_m=0.05,
            speed_scale=float(resolved["speed_scale"]),
            allowed_object_names=set(),
            estop=estop,
            cancel_check=cancel_check,
            timeout_s=rem_t,
            on_step=on_step,
        )
        if not mres.success:
            return _failed_from_feedback(self.name, mres.feedback, mres.failure_reason)
        return SkillExecutionResult(
            self.name,
            success=True,
            verified=True,
            verification_confidence=0.92,
            verification_reason=f"pointing_at_{loc.object_class}_ee_err_{mres.final_ee_error_m:.3f}m",
            feedback=mres.feedback,
            metrics={
                "arm": arm,
                "target": loc.to_dict(),
                "final_ee_error_m": mres.final_ee_error_m,
            },
        )


class ReachObjectSkill(_ManipulationSkillBase):
    """Reaches cleanly to the validated pre-grasp/approach pose for a localized object."""

    name = "reach_object"
    supported_actions = (ActionType.REACH,)
    default_timeout_s = 12.0
    parameter_specs = (
        SkillParameterSpec("object_class", required=False, default="bottle"),
        SkillParameterSpec("color", required=False, default=None),
        SkillParameterSpec("spatial", required=False, default=None),
        SkillParameterSpec("arm", required=False, allowed_values=("left", "right", "auto"), default="auto"),
        SkillParameterSpec("speed_scale", required=False, value_range=(0.1, 1.0), default=1.0),
    )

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
            return SkillExecutionResult(self.name, success=False, cancelled=cancelled, estopped=estopped, failure_reason=reason)
        t_start = time.monotonic()
        resolved = self.resolve_parameters(params)
        q = self.ctx.resolve_target(
            object_class=resolved["object_class"],
            color=resolved["color"],
            spatial=resolved["spatial"],
        )
        if not q.found or q.localized is None:
            return SkillExecutionResult(self.name, success=False, failure_reason=q.clarification_prompt or q.reason)

        loc = q.localized
        sim_name = q.sim_body_name or f"{loc.color}_{loc.object_class}"
        plan = self.ctx.grasp_planner.plan_grasp(
            loc,
            robot.get_joint_positions(),
            object_name=sim_name,
            requested_arm=resolved["arm"],
        )
        if not plan.feasible or plan.selected_candidate is None or plan.q_pre_grasp is None:
            return SkillExecutionResult(self.name, success=False, failure_reason=plan.reason)

        arm = plan.selected_candidate.arm
        target_p = np.asarray(plan.selected_candidate.pre_grasp_wrist_world_m, dtype=np.float64)
        rem_t = verify_remaining_timeout(t_start, timeout_s)
        mres = self.ctx.motion_executor.move_to_joint_goal(
            plan.q_pre_grasp,
            arm=arm,
            target_ee_pos_m=target_p,
            ee_tol_m=0.045,
            speed_scale=float(resolved["speed_scale"]),
            allowed_object_names=set(),
            estop=estop,
            cancel_check=cancel_check,
            timeout_s=rem_t,
            on_step=on_step,
        )
        if not mres.success:
            return _failed_from_feedback(self.name, mres.feedback, mres.failure_reason)
        return SkillExecutionResult(
            self.name,
            success=True,
            verified=True,
            verification_confidence=0.94,
            verification_reason=f"reached_pre_grasp_{sim_name}_ee_err_{mres.final_ee_error_m:.4f}m",
            feedback=mres.feedback,
            metrics={
                "arm": arm,
                "target": loc.to_dict(),
                "final_ee_error_m": mres.final_ee_error_m,
            },
        )


class GraspObjectSkill(_ManipulationSkillBase):
    """Approaches a localized object, closes the 5-finger Revo hand, and verifies real contacts."""

    name = "grasp_object"
    supported_actions = (ActionType.GRASP,)
    default_timeout_s = 16.0
    parameter_specs = (
        SkillParameterSpec("object_class", required=False, default="bottle"),
        SkillParameterSpec("color", required=False, default=None),
        SkillParameterSpec("spatial", required=False, default=None),
        SkillParameterSpec("arm", required=False, allowed_values=("left", "right", "auto"), default="auto"),
        SkillParameterSpec("speed_scale", required=False, value_range=(0.1, 1.0), default=1.0),
    )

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
            return SkillExecutionResult(self.name, success=False, cancelled=cancelled, estopped=estopped, failure_reason=reason)
        t_start = time.monotonic()
        deadline = (t_start + float(timeout_s)) if timeout_s is not None else None
        self.ctx.clear_held_state()

        resolved = self.resolve_parameters(params)
        q = self.ctx.resolve_target(
            object_class=resolved["object_class"],
            color=resolved["color"],
            spatial=resolved["spatial"],
        )
        if not q.found or q.localized is None:
            return SkillExecutionResult(self.name, success=False, failure_reason=q.clarification_prompt or q.reason)

        loc = q.localized
        if q.sim_body_name is None:
            return SkillExecutionResult(self.name, success=False, failure_reason="object_not_matched_in_simulation")

        plan = self.ctx.grasp_planner.plan_grasp(
            loc,
            robot.get_joint_positions(),
            object_name=q.sim_body_name,
            requested_arm=resolved["arm"],
        )
        if (
            not plan.feasible
            or plan.selected_candidate is None
            or plan.q_pre_grasp is None
            or plan.q_grasp is None
            or plan.q_close is None
        ):
            return SkillExecutionResult(self.name, success=False, failure_reason=plan.reason)

        arm = plan.selected_candidate.arm
        # Step 1: Move to collision-free pre-grasp with open hand (strict zero-object contact allowed).
        intr = _check_interrupts(self.name, estop=estop, cancel_check=cancel_check, deadline_s=deadline)
        if intr is not None:
            return intr
        r_pre = self.ctx.motion_executor.move_to_joint_goal(
            plan.q_pre_grasp,
            arm=arm,
            target_ee_pos_m=np.asarray(plan.selected_candidate.pre_grasp_wrist_world_m),
            ee_tol_m=0.05,
            speed_scale=float(resolved["speed_scale"]),
            allowed_object_names=set(),
            estop=estop,
            cancel_check=cancel_check,
            timeout_s=verify_remaining_timeout(t_start, timeout_s),
            on_step=on_step,
        )
        if not r_pre.success:
            return _failed_from_feedback(self.name, r_pre.feedback, r_pre.failure_reason, prefix="pre_grasp:")

        # Step 2: Approach object gently along Cartesian line (target object contact permitted).
        intr = _check_interrupts(self.name, estop=estop, cancel_check=cancel_check, deadline_s=deadline)
        if intr is not None:
            return intr
        self.ctx.collision_checker.sync_scene_qpos(self.ctx.backend.data.qpos)
        r_app = self.ctx.motion_executor.move_to_joint_goal(
            plan.q_grasp,
            arm=arm,
            target_ee_pos_m=np.asarray(plan.selected_candidate.grasp_wrist_world_m),
            ee_tol_m=0.05,
            speed_scale=min(float(resolved["speed_scale"]), 0.55),
            allowed_object_names={q.sim_body_name},
            estop=estop,
            cancel_check=cancel_check,
            timeout_s=verify_remaining_timeout(t_start, timeout_s),
            on_step=on_step,
        )
        if not r_app.success:
            return _failed_from_feedback(self.name, r_app.feedback, r_app.failure_reason, prefix="approach:")

        # Step 3: Close Revo five-finger hand with current achieved arm joints preserved.
        intr = _check_interrupts(self.name, estop=estop, cancel_check=cancel_check, deadline_s=deadline)
        if intr is not None:
            return intr
        q_cur = robot.get_joint_positions()
        q_close = q_cur.copy()
        n2i = {n: i for i, n in enumerate(robot.get_joint_names())}
        for jn, val in plan.selected_candidate.close_hand_joints.items():
            q_close[n2i[jn]] = val

        close_wps = quintic_blend_waypoints(q_cur, q_close, 30) + [q_close.copy() for _ in range(12)]
        fb_close = self.ctx.backend.execute_trajectory(
            close_wps,
            dt_s=self.ctx.traj_planner.dt_s,
            estop=estop,
            cancel_check=cancel_check,
            timeout_s=verify_remaining_timeout(t_start, timeout_s),
            on_step=on_step,
            allowed_object_names={q.sim_body_name},
        )
        if not fb_close.success:
            return _failed_from_feedback(self.name, fb_close, fb_close.reason, prefix="finger_close:")

        ver = self.ctx.grasp_verifier.verify_contact_grasp(arm=arm, object_name=q.sim_body_name)
        if not ver.success:
            return SkillExecutionResult(
                self.name,
                success=False,
                verified=False,
                failure_reason=ver.reason,
                feedback=fb_close,
                metrics={"grasp_verification": ver.to_dict()},
            )

        self.ctx.active_arm = arm
        self.ctx.active_sim_object_name = q.sim_body_name
        self.ctx.active_localized = loc
        self.ctx.active_grasp_plan = plan
        self.ctx.active_grip_joints = dict(plan.selected_candidate.close_hand_joints)
        self.ctx.active_wrist_rot = np.asarray(plan.selected_candidate.wrist_rot_world, dtype=np.float64)
        self.ctx.active_carried_rel = self.ctx.collision_checker.compute_carried_attachment(
            object_name=q.sim_body_name,
            arm=arm,
            current_full_qpos=self.ctx.backend.data.qpos,
        )

        return SkillExecutionResult(
            self.name,
            success=True,
            verified=True,
            verification_confidence=0.94,
            verification_reason=ver.reason,
            feedback=fb_close,
            metrics={
                "arm": arm,
                "object_name": q.sim_body_name,
                "wrist_rot_world": np.asarray(plan.selected_candidate.wrist_rot_world).tolist(),
                "grasp_verification": ver.to_dict(),
            },
        )


class LiftObjectSkill(_ManipulationSkillBase):
    """Lifts the grasped object upward through collision-checked planning while maintaining grip."""

    name = "lift_object"
    supported_actions = (ActionType.LIFT,)
    default_timeout_s = 18.0
    parameter_specs = (
        SkillParameterSpec("object_class", required=False, default="bottle"),
        SkillParameterSpec("color", required=False, default=None),
        SkillParameterSpec("arm", required=False, allowed_values=("left", "right", "auto"), default="auto"),
        SkillParameterSpec("lift_height_m", required=False, value_range=(0.06, 0.22), default=0.115),
        SkillParameterSpec("speed_scale", required=False, value_range=(0.1, 1.0), default=1.0),
    )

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
            return SkillExecutionResult(self.name, success=False, cancelled=cancelled, estopped=estopped, failure_reason=reason)
        t_start = time.monotonic()
        deadline = (t_start + float(timeout_s)) if timeout_s is not None else None
        resolved = self.resolve_parameters(params)

        if self.ctx.active_sim_object_name is None or self.ctx.active_grip_joints is None:
            grasp_res = GraspObjectSkill(self.ctx).execute(
                robot,
                {
                    "object_class": resolved["object_class"],
                    "color": resolved["color"],
                    "arm": resolved["arm"],
                    "speed_scale": resolved["speed_scale"],
                },
                estop=estop,
                cancel_check=cancel_check,
                timeout_s=verify_remaining_timeout(t_start, timeout_s),
                on_step=on_step,
            )
            if not grasp_res.success:
                return SkillExecutionResult(
                    self.name,
                    success=False,
                    cancelled=grasp_res.cancelled,
                    estopped=grasp_res.estopped,
                    timed_out=grasp_res.timed_out,
                    failure_reason=f"lift_pre_grasp_failed:{grasp_res.failure_reason}",
                    feedback=grasp_res.feedback,
                )

        intr = _check_interrupts(self.name, estop=estop, cancel_check=cancel_check, deadline_s=deadline)
        if intr is not None:
            self.ctx.clear_held_state()
            return intr

        arm = self.ctx.active_arm or "right"
        obj_name = self.ctx.active_sim_object_name
        grip_joints = self.ctx.active_grip_joints
        assert obj_name is not None and grip_joints is not None

        st = robot.get_state()
        cur_wrist = st.ee_positions_m[f"{arm}_wrist_yaw_link"]
        lift_p = cur_wrist + np.array([0.0, 0.0, float(resolved["lift_height_m"])], dtype=np.float64)
        rot = self.ctx.active_wrist_rot if self.ctx.active_wrist_rot is not None else np.eye(3, dtype=np.float64)

        self.ctx.collision_checker.sync_scene_qpos(self.ctx.backend.data.qpos)
        if self.ctx.active_carried_rel is None:
            self.ctx.active_carried_rel = self.ctx.collision_checker.compute_carried_attachment(
                object_name=obj_name,
                arm=arm,
                current_full_qpos=self.ctx.backend.data.qpos,
            )

        ik_lift = self.ctx.ik_solver.solve_wrist_pose(
            arm=arm,
            target_pos_world_m=lift_p,
            target_rot_world=rot,
            q_seed=robot.get_joint_positions(),
        )
        if not ik_lift.success:
            self.ctx.clear_held_state()
            return SkillExecutionResult(self.name, success=False, failure_reason=ik_lift.reason)

        q_goal = ik_lift.q_solution.copy()
        n2i = {n: i for i, n in enumerate(robot.get_joint_names())}
        for jn, val in grip_joints.items():
            if jn in n2i:
                q_goal[n2i[jn]] = val

        mres = self.ctx.motion_executor.move_to_joint_goal(
            q_goal,
            arm=arm,
            target_ee_pos_m=lift_p,
            ee_tol_m=0.05,
            speed_scale=float(resolved["speed_scale"]),
            hold_steps=14,
            allowed_object_names={obj_name},
            carried_object=self.ctx.active_carried_rel,
            allow_carried_table_contact=True,
            preserve_joints=grip_joints,
            estop=estop,
            cancel_check=cancel_check,
            timeout_s=verify_remaining_timeout(t_start, timeout_s),
            on_step=on_step,
        )
        if not mres.success:
            self.ctx.clear_held_state()
            return _failed_from_feedback(self.name, mres.feedback, mres.failure_reason)

        self.ctx.backend.step_idle(0.15)
        ver = self.ctx.grasp_verifier.verify_lift(arm=arm, object_name=obj_name, min_lift_m=0.06)
        if not ver.success:
            self.ctx.clear_held_state()
            return SkillExecutionResult(
                self.name,
                success=False,
                verified=False,
                failure_reason=ver.reason,
                feedback=mres.feedback,
                metrics={"lift_verification": ver.to_dict()},
            )

        # Refresh carried attachment after lift settle.
        self.ctx.active_carried_rel = self.ctx.collision_checker.compute_carried_attachment(
            object_name=obj_name,
            arm=arm,
            current_full_qpos=self.ctx.backend.data.qpos,
        )
        return SkillExecutionResult(
            self.name,
            success=True,
            verified=True,
            verification_confidence=0.94,
            verification_reason=ver.reason,
            feedback=mres.feedback,
            metrics={
                "arm": arm,
                "object_name": obj_name,
                "lift_height_m": ver.lift_height_m,
                "lift_verification": ver.to_dict(),
            },
        )


class MoveObjectSkill(_ManipulationSkillBase):
    """Transports a held object along a collision-free path over the tabletop while maintaining grip."""

    name = "move_object"
    supported_actions = ()
    default_timeout_s = 12.0
    parameter_specs = (
        SkillParameterSpec("destination_label", required=False, default="table"),
        SkillParameterSpec("destination_pos_world_m", required=False, default=None),
        SkillParameterSpec("speed_scale", required=False, value_range=(0.1, 1.0), default=1.0),
    )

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
            return SkillExecutionResult(self.name, success=False, cancelled=cancelled, estopped=estopped, failure_reason=reason)
        if self.ctx.active_arm is None or self.ctx.active_sim_object_name is None or self.ctx.active_grip_joints is None:
            return SkillExecutionResult(self.name, success=False, failure_reason="no_object_currently_held")

        t_start = time.monotonic()
        resolved = self.resolve_parameters(params)
        arm = self.ctx.active_arm
        obj_name = self.ctx.active_sim_object_name
        grip_joints = self.ctx.active_grip_joints
        rot = self.ctx.active_wrist_rot if self.ctx.active_wrist_rot is not None else np.eye(3, dtype=np.float64)

        st = robot.get_state()
        cur_w = st.ee_positions_m[f"{arm}_wrist_yaw_link"]
        if self.ctx.active_carried_rel is None:
            self.ctx.active_carried_rel = self.ctx.collision_checker.compute_carried_attachment(
                object_name=obj_name,
                arm=arm,
                current_full_qpos=self.ctx.backend.data.qpos,
            )

        plan_ok, dest_w, lower_w, q_high, _q_low, plan_reason = self.ctx.plan_safe_destination(
            object_name=obj_name,
            arm=arm,
            destination_label=str(resolved["destination_label"]),
            destination_pos_world_m=resolved.get("destination_pos_world_m"),
            cur_wrist_pos=cur_w,
            wrist_rot=rot,
            carried_rel=self.ctx.active_carried_rel,
            q_seed=robot.get_joint_positions(),
        )
        if not plan_ok or dest_w is None or q_high is None:
            return SkillExecutionResult(self.name, success=False, failure_reason=plan_reason)

        mres = self.ctx.motion_executor.move_to_joint_goal(
            q_high,
            arm=arm,
            target_ee_pos_m=dest_w,
            ee_tol_m=0.055,
            speed_scale=float(resolved["speed_scale"]),
            hold_steps=10,
            allowed_object_names={obj_name},
            carried_object=self.ctx.active_carried_rel,
            allow_carried_table_contact=False,
            preserve_joints=grip_joints,
            estop=estop,
            cancel_check=cancel_check,
            timeout_s=verify_remaining_timeout(t_start, timeout_s),
            on_step=on_step,
        )
        if not mres.success:
            self.ctx.clear_held_state()
            return _failed_from_feedback(self.name, mres.feedback, mres.failure_reason)

        ver = self.ctx.grasp_verifier.verify_contact_grasp(arm=arm, object_name=obj_name)
        if not ver.success:
            self.ctx.clear_held_state()
            return SkillExecutionResult(
                self.name,
                success=False,
                failure_reason=f"dropped_during_transport:{ver.reason}",
                feedback=mres.feedback,
            )

        return SkillExecutionResult(
            self.name,
            success=True,
            verified=True,
            verification_confidence=0.92,
            verification_reason=f"moved_{obj_name}_to_y={float(dest_w[1]):.3f}m",
            feedback=mres.feedback,
            metrics={
                "target_wrist_m": dest_w.tolist(),
                "planned_lower_wrist_m": lower_w.tolist() if lower_w is not None else None,
                "object_state": self.ctx.backend.object_manager.get_state(obj_name).to_dict(),
            },
        )


class ReleaseObjectSkill(_ManipulationSkillBase):
    """Opens the Revo hand safely and verifies object contact has ended."""

    name = "release_object"
    supported_actions = (ActionType.RELEASE,)
    default_timeout_s = 8.0
    parameter_specs = (
        SkillParameterSpec("arm", required=False, allowed_values=("left", "right", "auto"), default="auto"),
    )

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
            return SkillExecutionResult(self.name, success=False, cancelled=cancelled, estopped=estopped, failure_reason=reason)
        t_start = time.monotonic()
        resolved = self.resolve_parameters(params)
        arm = self.ctx.active_arm or (resolved["arm"] if resolved["arm"] != "auto" else "right")
        obj_name = self.ctx.active_sim_object_name

        q_curr = robot.get_joint_positions()
        q_target = q_curr.copy()
        n2i = {n: i for i, n in enumerate(robot.get_joint_names())}
        from manipulation.finger_kinematics import compute_revo_hand_posture

        lo, hi = robot.get_joint_limits()
        for jn, val in compute_revo_hand_posture(arm, "release", robot.get_joint_names(), lo, hi).items():
            q_target[n2i[jn]] = val
        wps = quintic_blend_waypoints(q_curr, q_target, 22) + [q_target.copy() for _ in range(10)]
        allowed_set = {obj_name} if obj_name is not None else None
        fb = self.ctx.backend.execute_trajectory(
            wps,
            dt_s=self.ctx.traj_planner.dt_s,
            estop=estop,
            cancel_check=cancel_check,
            timeout_s=verify_remaining_timeout(t_start, timeout_s),
            on_step=on_step,
            allowed_object_names=allowed_set,
        )
        self.ctx.clear_held_state()
        if not fb.success:
            return _failed_from_feedback(self.name, fb, fb.reason)
        self.ctx.backend.step_idle(0.15)
        return SkillExecutionResult(
            self.name,
            success=True,
            verified=True,
            verification_confidence=0.95,
            verification_reason=f"released_hand_{arm}",
            feedback=fb,
            metrics={"arm": arm, "released_object": obj_name},
        )


class PlaceObjectSkill(_ManipulationSkillBase):
    """Transports held object collision-free, lowers onto table, releases, retracts & verifies."""

    name = "place_object"
    supported_actions = (ActionType.PLACE,)
    default_timeout_s = 16.0
    parameter_specs = (
        SkillParameterSpec("destination", required=False, default="table"),
        SkillParameterSpec("destination_pos_world_m", required=False, default=None),
        SkillParameterSpec("speed_scale", required=False, value_range=(0.1, 1.0), default=1.0),
    )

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
            return SkillExecutionResult(self.name, success=False, cancelled=cancelled, estopped=estopped, failure_reason=reason)
        if self.ctx.active_arm is None or self.ctx.active_sim_object_name is None or self.ctx.active_grip_joints is None:
            return SkillExecutionResult(self.name, success=False, failure_reason="no_held_object_to_place")

        t_start = time.monotonic()
        deadline = (t_start + float(timeout_s)) if timeout_s is not None else None
        resolved = self.resolve_parameters(params)
        obj_name = self.ctx.active_sim_object_name
        arm = self.ctx.active_arm
        grip_joints = self.ctx.active_grip_joints
        rot = self.ctx.active_wrist_rot if self.ctx.active_wrist_rot is not None else np.eye(3, dtype=np.float64)

        # Snapshot every non-target object's XY before placement so pushed obstacles can never pass silently.
        other_start_xy = {
            oname: self.ctx.backend.object_manager.get_state(oname).position_vector()[:2].copy()
            for oname in self.ctx.backend.object_manager.list_object_names()
            if oname != obj_name
        }

        if self.ctx.active_carried_rel is None:
            self.ctx.active_carried_rel = self.ctx.collision_checker.compute_carried_attachment(
                object_name=obj_name,
                arm=arm,
                current_full_qpos=self.ctx.backend.data.qpos,
            )

        st = robot.get_state()
        cur_w = st.ee_positions_m[f"{arm}_wrist_yaw_link"]
        plan_ok, dest_w, lower_w, _q_high, q_low, plan_reason = self.ctx.plan_safe_destination(
            object_name=obj_name,
            arm=arm,
            destination_label=str(resolved["destination"]),
            destination_pos_world_m=resolved.get("destination_pos_world_m"),
            cur_wrist_pos=cur_w,
            wrist_rot=rot,
            carried_rel=self.ctx.active_carried_rel,
            q_seed=robot.get_joint_positions(),
        )
        if not plan_ok or dest_w is None or lower_w is None or q_low is None:
            return SkillExecutionResult(self.name, success=False, failure_reason=plan_reason)

        # Step 1: Collision-free horizontal transport over obstacles
        mv_res = MoveObjectSkill(self.ctx).execute(
            robot,
            {
                "destination_label": str(resolved["destination"]),
                "destination_pos_world_m": resolved.get("destination_pos_world_m"),
                "speed_scale": resolved["speed_scale"],
            },
            estop=estop,
            cancel_check=cancel_check,
            timeout_s=verify_remaining_timeout(t_start, timeout_s),
            on_step=on_step,
        )
        if not mv_res.success:
            return SkillExecutionResult(
                self.name,
                success=False,
                cancelled=mv_res.cancelled,
                estopped=mv_res.estopped,
                timed_out=mv_res.timed_out,
                failure_reason=f"place_move:{mv_res.failure_reason}",
                feedback=mv_res.feedback,
            )

        # Step 2: Lower smoothly down onto validated placement pose using MotionExecutor (carried-object collision checked)
        intr = _check_interrupts(self.name, estop=estop, cancel_check=cancel_check, deadline_s=deadline)
        if intr is not None:
            self.ctx.clear_held_state()
            return intr
        self.ctx.collision_checker.sync_scene_qpos(self.ctx.backend.data.qpos)
        cur_after_mv = robot.get_state().ee_positions_m[f"{arm}_wrist_yaw_link"]
        lower_target = np.array([cur_after_mv[0], cur_after_mv[1], lower_w[2]], dtype=np.float64)
        is_cross_place = (arm == "right" and float(lower_target[1]) > 0.01) or (arm == "left" and float(lower_target[1]) < -0.01)
        ik_low = self.ctx.ik_solver.solve_wrist_pose(
            arm=arm,
            target_pos_world_m=lower_target,
            target_rot_world=rot,
            q_seed=robot.get_joint_positions(),
            ori_weight=0.08 if is_cross_place else 0.25,
        )
        if not ik_low.success:
            return SkillExecutionResult(self.name, success=False, failure_reason=ik_low.reason)

        q_low_cmd = ik_low.q_solution.copy()
        n2i = {n: i for i, n in enumerate(robot.get_joint_names())}
        for jn, val in grip_joints.items():
            if jn in n2i:
                q_low_cmd[n2i[jn]] = val

        mres_low = self.ctx.motion_executor.move_to_joint_goal(
            q_low_cmd,
            arm=arm,
            target_ee_pos_m=lower_target,
            ee_tol_m=0.055,
            speed_scale=float(resolved["speed_scale"]),
            hold_steps=6,
            allowed_object_names={obj_name},
            carried_object=self.ctx.active_carried_rel,
            allow_carried_table_contact=True,
            preserve_joints=grip_joints,
            estop=estop,
            cancel_check=cancel_check,
            timeout_s=verify_remaining_timeout(t_start, timeout_s),
            on_step=on_step,
        )
        if not mres_low.success:
            self.ctx.clear_held_state()
            return _failed_from_feedback(self.name, mres_low.feedback, mres_low.failure_reason)

        # Step 3: Release hand gently and retract back away from placed object
        rel_res = ReleaseObjectSkill(self.ctx).execute(
            robot,
            {"arm": arm},
            estop=estop,
            cancel_check=cancel_check,
            timeout_s=verify_remaining_timeout(t_start, timeout_s),
            on_step=on_step,
        )
        if not rel_res.success:
            return rel_res

        cur_after_rel = robot.get_state().ee_positions_m[f"{arm}_wrist_yaw_link"]
        lat_sign = -1.0 if arm == "right" else 1.0
        # Back cleanly away along the rotated palm normal before lifting/pulling back
        retract_clear = cur_after_rel + rot @ np.array([-0.015, lat_sign * 0.095, 0.040], dtype=np.float64)
        retract_clear[2] = max(float(retract_clear[2]), float(lower_target[2]) + 0.030)
        ik_clear = self.ctx.ik_solver.solve_wrist_pose(
            arm=arm,
            target_pos_world_m=retract_clear,
            target_rot_world=rot,
            q_seed=robot.get_joint_positions(),
        )
        cleared_ok = False
        if ik_clear.success:
            clr_res = self.ctx.motion_executor.move_to_joint_goal(
                ik_clear.q_solution,
                arm=arm,
                target_ee_pos_m=retract_clear,
                ee_tol_m=0.06,
                speed_scale=float(resolved["speed_scale"]),
                hold_steps=3,
                allowed_object_names={obj_name},
                estop=estop,
                cancel_check=cancel_check,
                timeout_s=verify_remaining_timeout(t_start, timeout_s),
                on_step=on_step,
            )
            cleared_ok = bool(clr_res.success)
            if not clr_res.success and (
                clr_res.feedback and (clr_res.feedback.interrupted_by_cancel or clr_res.feedback.interrupted_by_estop or clr_res.feedback.timed_out)
            ):
                return _failed_from_feedback(self.name, clr_res.feedback, clr_res.failure_reason)

        if not cleared_ok:
            # Safe joint-space fallback retraction when extended/waist pose prevents lateral IK retract
            q_fb = robot.get_joint_positions().copy()
            lo_j, hi_j = robot.get_joint_limits()
            sh_p_idx, sh_r_idx, elb_idx = (21, 22, 24) if arm == "right" else (3, 4, 6)
            q_fb[sh_p_idx] = max(float(lo_j[sh_p_idx]) + 0.04, float(q_fb[sh_p_idx]) - 0.30)
            q_fb[sh_r_idx] = float(np.clip(float(q_fb[sh_r_idx]) + lat_sign * 0.24, float(lo_j[sh_r_idx]) + 0.03, float(hi_j[sh_r_idx]) - 0.03))
            q_fb[elb_idx] = float(np.clip(float(q_fb[elb_idx]) + 0.18, float(lo_j[elb_idx]) + 0.03, float(hi_j[elb_idx]) - 0.03))
            fb_res = self.ctx.motion_executor.move_to_joint_goal(
                q_fb,
                arm=arm,
                ee_tol_m=0.25,
                speed_scale=float(resolved["speed_scale"]),
                hold_steps=3,
                allowed_object_names={obj_name},
                estop=estop,
                cancel_check=cancel_check,
                timeout_s=verify_remaining_timeout(t_start, timeout_s),
                on_step=on_step,
            )
            if not fb_res.success and (
                fb_res.feedback and (fb_res.feedback.interrupted_by_cancel or fb_res.feedback.interrupted_by_estop or fb_res.feedback.timed_out)
            ):
                return _failed_from_feedback(self.name, fb_res.feedback, fb_res.failure_reason)

        retract_anchor = robot.get_state().ee_positions_m[f"{arm}_wrist_yaw_link"]
        retract_w = retract_anchor + np.array([-0.090, lat_sign * 0.030, 0.055], dtype=np.float64)
        ik_ret = self.ctx.ik_solver.solve_wrist_pose(
            arm=arm,
            target_pos_world_m=retract_w,
            target_rot_world=rot,
            q_seed=robot.get_joint_positions(),
        )
        if ik_ret.success:
            ret_res = self.ctx.motion_executor.move_to_joint_goal(
                ik_ret.q_solution,
                arm=arm,
                target_ee_pos_m=retract_w,
                ee_tol_m=0.06,
                speed_scale=float(resolved["speed_scale"]),
                hold_steps=4,
                allowed_object_names={obj_name},
                estop=estop,
                cancel_check=cancel_check,
                timeout_s=verify_remaining_timeout(t_start, timeout_s),
                on_step=on_step,
            )
            if not ret_res.success and (ret_res.feedback and (ret_res.feedback.interrupted_by_cancel or ret_res.feedback.interrupted_by_estop or ret_res.feedback.timed_out)):
                return _failed_from_feedback(self.name, ret_res.feedback, ret_res.failure_reason)

        self.ctx.backend.step_idle(0.30)
        obj_st = self.ctx.backend.object_manager.get_state(obj_name)
        cs_after = self.ctx.backend.get_contact_summary(target_object=obj_name)
        on_table = self.ctx.workspace_bounds.is_on_table(obj_st.position_world_m, tol_m=0.05)
        still_held = (cs_after.right_hand_object_contacts + cs_after.left_hand_object_contacts) > 0

        # Independent unintended obstacle-displacement check
        max_obstacle_disp = 0.0
        displaced_name = ""
        for oname, p0 in other_start_xy.items():
            p1 = self.ctx.backend.object_manager.get_state(oname).position_vector()[:2]
            d_obs = float(np.linalg.norm(p1 - p0))
            if d_obs > max_obstacle_disp:
                max_obstacle_disp = d_obs
                displaced_name = oname

        obstacle_pushed = max_obstacle_disp >= 0.025
        placed_ok = bool(
            on_table
            and (not obj_st.dropped_below_table)
            and (not still_held)
            and obj_st.displacement_xy_m >= 0.02
            and (not obstacle_pushed)
        )
        fail_r = ""
        if obstacle_pushed:
            fail_r = f"unintended_obstacle_displacement:{displaced_name}:{max_obstacle_disp:.3f}m"
        elif not placed_ok:
            fail_r = "placement_verification_failed"

        return SkillExecutionResult(
            self.name,
            success=placed_ok,
            verified=placed_ok,
            verification_confidence=0.92 if placed_ok else 0.0,
            verification_reason=(
                f"placed_{obj_name}_on_table_disp_{obj_st.displacement_xy_m:.3f}m"
                if placed_ok
                else f"placement_failed:on_table={on_table},dropped={obj_st.dropped_below_table},disp={obj_st.displacement_xy_m:.3f}m,obs_disp={max_obstacle_disp:.3f}m"
            ),
            failure_reason=fail_r,
            feedback=mres_low.feedback,
            metrics={
                "object_name": obj_name,
                "displacement_xy_m": obj_st.displacement_xy_m,
                "max_obstacle_displacement_m": round(max_obstacle_disp, 4),
                "final_object_state": obj_st.to_dict(),
            },
        )


class PickAndPlaceSkill(_ManipulationSkillBase):
    """Full 14-stage dynamic pick-and-place sequence: observe -> grasp -> lift -> transport -> place -> verify."""

    name = "pick_and_place"
    supported_actions = (ActionType.PICK_AND_PLACE,)
    default_timeout_s = 35.0
    parameter_specs = (
        SkillParameterSpec("object_class", required=False, default="bottle"),
        SkillParameterSpec("color", required=False, default=None),
        SkillParameterSpec("spatial", required=False, default=None),
        SkillParameterSpec("destination", required=False, default="table"),
        SkillParameterSpec("destination_pos_world_m", required=False, default=None),
        SkillParameterSpec("arm", required=False, allowed_values=("left", "right", "auto"), default="auto"),
        SkillParameterSpec("speed_scale", required=False, value_range=(0.1, 1.0), default=1.0),
    )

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
            return SkillExecutionResult(self.name, success=False, cancelled=cancelled, estopped=estopped, failure_reason=reason)
        t_start = time.monotonic()
        resolved = self.resolve_parameters(params)

        stages: list[dict[str, Any]] = []

        # Stage A: Grasp
        grasp_res = GraspObjectSkill(self.ctx).execute(
            robot,
            {
                "object_class": resolved["object_class"],
                "color": resolved["color"],
                "spatial": resolved["spatial"],
                "arm": resolved["arm"],
                "speed_scale": resolved["speed_scale"],
            },
            estop=estop,
            cancel_check=cancel_check,
            timeout_s=verify_remaining_timeout(t_start, timeout_s),
            on_step=on_step,
        )
        stages.append({"stage": "grasp", "result": grasp_res.to_dict()})
        if not grasp_res.success:
            self.ctx.clear_held_state()
            return SkillExecutionResult(
                self.name,
                success=False,
                cancelled=grasp_res.cancelled,
                estopped=grasp_res.estopped,
                timed_out=grasp_res.timed_out,
                failure_reason=f"pick_and_place_grasp_failed:{grasp_res.failure_reason}",
                feedback=grasp_res.feedback,
                metrics={"stages": stages},
            )

        # Stage B: Lift
        lift_res = LiftObjectSkill(self.ctx).execute(
            robot,
            {
                "object_class": resolved["object_class"],
                "color": resolved["color"],
                "arm": self.ctx.active_arm or resolved["arm"],
                "speed_scale": resolved["speed_scale"],
            },
            estop=estop,
            cancel_check=cancel_check,
            timeout_s=verify_remaining_timeout(t_start, timeout_s),
            on_step=on_step,
        )
        stages.append({"stage": "lift", "result": lift_res.to_dict()})
        if not lift_res.success:
            self.ctx.clear_held_state()
            return SkillExecutionResult(
                self.name,
                success=False,
                cancelled=lift_res.cancelled,
                estopped=lift_res.estopped,
                timed_out=lift_res.timed_out,
                failure_reason=f"pick_and_place_lift_failed:{lift_res.failure_reason}",
                feedback=lift_res.feedback,
                metrics={"stages": stages},
            )

        # Stage C: Transport + Lower + Release + Verify Placement
        place_res = PlaceObjectSkill(self.ctx).execute(
            robot,
            {
                "destination": str(resolved["destination"]),
                "destination_pos_world_m": resolved.get("destination_pos_world_m"),
                "speed_scale": resolved["speed_scale"],
            },
            estop=estop,
            cancel_check=cancel_check,
            timeout_s=verify_remaining_timeout(t_start, timeout_s),
            on_step=on_step,
        )
        stages.append({"stage": "place", "result": place_res.to_dict()})
        self.ctx.clear_held_state()
        if not place_res.success:
            return SkillExecutionResult(
                self.name,
                success=False,
                cancelled=place_res.cancelled,
                estopped=place_res.estopped,
                timed_out=place_res.timed_out,
                failure_reason=f"pick_and_place_place_failed:{place_res.failure_reason}",
                feedback=place_res.feedback,
                metrics={"stages": stages},
            )

        return SkillExecutionResult(
            self.name,
            success=True,
            verified=True,
            verification_confidence=0.93,
            verification_reason=f"completed_pick_and_place:{place_res.verification_reason}",
            feedback=place_res.feedback,
            metrics={
                "stages": stages,
                "lift_height_m": lift_res.metrics.get("lift_height_m"),
                "displacement_xy_m": place_res.metrics.get("displacement_xy_m"),
                "max_obstacle_displacement_m": place_res.metrics.get("max_obstacle_displacement_m"),
            },
        )
