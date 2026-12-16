"""Dynamic MuJoCo robot backend using real `mj_step()` integration and contact physics."""

from __future__ import annotations

import threading
import time
from typing import Callable, Sequence

import mujoco
import numpy as np

from imitation.retargeting import CONTROLLED_JOINTS, LEFT_HAND_JOINTS, RIGHT_HAND_JOINTS
from imitation.trajectory import AdaptiveTrajectoryGenerator
from perception.camera_interface import MuJoCoCamera
from robot.robot_interface import RobotInterface
from robot.robot_state import (
    BackendStatus,
    ExecutionFeedback,
    FeasibilityCheckResult,
    RobotState,
)
from safety.emergency_stop import EmergencyStopController
from simulation.contact_monitor import AllowedContactPolicy, ContactMonitor, ContactSummary
from simulation.object_manager import SimulatedObjectManager
from simulation.physics_config import PhysicsConfig
from simulation.tabletop_scene import build_tabletop_model

_MONITORED_BODIES = (
    "pelvis",
    "torso_link",
    "left_shoulder_pitch_link",
    "left_wrist_yaw_link",
    "right_shoulder_pitch_link",
    "right_wrist_yaw_link",
    "right_hand_index_1_link",
    "right_hand_thumb_2_link",
    "left_hand_index_1_link",
    "left_hand_thumb_2_link",
)


class MuJoCoDynamicRobotBackend(RobotInterface):
    """Full rigid-body MuJoCo backend stepping `mj_step()` over G1 + Revo hands + tabletop objects."""

    def __init__(
        self,
        physics_config: PhysicsConfig | None = None,
        *,
        estop: EmergencyStopController | None = None,
        safety_margin_rad: float = 0.015,
        overview_width: int = 640,
        overview_height: int = 480,
    ) -> None:
        self.physics_config = physics_config or PhysicsConfig()
        self.safety_margin_rad = float(safety_margin_rad)
        self._estop = estop
        self._lock = threading.RLock()
        self._stop_event = threading.Event()
        self._closed = False

        self.bundle = build_tabletop_model(self.physics_config)
        self.model = self.bundle.model
        self.data = self.bundle.data
        self.joint_names = tuple(CONTROLLED_JOINTS)
        self.n_joints = len(self.joint_names)
        self._name_to_idx = {name: i for i, name in enumerate(self.joint_names)}

        joint_ids = [mujoco.mj_name2id(self.model, mujoco.mjtObj.mjOBJ_JOINT, n) for n in self.joint_names]
        self.qpos_indices = np.array([int(self.model.jnt_qposadr[j]) for j in joint_ids], dtype=int)
        self.dof_indices = np.array([int(self.model.jnt_dofadr[j]) for j in joint_ids], dtype=int)
        self.actuator_indices = np.array(
            [int(mujoco.mj_name2id(self.model, mujoco.mjtObj.mjOBJ_ACTUATOR, n)) for n in self.joint_names],
            dtype=int,
        )
        self.lower_limits = np.array([float(self.model.jnt_range[j, 0]) for j in joint_ids], dtype=np.float64)
        self.upper_limits = np.array([float(self.model.jnt_range[j, 1]) for j in joint_ids], dtype=np.float64)

        self._body_ids: dict[str, int] = {
            bn: int(mujoco.mj_name2id(self.model, mujoco.mjtObj.mjOBJ_BODY, bn))
            for bn in _MONITORED_BODIES
            if mujoco.mj_name2id(self.model, mujoco.mjtObj.mjOBJ_BODY, bn) >= 0
        }

        raw_neutral = self.bundle.g1_base_qpos[self.qpos_indices].copy()
        self.traj_gen = AdaptiveTrajectoryGenerator(
            list(self.joint_names),
            self.lower_limits,
            self.upper_limits,
            neutral_q=raw_neutral,
            margin_rad=self.safety_margin_rad,
        )
        self._neutral_q = raw_neutral.copy()
        # Slightly abduct shoulder roll so Revo thumb meshes stay clear of hips while keeping native elbow/pitch.
        for jn, val in (
            ("left_shoulder_roll_joint", 0.35),
            ("right_shoulder_roll_joint", -0.35),
        ):
            if jn in self._name_to_idx:
                self._neutral_q[self._name_to_idx[jn]] = val
        self._neutral_q = np.clip(
            self._neutral_q,
            self.traj_gen.supervisor.safe_lower + 1e-4,
            self.traj_gen.supervisor.safe_upper - 1e-4,
        ).copy()
        self.traj_gen.neutral_q = self._neutral_q.copy()
        self._reset_hooks: list[Callable[[], None]] = []

        self.object_manager = SimulatedObjectManager(self.model, self.data, self.physics_config)
        self.contact_monitor = ContactMonitor(
            self.model,
            self.data,
            self.object_manager.list_object_names(),
        )

        # Dedicated offscreen overview renderer for `--save-video` and visual debugging.
        self._overview_w = int(overview_width)
        self._overview_h = int(overview_height)
        self._overview_renderer: mujoco.Renderer | None = None
        self._overview_cam = mujoco.MjvCamera()
        self._overview_cam.type = mujoco.mjtCamera.mjCAMERA_FREE
        self._overview_cam.lookat[:] = [0.34, 0.0, 0.88]
        self._overview_cam.distance = 1.25
        self._overview_cam.azimuth = 140.0
        self._overview_cam.elevation = -18.0
        self._rgbd_cameras: list[MuJoCoCamera] = []

        self.reset()

    def backend_status(self) -> BackendStatus:
        estopped = bool(self._estop.is_estopped) if self._estop is not None else False
        return BackendStatus(
            backend_name="mujoco_dynamic_g1_revo",
            simulation_mode="dynamic_mujoco",
            is_dynamic_physics=True,
            available=True,
            ready=(not self._closed) and (not estopped),
            estopped=estopped,
            has_actuated_head=False,
            controlled_dof=self.n_joints,
            reason="estop_active" if estopped else ("closed" if self._closed else "ok"),
        )

    def create_rgbd_camera(
        self,
        *,
        camera_name: str | None = None,
        width: int = 320,
        height: int = 240,
    ) -> MuJoCoCamera:
        cname = camera_name or self.physics_config.camera_name
        cam = MuJoCoCamera(
            self.model,
            self.data,
            camera_name=cname,
            width=width,
            height=height,
            render_depth=True,
        )
        self._rgbd_cameras.append(cam)
        return cam

    def get_joint_names(self) -> tuple[str, ...]:
        return self.joint_names

    def get_joint_index(self, joint_name: str) -> int:
        if joint_name not in self._name_to_idx:
            raise KeyError(f"Unknown controlled joint: {joint_name}")
        return self._name_to_idx[joint_name]

    def get_joint_positions(self) -> np.ndarray:
        with self._lock:
            return self.data.qpos[self.qpos_indices].copy()

    def get_joint_velocities(self) -> np.ndarray:
        with self._lock:
            return self.data.qvel[self.dof_indices].copy()

    def get_joint_limits(self) -> tuple[np.ndarray, np.ndarray]:
        return self.lower_limits.copy(), self.upper_limits.copy()

    def get_safe_joint_limits(self) -> tuple[np.ndarray, np.ndarray]:
        return (
            self.traj_gen.supervisor.safe_lower.copy(),
            self.traj_gen.supervisor.safe_upper.copy(),
        )

    def get_neutral_pose(self) -> np.ndarray:
        return self._neutral_q.copy()

    def get_hand_pose(self, arm: str, closure_ratio: float) -> dict[str, float]:
        """Computes verified left/right Revo finger targets respecting opposite signs & safe margins."""
        arm_norm = arm.lower().strip()
        if arm_norm not in ("left", "right"):
            raise ValueError(f"arm must be 'left' or 'right', got {arm!r}")
        ratio = float(np.clip(closure_ratio, 0.0, 1.0))
        hand_names = LEFT_HAND_JOINTS if arm_norm == "left" else RIGHT_HAND_JOINTS
        # Extra dynamic inertia margin prevents fast arm swings from bouncing fingers over MJCF bounds.
        margin = max(self.safety_margin_rad + 0.065, 0.080)
        targets: dict[str, float] = {}
        for jname in hand_names:
            idx = self._name_to_idx[jname]
            lo = float(self.lower_limits[idx])
            hi = float(self.upper_limits[idx])
            safe_lo = min(lo + margin, 0.5 * (lo + hi))
            safe_hi = max(hi - margin, 0.5 * (lo + hi))
            if "thumb_0" in jname:
                val = 0.0
            elif "thumb_1" in jname:
                val = (0.15 + 0.35 * ratio) if arm_norm == "left" else (-0.15 - 0.35 * ratio)
            elif abs(hi) < 1e-3:
                val = (1.0 - ratio) * safe_hi + ratio * safe_lo
            elif abs(lo) < 1e-3:
                val = (1.0 - ratio) * safe_lo + ratio * safe_hi
            else:
                val = float(self._neutral_q[idx])
            targets[jname] = float(np.clip(val, safe_lo, safe_hi))
        return targets

    def get_contact_summary(
        self,
        *,
        target_object: str | None = None,
        policy: AllowedContactPolicy | None = None,
    ) -> ContactSummary:
        with self._lock:
            return self.contact_monitor.read_summary(target_object=target_object, policy=policy)

    def register_reset_hook(self, hook: Callable[[], None]) -> None:
        """Registers a callback invoked whenever `reset()` restores the simulation state."""
        with self._lock:
            if hook not in self._reset_hooks:
                self._reset_hooks.append(hook)

    def get_state(self) -> RobotState:
        with self._lock:
            q_act = self.data.qpos[self.qpos_indices].copy()
            q_dot = self.data.qvel[self.dof_indices].copy()
            ee_pos = {
                bn: self.data.xpos[bid].copy()
                for bn, bid in self._body_ids.items()
            }
            outside = bool(
                np.any(q_act < self.lower_limits - 1e-3)
                or np.any(q_act > self.upper_limits + 1e-3)
            )
            cs = self.contact_monitor.read_summary()
            finite = bool(np.all(np.isfinite(q_act)) and np.all(np.isfinite(q_dot)))
            return RobotState(
                timestamp_s=float(self.data.time),
                joint_names=self.joint_names,
                q_actual=q_act,
                q_dot_actual=q_dot,
                ee_positions_m=ee_pos,
                self_collision=bool(cs.robot_self_collisions > 0),
                joint_limit_violation=outside,
                valid=finite and (not self._closed),
            )

    def check_configuration_feasibility(self, q_target: np.ndarray) -> FeasibilityCheckResult:
        q_arr = np.asarray(q_target, dtype=np.float64)
        if q_arr.shape != (self.n_joints,) or not np.all(np.isfinite(q_arr)):
            return FeasibilityCheckResult(feasible=False, non_finite=True, reason="invalid_or_non_finite_joint_target")
        tol = 1e-5
        viol_mask = (q_arr < self.lower_limits - tol) | (q_arr > self.upper_limits + tol)
        violating = tuple(n for n, bad in zip(self.joint_names, viol_mask) if bool(bad))
        min_margin = float(np.min(np.minimum(q_arr - self.lower_limits, self.upper_limits - q_arr)))
        return FeasibilityCheckResult(
            feasible=(len(violating) == 0),
            non_finite=False,
            limit_violations=violating,
            self_collision=False,
            min_margin_rad=min_margin,
            reason=f"joint_limit_violation:{','.join(violating[:4])}" if violating else "feasible",
        )

    def _step_physics(self, q_target: np.ndarray, *, substeps: int | None = None) -> tuple[float, float]:
        q_meas = self.data.qpos[self.qpos_indices].copy()
        v_meas = self.data.qvel[self.dof_indices].copy()
        n_sub = int(substeps or self.physics_config.substeps_per_control)
        next_t = float(self.data.time) + float(n_sub) * float(self.model.opt.timestep)
        traj_res = self.traj_gen.step(q_target, next_t, q_actual=q_meas, v_actual=v_meas)

        # Command actual MuJoCo position actuators and integrate dynamic rigid-body physics.
        self.data.ctrl[self.actuator_indices] = traj_res.q_ref
        for _ in range(n_sub):
            mujoco.mj_step(self.model, self.data)

        q_after = self.data.qpos[self.qpos_indices]
        rmse = float(np.sqrt(np.mean((q_target - q_after) ** 2)))
        peak = float(np.max(np.abs(q_target - q_after)))
        return rmse, peak

    def step_idle(self, duration_s: float = 0.2) -> None:
        """Steps MuJoCo physics forward holding current actuator targets (for settle/stability checks)."""
        steps = max(1, int(round(duration_s / self.model.opt.timestep)))
        with self._lock:
            for _ in range(steps):
                mujoco.mj_step(self.model, self.data)

    def submit_joint_target(
        self,
        q_target: np.ndarray,
        *,
        timestamp_s: float | None = None,
        estop: EmergencyStopController | None = None,
        enforce_feasibility: bool = True,
    ) -> ExecutionFeedback:
        del timestamp_s
        active_estop = estop if estop is not None else self._estop
        if active_estop is not None:
            allowed, block_reason = active_estop.check_allowed()
            if not allowed:
                return ExecutionFeedback(
                    success=False,
                    interrupted_by_estop=active_estop.is_estopped,
                    interrupted_by_cancel=active_estop.is_cancel_requested and not active_estop.is_estopped,
                    reason=block_reason or "estop_active",
                )
        if self._closed:
            return ExecutionFeedback(success=False, reason="backend_closed")

        q_arr = np.asarray(q_target, dtype=np.float64)
        feas = self.check_configuration_feasibility(q_arr)
        if enforce_feasibility and not feas.feasible:
            return ExecutionFeedback(
                success=False,
                joint_limit_violations=len(feas.limit_violations),
                reason=feas.reason,
            )

        with self._lock:
            self._stop_event.clear()
            t0 = float(self.data.time)
            rmse, peak = self._step_physics(q_arr)
            st = self.get_state()
        return ExecutionFeedback(
            success=(not st.joint_limit_violation),
            steps_executed=1,
            duration_s=float(self.data.time) - t0,
            final_tracking_rmse_rad=rmse,
            max_tracking_error_rad=peak,
            joint_limit_violations=int(st.joint_limit_violation),
            self_collisions=int(st.self_collision),
            reason="ok",
        )

    def execute_trajectory(
        self,
        waypoints: Sequence[np.ndarray],
        *,
        dt_s: float = 1.0 / 50.0,
        estop: EmergencyStopController | None = None,
        cancel_check: Callable[[], bool] | None = None,
        timeout_s: float | None = None,
        on_step: Callable[[int, RobotState], None] | None = None,
        allowed_object_names: set[str] | None = None,
        abort_on_violation: bool = True,
    ) -> ExecutionFeedback:
        if self._closed:
            return ExecutionFeedback(success=False, reason="backend_closed")
        active_estop = estop if estop is not None else self._estop
        if active_estop is not None:
            allowed, block_reason = active_estop.check_allowed()
            if not allowed:
                return ExecutionFeedback(
                    success=False,
                    interrupted_by_estop=active_estop.is_estopped,
                    interrupted_by_cancel=active_estop.is_cancel_requested and not active_estop.is_estopped,
                    reason=block_reason or "estop_active",
                )

        wps = [np.asarray(w, dtype=np.float64) for w in waypoints]
        if not wps:
            return ExecutionFeedback(success=False, reason="empty_trajectory")

        for idx, wp in enumerate(wps):
            feas = self.check_configuration_feasibility(wp)
            if not feas.feasible:
                return ExecutionFeedback(
                    success=False,
                    joint_limit_violations=len(feas.limit_violations),
                    reason=f"waypoint_{idx}_infeasible:{feas.reason}",
                )

        allowed_set = set(allowed_object_names) if allowed_object_names is not None else set()
        policy = AllowedContactPolicy(
            allowed_hand_objects={"left": allowed_set, "right": allowed_set},
            enforce_hand_object_whitelist=(allowed_object_names is not None),
        )

        substeps = max(1, int(round(float(dt_s) / float(self.model.opt.timestep))))
        wall_start = time.monotonic()
        sim_start = float(self.data.time)
        self._stop_event.clear()

        with self._lock:
            q_init = self.data.qpos[self.qpos_indices].copy()
            self.traj_gen.reset(initial_q=q_init, initial_t=sim_start)

        steps = 0
        last_rmse = 0.0
        max_err = 0.0
        limit_viols = 0
        self_cols = 0

        for idx, wp in enumerate(wps):
            if active_estop is not None:
                allowed, block_reason = active_estop.check_allowed()
                if not allowed:
                    return ExecutionFeedback(
                        success=False,
                        steps_executed=steps,
                        duration_s=float(self.data.time) - sim_start,
                        final_tracking_rmse_rad=last_rmse,
                        max_tracking_error_rad=max_err,
                        joint_limit_violations=limit_viols,
                        self_collisions=self_cols,
                        interrupted_by_estop=active_estop.is_estopped,
                        interrupted_by_cancel=active_estop.is_cancel_requested and not active_estop.is_estopped,
                        reason=block_reason or "estop_during_trajectory",
                    )
            if self._stop_event.is_set() or (cancel_check is not None and cancel_check()):
                return ExecutionFeedback(
                    success=False,
                    steps_executed=steps,
                    duration_s=float(self.data.time) - sim_start,
                    final_tracking_rmse_rad=last_rmse,
                    max_tracking_error_rad=max_err,
                    joint_limit_violations=limit_viols,
                    self_collisions=self_cols,
                    interrupted_by_cancel=True,
                    reason="cancelled_during_trajectory",
                )
            if timeout_s is not None and (time.monotonic() - wall_start) >= float(timeout_s):
                return ExecutionFeedback(
                    success=False,
                    steps_executed=steps,
                    duration_s=float(self.data.time) - sim_start,
                    final_tracking_rmse_rad=last_rmse,
                    max_tracking_error_rad=max_err,
                    joint_limit_violations=limit_viols,
                    self_collisions=self_cols,
                    timed_out=True,
                    reason=f"trajectory_timeout_exceeded:{timeout_s:.3f}s",
                )

            with self._lock:
                rmse, peak = self._step_physics(wp, substeps=substeps)
                st = self.get_state()
                cs = self.contact_monitor.read_summary(policy=policy)

            steps += 1
            last_rmse = rmse
            max_err = max(max_err, peak)
            if st.joint_limit_violation:
                limit_viols += 1
            if cs.robot_self_collisions > 0:
                self_cols += 1

            if abort_on_violation and (st.joint_limit_violation or cs.robot_self_collisions > 0 or cs.unexpected_contacts > 0):
                with self._lock:
                    q_hold = np.clip(self.data.qpos[self.qpos_indices].copy(), self.lower_limits + 1e-4, self.upper_limits - 1e-4)
                    self.data.ctrl[self.actuator_indices] = q_hold
                detail_str = ";".join(
                    f"{fc.category}:{fc.body1}<->{fc.body2}" for fc in cs.forbidden_contacts[:3]
                )
                reason_tag = (
                    "aborted_joint_limit_violation"
                    if st.joint_limit_violation
                    else f"aborted_forbidden_contact:{detail_str or 'self_or_env_collision'}"
                )
                return ExecutionFeedback(
                    success=False,
                    steps_executed=steps,
                    duration_s=float(self.data.time) - sim_start,
                    final_tracking_rmse_rad=last_rmse,
                    max_tracking_error_rad=max_err,
                    joint_limit_violations=limit_viols,
                    self_collisions=self_cols,
                    collision_guard_interventions=1,
                    reason=reason_tag,
                )

            if on_step is not None:
                on_step(idx, st)

        return ExecutionFeedback(
            success=(limit_viols == 0 and self_cols == 0),
            steps_executed=steps,
            duration_s=float(self.data.time) - sim_start,
            final_tracking_rmse_rad=last_rmse,
            max_tracking_error_rad=max_err,
            joint_limit_violations=limit_viols,
            self_collisions=self_cols,
            reason="ok" if (limit_viols == 0 and self_cols == 0) else "safety_violation_during_execution",
        )

    def set_hand_closure(
        self,
        arm: str,
        closure_ratio: float,
        *,
        duration_s: float = 0.5,
        estop: EmergencyStopController | None = None,
        cancel_check: Callable[[], bool] | None = None,
    ) -> ExecutionFeedback:
        q_curr = self.get_joint_positions()
        q_target = q_curr.copy()
        for jname, val in self.get_hand_pose(arm, closure_ratio).items():
            q_target[self._name_to_idx[jname]] = val

        dt_s = self.physics_config.control_dt_s
        n_steps = max(8, int(round(max(float(duration_s), 0.16) / dt_s)))
        waypoints: list[np.ndarray] = []
        for s in range(1, n_steps + 1):
            u = float(s) / float(n_steps)
            blend = 10.0 * (u ** 3) - 15.0 * (u ** 4) + 6.0 * (u ** 5)
            waypoints.append((1.0 - blend) * q_curr + blend * q_target)
        return self.execute_trajectory(
            waypoints,
            dt_s=dt_s,
            estop=estop,
            cancel_check=cancel_check,
        )

    def stop(self) -> None:
        self._stop_event.set()

    def reset(self) -> RobotState:
        with self._lock:
            self._stop_event.clear()
            mujoco.mj_resetData(self.model, self.data)
            self.data.qpos[: len(self.bundle.g1_base_qpos)] = self.bundle.g1_base_qpos
            self.data.ctrl[: len(self.bundle.g1_base_ctrl)] = self.bundle.g1_base_ctrl
            self.data.qpos[self.qpos_indices] = self._neutral_q
            self.data.ctrl[self.actuator_indices] = self._neutral_q
            self.data.qvel[:] = 0.0
            self.data.time = 0.0
            self.object_manager.reset_objects()
            # Let objects settle cleanly onto the tabletop over 0.1s physics
            for _ in range(50):
                mujoco.mj_step(self.model, self.data)
            self.traj_gen.reset(initial_q=self.data.qpos[self.qpos_indices].copy(), initial_t=float(self.data.time))
            hooks = list(self._reset_hooks)
        for cb in hooks:
            cb()
        return self.get_state()

    def render_bgr(self, camera_name: str | None = None) -> np.ndarray:
        with self._lock:
            if self._overview_renderer is None:
                self._overview_renderer = mujoco.Renderer(
                    self.model,
                    height=self._overview_h,
                    width=self._overview_w,
                )
            mujoco.mj_camlight(self.model, self.data)
            if camera_name is not None:
                self._overview_renderer.update_scene(self.data, camera=camera_name)
            else:
                self._overview_renderer.update_scene(self.data, camera=self._overview_cam)
            rgb = self._overview_renderer.render()
            return rgb[:, :, ::-1].copy()

    def close(self) -> None:
        with self._lock:
            self._stop_event.set()
            self._closed = True
            for cam in self._rgbd_cameras:
                cam.stop()
            self._rgbd_cameras.clear()
            if self._overview_renderer is not None:
                self._overview_renderer.close()
                self._overview_renderer = None
