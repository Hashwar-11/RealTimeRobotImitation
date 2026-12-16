"""Kinematic MuJoCo backend wrapping the existing Unitree G1 + Revo 5-finger simulation stack.

Important architectural note:
    Reuses `UnitreeG1Simulator`, `UnitreeG1Retargeter`, `AdaptiveTrajectoryGenerator`
    (containing `SafetySupervisor`), and `JointPDController` from `src/imitation/`.
    Because `UnitreeG1Simulator.apply_controlled_joints()` updates `data.qpos` and
    runs MuJoCo kinematics and collision detection without stepping forward dynamics
    (`mj_step()`), `backend_status()` explicitly reports `simulation_mode="kinematic_mujoco"`
    and `is_dynamic_physics=False`. The `RobotInterface` contract remains directly
    compatible with a future dynamic MuJoCo backend.
"""

from __future__ import annotations

from pathlib import Path
import threading
import time
from typing import Callable, Sequence

import mujoco
import numpy as np

from imitation.controller import JointPDController
from imitation.retargeting import UnitreeG1Retargeter
from imitation.sim import UnitreeG1Simulator
from imitation.trajectory import AdaptiveTrajectoryGenerator
from robot.robot_interface import RobotInterface
from robot.robot_state import (
    BackendStatus,
    ExecutionFeedback,
    FeasibilityCheckResult,
    RobotState,
)
from safety.emergency_stop import EmergencyStopController

_DEFAULT_SCENE_XML = (
    Path(__file__).resolve().parents[2]
    / "assets"
    / "unitree_g1"
    / "scene_with_revo_hands.xml"
)

_MONITORED_BODIES = (
    "torso_link",
    "left_shoulder_pitch_link",
    "left_wrist_yaw_link",
    "right_shoulder_pitch_link",
    "right_wrist_yaw_link",
)


class MuJoCoKinematicRobotBackend(RobotInterface):
    """RobotInterface adapter over the existing MuJoCo Unitree G1 + Revo kinematic simulator."""

    def __init__(
        self,
        scene_xml_path: str | Path | None = None,
        *,
        render_width: int = 640,
        render_height: int = 480,
        camera_preset: str = "front_34",
        default_dt_s: float = 1.0 / 50.0,
        safety_margin_rad: float = 0.015,
        estop: EmergencyStopController | None = None,
    ) -> None:
        self.scene_xml_path = Path(scene_xml_path) if scene_xml_path is not None else _DEFAULT_SCENE_XML
        self.default_dt_s = float(default_dt_s)
        self.safety_margin_rad = float(safety_margin_rad)
        self._estop = estop
        self._lock = threading.RLock()
        self._stop_event = threading.Event()
        self._closed = False

        self.sim = UnitreeG1Simulator(
            self.scene_xml_path,
            render_width=render_width,
            render_height=render_height,
            camera_preset=camera_preset,
        )
        self.retargeter = UnitreeG1Retargeter(self.sim.model)
        self.joint_names = tuple(self.retargeter.joint_names)
        self.n_joints = len(self.joint_names)
        self.qpos_indices = self.retargeter.qpos_indices.copy()
        self.lower_limits = self.retargeter.lower_limits.copy()
        self.upper_limits = self.retargeter.upper_limits.copy()
        self._name_to_idx = {name: idx for idx, name in enumerate(self.joint_names)}

        self._body_ids: dict[str, int] = {}
        for body_name in _MONITORED_BODIES:
            bid = mujoco.mj_name2id(self.sim.model, mujoco.mjtObj.mjOBJ_BODY, body_name)
            if bid >= 0:
                self._body_ids[body_name] = int(bid)

        raw_neutral = self.retargeter.neutral_controlled_q()
        self.traj_gen = AdaptiveTrajectoryGenerator(
            list(self.joint_names),
            self.lower_limits,
            self.upper_limits,
            neutral_q=raw_neutral,
            margin_rad=self.safety_margin_rad,
        )
        # Keep neutral strictly inside SafetySupervisor's safe operating envelope.
        self._neutral_q = np.clip(
            raw_neutral,
            self.traj_gen.supervisor.safe_lower + 1e-4,
            self.traj_gen.supervisor.safe_upper - 1e-4,
        ).copy()
        self.traj_gen.neutral_q = self._neutral_q.copy()

        self.controller = JointPDController(
            list(self.joint_names),
            self.lower_limits,
            self.upper_limits,
        )

        self._sim_time_s = 0.0
        self.reset()

    def backend_status(self) -> BackendStatus:
        estopped = bool(self._estop.is_estopped) if self._estop is not None else False
        return BackendStatus(
            backend_name="mujoco_kinematic_g1_revo",
            simulation_mode="kinematic_mujoco",
            is_dynamic_physics=False,
            available=True,
            ready=(not self._closed) and (not estopped),
            estopped=estopped,
            has_actuated_head=bool(self.retargeter.has_actuated_head),
            controlled_dof=self.n_joints,
            reason="estop_active" if estopped else ("closed" if self._closed else "ok"),
        )

    def get_joint_names(self) -> tuple[str, ...]:
        return self.joint_names

    def get_joint_index(self, joint_name: str) -> int:
        if joint_name not in self._name_to_idx:
            raise KeyError(f"Unknown controlled joint: {joint_name}")
        return self._name_to_idx[joint_name]

    def get_joint_positions(self) -> np.ndarray:
        with self._lock:
            return self.sim.get_controlled_qpos(self.qpos_indices)

    def get_joint_velocities(self) -> np.ndarray:
        with self._lock:
            return self.sim.get_controlled_qvel(self.qpos_indices)

    def get_joint_limits(self) -> tuple[np.ndarray, np.ndarray]:
        return self.lower_limits.copy(), self.upper_limits.copy()

    def get_safe_joint_limits(self) -> tuple[np.ndarray, np.ndarray]:
        """Returns the SafetySupervisor buffered joint limits `[safe_lower, safe_upper]`."""
        return (
            self.traj_gen.supervisor.safe_lower.copy(),
            self.traj_gen.supervisor.safe_upper.copy(),
        )

    def get_neutral_pose(self) -> np.ndarray:
        return self._neutral_q.copy()

    def get_hand_pose(self, arm: str, closure_ratio: float) -> dict[str, float]:
        """Builds model-verified Revo finger targets respecting opposite L/R joint signs and safe margins."""
        arm_norm = arm.lower().strip()
        if arm_norm not in ("left", "right"):
            raise ValueError(f"arm must be 'left' or 'right', got {arm!r}")
        ratio = float(np.clip(closure_ratio, 0.0, 1.0))
        hand_names = (
            self.retargeter.left_hand_joint_names
            if arm_norm == "left"
            else self.retargeter.right_hand_joint_names
        )
        # Keep >= 0.025 rad inside MJCF bounds so SafetySupervisor (0.015 rad margin) never clips open/closed poses.
        margin = max(self.safety_margin_rad + 0.010, 0.025)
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
                # Thumb opposition roll: positive abducts left thumb toward palm, negative abducts right thumb.
                val = (0.25 + 0.35 * ratio) if arm_norm == "left" else (-0.25 - 0.35 * ratio)
            elif abs(hi) < 1e-3:
                # Range [neg, 0.0]: open near 0.0 (safe_hi), closed near neg (safe_lo).
                val = (1.0 - ratio) * safe_hi + ratio * safe_lo
            elif abs(lo) < 1e-3:
                # Range [0.0, pos]: open near 0.0 (safe_lo), closed near pos (safe_hi).
                val = (1.0 - ratio) * safe_lo + ratio * safe_hi
            else:
                val = float(self._neutral_q[idx])
            targets[jname] = float(np.clip(val, safe_lo, safe_hi))
        return targets

    def get_state(self) -> RobotState:
        with self._lock:
            q_act, q_dot_act = self.sim.get_controlled_state(self.qpos_indices)
            ee_pos = {
                name: self.sim.data.xpos[bid].copy()
                for name, bid in self._body_ids.items()
            }
            outside = bool(
                np.any(q_act < self.lower_limits - 1e-4)
                or np.any(q_act > self.upper_limits + 1e-4)
            )
            self_col = bool(self.sim._has_executed_upper_body_penetration())
            finite = bool(np.all(np.isfinite(q_act)) and np.all(np.isfinite(q_dot_act)))
            return RobotState(
                timestamp_s=float(self._sim_time_s),
                joint_names=self.joint_names,
                q_actual=q_act,
                q_dot_actual=q_dot_act,
                ee_positions_m=ee_pos,
                self_collision=self_col,
                joint_limit_violation=outside,
                valid=finite and not self._closed,
            )

    def check_configuration_feasibility(self, q_target: np.ndarray) -> FeasibilityCheckResult:
        """Checks finiteness, MJCF joint bounds, and non-adjacent upper-body MuJoCo self-collision."""
        q_arr = np.asarray(q_target, dtype=np.float64)
        if q_arr.shape != (self.n_joints,):
            return FeasibilityCheckResult(
                feasible=False,
                non_finite=True,
                reason=f"invalid_joint_shape:expected_{self.n_joints}_got_{q_arr.shape}",
            )
        if not np.all(np.isfinite(q_arr)):
            return FeasibilityCheckResult(
                feasible=False,
                non_finite=True,
                reason="non_finite_joint_target",
            )

        tol = 1e-5
        low_viol = q_arr < (self.lower_limits - tol)
        high_viol = q_arr > (self.upper_limits + tol)
        viol_mask = low_viol | high_viol
        violating_names = tuple(
            name for name, bad in zip(self.joint_names, viol_mask) if bool(bad)
        )
        margins = np.minimum(q_arr - self.lower_limits, self.upper_limits - q_arr)
        min_margin = float(np.min(margins))

        with self._lock:
            self.retargeter._ik_data.qpos[:] = self.retargeter._base_qpos
            self.retargeter._ik_data.qpos[self.qpos_indices] = np.clip(
                q_arr, self.lower_limits, self.upper_limits
            )
            mujoco.mj_forward(self.retargeter.model, self.retargeter._ik_data)
            self_col = bool(self.retargeter._has_upper_body_self_collision())

        reasons: list[str] = []
        if violating_names:
            reasons.append(f"joint_limit_violation:{','.join(violating_names[:4])}")
        if self_col:
            reasons.append("upper_body_self_collision")

        return FeasibilityCheckResult(
            feasible=(not violating_names) and (not self_col),
            non_finite=False,
            limit_violations=violating_names,
            self_collision=self_col,
            min_margin_rad=min_margin,
            reason=";".join(reasons) if reasons else "feasible",
        )

    def _active_estop(self, estop: EmergencyStopController | None) -> EmergencyStopController | None:
        return estop if estop is not None else self._estop

    def _step_internal(
        self,
        q_target: np.ndarray,
        timestamp_s: float,
    ) -> tuple[float, float, int]:
        """Executes one validated closed-loop trajectory + PD + MuJoCo kinematic step."""
        q_meas, q_dot_meas = self.sim.get_controlled_state(self.qpos_indices)
        traj_res = self.traj_gen.step(
            q_target,
            timestamp_s,
            q_actual=q_meas,
            v_actual=q_dot_meas,
        )
        ctrl_res = self.controller.step(
            traj_res.q_ref,
            timestamp_s,
            v_commanded=traj_res.v_ref,
            q_measured=q_meas,
            q_dot_measured=q_dot_meas,
            q_raw_ik=q_target,
        )
        pre_interventions = int(self.sim.collision_interventions)
        self.sim.apply_controlled_joints(
            self.qpos_indices,
            ctrl_res.q_actual,
            q_dot_values=ctrl_res.q_dot_actual,
            ctrl_targets=ctrl_res.q_ctrl_target,
            dt=max(traj_res.dt, self.default_dt_s),
            enforce_collision_guard=True,
        )
        interventions = int(self.sim.collision_interventions) - pre_interventions
        rmse = float(np.sqrt(np.mean((q_target - ctrl_res.q_actual) ** 2)))
        peak = float(np.max(np.abs(q_target - ctrl_res.q_actual)))
        return rmse, peak, interventions

    def submit_joint_target(
        self,
        q_target: np.ndarray,
        *,
        timestamp_s: float | None = None,
        estop: EmergencyStopController | None = None,
        enforce_feasibility: bool = True,
    ) -> ExecutionFeedback:
        active_estop = self._active_estop(estop)
        if active_estop is not None:
            allowed, block_reason = active_estop.check_allowed()
            if not allowed:
                return ExecutionFeedback(
                    success=False,
                    interrupted_by_estop=active_estop.is_estopped,
                    interrupted_by_cancel=active_estop.is_cancel_requested and not active_estop.is_estopped,
                    reason=block_reason or "estop_or_cancel_active",
                )

        if self._closed:
            return ExecutionFeedback(success=False, reason="backend_closed")

        q_arr = np.asarray(q_target, dtype=np.float64)
        feas = self.check_configuration_feasibility(q_arr)
        if enforce_feasibility and not feas.feasible:
            return ExecutionFeedback(
                success=False,
                joint_limit_violations=len(feas.limit_violations),
                self_collisions=int(feas.self_collision),
                reason=feas.reason,
            )

        with self._lock:
            self._stop_event.clear()
            next_t = (
                self._sim_time_s + self.default_dt_s
                if timestamp_s is None
                else max(float(timestamp_s), self._sim_time_s + 1e-4)
            )
            prev_t = self._sim_time_s
            rmse, peak, interventions = self._step_internal(q_arr, next_t)
            self._sim_time_s = next_t
            state = self.get_state()

        return ExecutionFeedback(
            success=(not state.joint_limit_violation) and (not state.self_collision),
            steps_executed=1,
            duration_s=max(0.0, next_t - prev_t),
            final_tracking_rmse_rad=rmse,
            max_tracking_error_rad=peak,
            joint_limit_violations=int(state.joint_limit_violation),
            self_collisions=int(state.self_collision),
            collision_guard_interventions=interventions,
            reason="ok" if not state.self_collision else "self_collision_detected_after_step",
        )

    def execute_trajectory(
        self,
        waypoints: Sequence[np.ndarray],
        *,
        dt_s: float | None = None,
        estop: EmergencyStopController | None = None,
        cancel_check: Callable[[], bool] | None = None,
        timeout_s: float | None = None,
        on_step: Callable[[int, RobotState], None] | None = None,
    ) -> ExecutionFeedback:
        if self._closed:
            return ExecutionFeedback(success=False, reason="backend_closed")

        active_estop = self._active_estop(estop)
        if active_estop is not None:
            allowed, block_reason = active_estop.check_allowed()
            if not allowed:
                return ExecutionFeedback(
                    success=False,
                    interrupted_by_estop=active_estop.is_estopped,
                    interrupted_by_cancel=active_estop.is_cancel_requested and not active_estop.is_estopped,
                    reason=block_reason or "estop_or_cancel_active",
                )

        waypoint_list = [np.asarray(wp, dtype=np.float64) for wp in waypoints]
        if not waypoint_list:
            return ExecutionFeedback(success=False, reason="empty_trajectory")

        # Strict pre-validation of every waypoint before commanding any motion.
        for idx, wp in enumerate(waypoint_list):
            feas = self.check_configuration_feasibility(wp)
            if not feas.feasible:
                return ExecutionFeedback(
                    success=False,
                    joint_limit_violations=len(feas.limit_violations),
                    self_collisions=int(feas.self_collision),
                    reason=f"waypoint_{idx}_infeasible:{feas.reason}",
                )

        step_dt = self.default_dt_s if dt_s is None else float(max(dt_s, 1e-4))
        wall_start = time.monotonic()
        self._stop_event.clear()

        steps = 0
        max_err = 0.0
        last_rmse = 0.0
        limit_viols = 0
        self_cols = 0
        guard_interventions = 0
        sim_start = self._sim_time_s

        # Synchronize trajectory/PD velocity memory with actual joint positions at start of trajectory.
        with self._lock:
            q_init, _ = self.sim.get_controlled_state(self.qpos_indices)
            self.traj_gen.reset(initial_q=q_init, initial_t=self._sim_time_s)
            self.controller.reset(initial_q=q_init, initial_t=self._sim_time_s)

        for idx, wp in enumerate(waypoint_list):
            if active_estop is not None:
                allowed, block_reason = active_estop.check_allowed()
                if not allowed:
                    return ExecutionFeedback(
                        success=False,
                        steps_executed=steps,
                        duration_s=self._sim_time_s - sim_start,
                        final_tracking_rmse_rad=last_rmse,
                        max_tracking_error_rad=max_err,
                        joint_limit_violations=limit_viols,
                        self_collisions=self_cols,
                        collision_guard_interventions=guard_interventions,
                        interrupted_by_estop=active_estop.is_estopped,
                        interrupted_by_cancel=active_estop.is_cancel_requested and not active_estop.is_estopped,
                        reason=block_reason or "interrupted_during_trajectory",
                    )

            if self._stop_event.is_set() or (cancel_check is not None and cancel_check()):
                return ExecutionFeedback(
                    success=False,
                    steps_executed=steps,
                    duration_s=self._sim_time_s - sim_start,
                    final_tracking_rmse_rad=last_rmse,
                    max_tracking_error_rad=max_err,
                    joint_limit_violations=limit_viols,
                    self_collisions=self_cols,
                    collision_guard_interventions=guard_interventions,
                    interrupted_by_cancel=True,
                    reason="cancelled_during_trajectory",
                )

            if timeout_s is not None and (time.monotonic() - wall_start) >= float(timeout_s):
                return ExecutionFeedback(
                    success=False,
                    steps_executed=steps,
                    duration_s=self._sim_time_s - sim_start,
                    final_tracking_rmse_rad=last_rmse,
                    max_tracking_error_rad=max_err,
                    joint_limit_violations=limit_viols,
                    self_collisions=self_cols,
                    collision_guard_interventions=guard_interventions,
                    timed_out=True,
                    reason=f"trajectory_timeout_exceeded:{timeout_s:.3f}s",
                )

            with self._lock:
                self._sim_time_s += step_dt
                rmse, peak, interventions = self._step_internal(wp, self._sim_time_s)
                state = self.get_state()

            steps += 1
            last_rmse = rmse
            max_err = max(max_err, peak)
            guard_interventions += interventions
            if state.joint_limit_violation:
                limit_viols += 1
            if state.self_collision:
                self_cols += 1

            if on_step is not None:
                on_step(idx, state)

        success = (limit_viols == 0) and (self_cols == 0)
        return ExecutionFeedback(
            success=success,
            steps_executed=steps,
            duration_s=self._sim_time_s - sim_start,
            final_tracking_rmse_rad=last_rmse,
            max_tracking_error_rad=max_err,
            joint_limit_violations=limit_viols,
            self_collisions=self_cols,
            collision_guard_interventions=guard_interventions,
            reason="ok" if success else "safety_violation_during_execution",
        )

    def set_hand_closure(
        self,
        arm: str,
        closure_ratio: float,
        *,
        duration_s: float = 0.4,
        estop: EmergencyStopController | None = None,
        cancel_check: Callable[[], bool] | None = None,
    ) -> ExecutionFeedback:
        q_curr = self.get_joint_positions()
        q_target = q_curr.copy()
        for jname, val in self.get_hand_pose(arm, closure_ratio).items():
            q_target[self._name_to_idx[jname]] = val

        n_steps = max(4, int(round(max(float(duration_s), 0.08) / self.default_dt_s)))
        waypoints: list[np.ndarray] = []
        for s in range(1, n_steps + 1):
            u = float(s) / float(n_steps)
            blend = 10.0 * (u ** 3) - 15.0 * (u ** 4) + 6.0 * (u ** 5)
            waypoints.append((1.0 - blend) * q_curr + blend * q_target)
        return self.execute_trajectory(
            waypoints,
            dt_s=self.default_dt_s,
            estop=estop,
            cancel_check=cancel_check,
        )

    def stop(self) -> None:
        self._stop_event.set()

    def reset(self) -> RobotState:
        with self._lock:
            self._stop_event.clear()
            raw_neutral = self.retargeter.neutral_controlled_q()
            self._neutral_q = np.clip(
                raw_neutral,
                self.traj_gen.supervisor.safe_lower + 1e-4,
                self.traj_gen.supervisor.safe_upper - 1e-4,
            ).copy()
            self.sim.reset(
                initial_qpos_indices=self.qpos_indices,
                initial_q_values=self._neutral_q,
            )
            self._sim_time_s = 0.0
            self.traj_gen.reset(initial_q=self._neutral_q, initial_t=0.0)
            self.controller.reset(initial_q=self._neutral_q, initial_t=0.0)
            return self.get_state()

    def render_bgr(self) -> np.ndarray:
        """Renders the simulated MuJoCo scene for optional video recording."""
        with self._lock:
            return self.sim.render_bgr()

    def close(self) -> None:
        with self._lock:
            self._stop_event.set()
            self._closed = True
            self.sim.close()
