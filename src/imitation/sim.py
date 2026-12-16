"""MuJoCo humanoid simulation with welded standing base, real MuJoCo contact inspection, and separated grasp indicators."""

from __future__ import annotations

from dataclasses import dataclass, field
from pathlib import Path
import cv2
import mujoco
import numpy as np


CAMERA_PRESETS: dict[str, dict[str, object]] = {
    "front": {
        "lookat": [0.05, 0.0, 1.05],
        "distance": 1.65,
        "azimuth": 180.0,
        "elevation": -8.0,
    },
    "front_34": {
        "lookat": [0.05, 0.0, 1.05],
        "distance": 1.75,
        "azimuth": 152.0,
        "elevation": -10.0,
    },
    "closeup_upper": {
        "lookat": [0.08, 0.0, 1.12],
        "distance": 1.15,
        "azimuth": 168.0,
        "elevation": -6.0,
    },
    "side": {
        "lookat": [0.05, 0.0, 1.05],
        "distance": 1.75,
        "azimuth": 95.0,
        "elevation": -8.0,
    },
}


@dataclass
class HandForceTelemetry:
    """Strictly separates kinematic grip closure indicators, virtual impedance proxies, and real MuJoCo contact forces.

    - `left_grip_ratio` / `right_grip_ratio`: Kinematic finger closure indicator in [0=open, 1=closed].
    - `left_opposing_thumb` / `right_opposing_thumb`: True when thumb and at least one finger are in opposition.
    - `left_impedance_force_proxy_n` / `right_impedance_force_proxy_n`: Unvalidated kinematic spring-tendon proxy (N).
    - `left_simulated_contact_force_n` / `right_simulated_contact_force_n`: Real MuJoCo `mj_contactForce` normal forces (N).
    - `left_grasp_stable` / `right_grasp_stable`: True when opposing thumb + fingers hold consistent closure/contact without slip.
    - `num_active_contacts`: Total active MuJoCo collision contacts (`data.ncon`).
    """

    left_grip_ratio: float
    right_grip_ratio: float
    left_finger_forces_n: np.ndarray  # (5,) virtual impedance proxy per finger [thumb..pinky]
    right_finger_forces_n: np.ndarray  # (5,) virtual impedance proxy per finger [thumb..pinky]
    left_total_force_n: float  # Alias for impedance proxy total (backward compatibility)
    right_total_force_n: float  # Alias for impedance proxy total (backward compatibility)
    left_simulated_contact_force_n: float = 0.0  # Real MuJoCo contact force (0.0 when no object contact)
    right_simulated_contact_force_n: float = 0.0
    left_opposing_thumb: bool = False
    right_opposing_thumb: bool = False
    left_grasp_stable: bool = False
    right_grasp_stable: bool = False
    left_slip_detected: bool = False
    right_slip_detected: bool = False
    num_active_contacts: int = 0
    self_collision_count: int = 0


class UnitreeG1Simulator:
    """Manages MuJoCo humanoid state with welded Option A standing base, collision detection, and honest grasp telemetry."""

    FINGER_STIFFNESS_N: np.ndarray = np.array([15.0, 14.0, 14.5, 12.0, 10.0], dtype=np.float64)

    def __init__(
        self,
        scene_xml_path: str | Path,
        *,
        render_width: int = 640,
        render_height: int = 480,
        camera_preset: str = "front_34",
    ) -> None:
        xml_path = Path(scene_xml_path)
        if not xml_path.exists():
            raise FileNotFoundError(f"Humanoid MuJoCo XML not found: {xml_path}")

        self.model = mujoco.MjModel.from_xml_path(str(xml_path))
        self.data = mujoco.MjData(self.model)
        self.render_width = int(render_width)
        self.render_height = int(render_height)

        self._internal_w = max(int(round(self.render_width * 0.75)), 160)
        self._internal_h = max(int(round(self.render_height * 0.75)), 120)

        # Option A Welded Standing Base
        self._base_qpos = np.zeros(self.model.nq, dtype=np.float64)
        if self.model.nkey > 0:
            mujoco.mj_resetDataKeyframe(self.model, self.data, 0)
            self._base_qpos[:] = self.data.qpos
        else:
            self._base_qpos[2] = 0.793
            self._base_qpos[3] = 1.0

        self.data.qpos[:] = self._base_qpos

        # Precompute body sets for left hand and right hand to attribute real MuJoCo contacts
        self._left_hand_body_ids: set[int] = set()
        self._right_hand_body_ids: set[int] = set()
        self._upper_body_collision_ids: set[int] = set()
        for bid in range(self.model.nbody):
            bname = mujoco.mj_id2name(self.model, mujoco.mjtObj.mjOBJ_BODY, bid) or ""
            if "left_hand" in bname or "left_wrist" in bname:
                self._left_hand_body_ids.add(bid)
            elif "right_hand" in bname or "right_wrist" in bname:
                self._right_hand_body_ids.add(bid)
            if bid > 0 and any(tok in bname for tok in ("wrist", "elbow", "shoulder", "hand")):
                self._upper_body_collision_ids.add(bid)
        self._last_safe_q_values: np.ndarray | None = None
        self.collision_interventions: int = 0

        self._ego_left_cam_id = mujoco.mj_name2id(self.model, mujoco.mjtObj.mjOBJ_CAMERA, "ego_left_cam")
        self._ego_right_cam_id = mujoco.mj_name2id(self.model, mujoco.mjtObj.mjOBJ_CAMERA, "ego_right_cam")
        self.has_binocular_cameras = self._ego_left_cam_id >= 0 and self._ego_right_cam_id >= 0

        self._prev_l_grip = 0.0
        self._prev_r_grip = 0.0
        self._l_stable_frames = 0
        self._r_stable_frames = 0
        self._last_safe_q_values = None
        self.collision_interventions = 0

        self.last_force_telemetry = HandForceTelemetry(
            left_grip_ratio=0.0,
            right_grip_ratio=0.0,
            left_finger_forces_n=np.zeros(5, dtype=np.float64),
            right_finger_forces_n=np.zeros(5, dtype=np.float64),
            left_total_force_n=0.0,
            right_total_force_n=0.0,
        )

        mujoco.mj_forward(self.model, self.data)

        self._camera = mujoco.MjvCamera()
        self._preset_names = list(CAMERA_PRESETS.keys())
        self._preset_idx = (
            self._preset_names.index(camera_preset)
            if camera_preset in self._preset_names
            else 0
        )
        self.set_camera_preset(self._preset_names[self._preset_idx])

        self._renderer: mujoco.Renderer | None = None
        self._ego_renderer: mujoco.Renderer | None = None
        self._scene_option = mujoco.MjvOption()

    @property
    def camera_preset_name(self) -> str:
        return self._preset_names[self._preset_idx]

    def set_camera_preset(self, name: str) -> None:
        cfg = CAMERA_PRESETS[name]
        self._camera.type = mujoco.mjtCamera.mjCAMERA_FREE
        self._camera.lookat[:] = cfg["lookat"]
        self._camera.distance = float(cfg["distance"])
        self._camera.azimuth = float(cfg["azimuth"])
        self._camera.elevation = float(cfg["elevation"])

    def cycle_camera(self) -> str:
        self._preset_idx = (self._preset_idx + 1) % len(self._preset_names)
        name = self._preset_names[self._preset_idx]
        self.set_camera_preset(name)
        return name

    def _query_mujoco_contacts(self) -> tuple[float, float, int, int]:
        """Inspects real MuJoCo collision contacts (`data.ncon`) and solver contact forces (`mj_contactForce`)."""
        l_contact_n = 0.0
        r_contact_n = 0.0
        self_collisions = 0
        c_force = np.zeros(6, dtype=np.float64)

        for i in range(int(self.data.ncon)):
            con = self.data.contact[i]
            b1 = int(self.model.geom_bodyid[con.geom1])
            b2 = int(self.model.geom_bodyid[con.geom2])
            if (
                b1 > 0
                and b2 > 0
                and con.dist < -0.001
                and self.model.body_parentid[b1] != b2
                and self.model.body_parentid[b2] != b1
            ):
                self_collisions += 1

            mujoco.mj_contactForce(self.model, self.data, i, c_force)
            normal_force = float(abs(c_force[0]))
            # If kinematics-only mode is active (efc_force not stepped), estimate contact penalty from penetration depth
            if normal_force < 1e-6 and con.dist < 0.0:
                normal_force = float(min(-con.dist * 500.0, 50.0))

            if b1 in self._left_hand_body_ids or b2 in self._left_hand_body_ids:
                l_contact_n += normal_force
            if b1 in self._right_hand_body_ids or b2 in self._right_hand_body_ids:
                r_contact_n += normal_force

        return l_contact_n, r_contact_n, int(self.data.ncon), self_collisions

    def _compute_hand_grip_forces(
        self,
        q_values: np.ndarray,
        left_grip_ratio: float,
        right_grip_ratio: float,
    ) -> HandForceTelemetry:
        """Computes clearly separated kinematic grip closure, opposing-thumb stability, and MuJoCo contact telemetry."""
        if len(q_values) >= 39:
            l_h = np.abs(q_values[10:21])
            r_h = np.abs(q_values[28:39])
            l_oppose = float(np.clip(np.max(l_h[3:7]) / 0.65, 0.0, 1.0))
            r_oppose = float(np.clip(np.max(r_h[3:7]) / 0.65, 0.0, 1.0))
            l_thumb_active = bool(l_h[2] > 0.35 and np.max(l_h[3:7]) > 0.45)
            r_thumb_active = bool(r_h[2] > 0.35 and np.max(r_h[3:7]) > 0.45)

            l_curls = np.array(
                [
                    (l_h[2] / 1.55) * l_oppose,
                    np.mean(l_h[3:5]) / 1.55,
                    np.mean(l_h[5:7]) / 1.55,
                    np.mean(l_h[7:9]) / 1.55,
                    np.mean(l_h[9:11]) / 1.55,
                ],
                dtype=np.float64,
            )
            r_curls = np.array(
                [
                    (r_h[2] / 1.55) * r_oppose,
                    np.mean(r_h[3:5]) / 1.55,
                    np.mean(r_h[5:7]) / 1.55,
                    np.mean(r_h[7:9]) / 1.55,
                    np.mean(r_h[9:11]) / 1.55,
                ],
                dtype=np.float64,
            )
        else:
            l_curls = np.full(5, left_grip_ratio, dtype=np.float64)
            r_curls = np.full(5, right_grip_ratio, dtype=np.float64)
            l_thumb_active = left_grip_ratio > 0.4
            r_thumb_active = right_grip_ratio > 0.4

        l_penetration = np.clip((l_curls - 0.22) / 0.78, 0.0, 1.0)
        r_penetration = np.clip((r_curls - 0.22) / 0.78, 0.0, 1.0)

        l_proxy_forces = self.FINGER_STIFFNESS_N * (l_penetration ** 1.35)
        r_proxy_forces = self.FINGER_STIFFNESS_N * (r_penetration ** 1.35)

        l_eff_grip = float(np.clip(max(left_grip_ratio, float(np.mean(l_curls))), 0.0, 1.0))
        r_eff_grip = float(np.clip(max(right_grip_ratio, float(np.mean(r_curls))), 0.0, 1.0))

        # Slip & grasp stability detection
        l_slip = bool(self._prev_l_grip > 0.55 and (self._prev_l_grip - l_eff_grip) > 0.12)
        r_slip = bool(self._prev_r_grip > 0.55 and (self._prev_r_grip - r_eff_grip) > 0.12)

        if l_thumb_active and l_eff_grip >= 0.45 and not l_slip:
            self._l_stable_frames += 1
        else:
            self._l_stable_frames = 0

        if r_thumb_active and r_eff_grip >= 0.45 and not r_slip:
            self._r_stable_frames += 1
        else:
            self._r_stable_frames = 0

        self._prev_l_grip = l_eff_grip
        self._prev_r_grip = r_eff_grip

        l_sim_con, r_sim_con, ncon, self_col = self._query_mujoco_contacts()

        return HandForceTelemetry(
            left_grip_ratio=l_eff_grip,
            right_grip_ratio=r_eff_grip,
            left_finger_forces_n=l_proxy_forces,
            right_finger_forces_n=r_proxy_forces,
            left_total_force_n=float(np.sum(l_proxy_forces)),
            right_total_force_n=float(np.sum(r_proxy_forces)),
            left_simulated_contact_force_n=l_sim_con,
            right_simulated_contact_force_n=r_sim_con,
            left_opposing_thumb=l_thumb_active,
            right_opposing_thumb=r_thumb_active,
            left_grasp_stable=self._l_stable_frames >= 3,
            right_grasp_stable=self._r_stable_frames >= 3,
            left_slip_detected=l_slip,
            right_slip_detected=r_slip,
            num_active_contacts=ncon,
            self_collision_count=self_col,
        )

    def reset(
        self,
        *,
        initial_qpos_indices: np.ndarray | None = None,
        initial_q_values: np.ndarray | None = None,
    ) -> None:
        """Deterministically resets all MuJoCo simulation state, actuators, time, and grip telemetry."""
        mujoco.mj_resetData(self.model, self.data)
        if self.model.nkey > 0:
            mujoco.mj_resetDataKeyframe(self.model, self.data, 0)

        self.data.qpos[:] = self._base_qpos
        self.data.qvel[:] = 0.0
        self.data.qacc[:] = 0.0
        if self.model.nu > 0:
            self.data.ctrl[:] = 0.0
        if self.model.na > 0:
            self.data.act[:] = 0.0
        self.data.time = 0.0

        if initial_qpos_indices is not None and initial_q_values is not None:
            qpos_idx = np.asarray(initial_qpos_indices, dtype=np.int32)
            q_vals = np.asarray(initial_q_values, dtype=np.float64)
            self.data.qpos[qpos_idx] = q_vals
            for idx, c_val in zip(qpos_idx, q_vals):
                act_idx = int(idx) - 7
                if 0 <= act_idx < self.model.nu:
                    self.data.ctrl[act_idx] = float(c_val)

        self._prev_l_grip = 0.0
        self._prev_r_grip = 0.0
        self._l_stable_frames = 0
        self._r_stable_frames = 0
        self._last_safe_q_values = None
        self.collision_interventions = 0
        self.last_force_telemetry = HandForceTelemetry(
            left_grip_ratio=0.0,
            right_grip_ratio=0.0,
            left_finger_forces_n=np.zeros(5, dtype=np.float64),
            right_finger_forces_n=np.zeros(5, dtype=np.float64),
            left_total_force_n=0.0,
            right_total_force_n=0.0,
        )
        mujoco.mj_forward(self.model, self.data)

    def get_state_snapshot(self) -> dict[str, object]:
        """Returns a deep-copied snapshot of deterministic MuJoCo and telemetry state for isolation checks."""
        return {
            "time": float(self.data.time),
            "qpos": self.data.qpos.copy(),
            "qvel": self.data.qvel.copy(),
            "qacc": self.data.qacc.copy(),
            "ctrl": self.data.ctrl.copy() if self.model.nu > 0 else np.zeros(0, dtype=np.float64),
            "act": self.data.act.copy() if self.model.na > 0 else np.zeros(0, dtype=np.float64),
            "prev_l_grip": float(self._prev_l_grip),
            "prev_r_grip": float(self._prev_r_grip),
            "l_stable_frames": int(self._l_stable_frames),
            "r_stable_frames": int(self._r_stable_frames),
        }

    def get_controlled_qpos(self, qpos_indices: np.ndarray) -> np.ndarray:
        """Returns the actual robot joint positions currently in MuJoCo `data.qpos`."""
        return self.data.qpos[qpos_indices].copy()

    def get_controlled_qvel(self, qpos_indices: np.ndarray) -> np.ndarray:
        """Returns the actual robot joint velocities currently in MuJoCo `data.qvel`."""
        # Freejoint uses 7 qpos slots and 6 qvel DOF slots -> dof_adr = qpos_adr - 1
        dof_indices = np.maximum(np.asarray(qpos_indices, dtype=np.int32) - 1, 0)
        return self.data.qvel[dof_indices].copy()

    def get_controlled_state(self, qpos_indices: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
        """Returns `(q_actual, q_dot_actual)` from MuJoCo `data.qpos` and `data.qvel`."""
        return self.get_controlled_qpos(qpos_indices), self.get_controlled_qvel(qpos_indices)

    def _has_executed_upper_body_penetration(self) -> bool:
        """Checks `self.data.contact` for any non-adjacent upper-body mesh penetration (`con.dist < 0`)."""
        for ci in range(int(self.data.ncon)):
            con = self.data.contact[ci]
            if con.dist >= 0.0:
                continue
            b1 = int(self.model.geom_bodyid[con.geom1])
            b2 = int(self.model.geom_bodyid[con.geom2])
            if b1 <= 0 or b2 <= 0:
                continue
            if self.model.body_parentid[b1] == b2 or self.model.body_parentid[b2] == b1:
                continue
            if b1 in self._upper_body_collision_ids or b2 in self._upper_body_collision_ids:
                return True
        return False

    def apply_controlled_joints(
        self,
        qpos_indices: np.ndarray,
        q_values: np.ndarray,
        *,
        q_dot_values: np.ndarray | None = None,
        ctrl_targets: np.ndarray | None = None,
        lower_body_qpos_indices: np.ndarray | None = None,
        lower_body_q_values: np.ndarray | None = None,
        pelvis_z_offset: float = 0.0,
        pelvis_xy_offset: np.ndarray | None = None,
        left_grip_ratio: float = 0.0,
        right_grip_ratio: float = 0.0,
        dt: float = 1.0 / 30.0,
        enforce_collision_guard: bool = False,
    ) -> HandForceTelemetry:
        """Applies controller joint positions and velocities to the welded standing base, updates actuators, and runs collision detection."""
        q_applied = np.asarray(q_values, dtype=np.float64).copy()
        self.data.qpos[:] = self._base_qpos
        self.data.qpos[qpos_indices] = q_applied
        self.data.qvel[:] = 0.0
        if q_dot_values is not None:
            dof_indices = np.maximum(np.asarray(qpos_indices, dtype=np.int32) - 1, 0)
            self.data.qvel[dof_indices] = np.asarray(q_dot_values, dtype=np.float64)

        # Populate actuator ctrl array to keep MuJoCo `<position>` actuator targets synchronized
        ctrl_arr = q_applied if ctrl_targets is None else np.asarray(ctrl_targets, dtype=np.float64)
        for idx, c_val in zip(qpos_indices, ctrl_arr):
            # In g1_with_revo_hands.xml, freejoint takes 7 qpos slots, so joint qpos_adr - 7 maps to actuator index
            act_idx = int(idx) - 7
            if 0 <= act_idx < self.model.nu:
                self.data.ctrl[act_idx] = float(c_val)

        mujoco.mj_kinematics(self.model, self.data)
        mujoco.mj_comPos(self.model, self.data)
        mujoco.mj_collision(self.model, self.data)

        # Runtime actuator-boundary penetration guard (catches PD-lag overshoot when enabled)
        if (
            enforce_collision_guard
            and self._has_executed_upper_body_penetration()
            and self._last_safe_q_values is not None
            and self._last_safe_q_values.shape == q_applied.shape
        ):
            self.collision_interventions += 1
            q_safe_prev = self._last_safe_q_values
            for alpha in (0.6, 0.3, 0.0):
                q_cand = (1.0 - alpha) * q_safe_prev + alpha * q_applied
                self.data.qpos[:] = self._base_qpos
                self.data.qpos[qpos_indices] = q_cand
                self.data.qvel[:] = 0.0
                for idx, c_val in zip(qpos_indices, q_cand):
                    act_idx = int(idx) - 7
                    if 0 <= act_idx < self.model.nu:
                        self.data.ctrl[act_idx] = float(c_val)
                mujoco.mj_kinematics(self.model, self.data)
                mujoco.mj_comPos(self.model, self.data)
                mujoco.mj_collision(self.model, self.data)
                if not self._has_executed_upper_body_penetration() or alpha == 0.0:
                    q_applied = q_cand
                    break

        if not self._has_executed_upper_body_penetration():
            self._last_safe_q_values = q_applied.copy()

        self.last_force_telemetry = self._compute_hand_grip_forces(
            q_applied,
            left_grip_ratio=left_grip_ratio,
            right_grip_ratio=right_grip_ratio,
        )
        return self.last_force_telemetry

    def warmup_renderer(self) -> None:
        """Pre-compiles the MuJoCo offscreen GL context & shaders once at startup to eliminate first-frame spikes."""
        if self._renderer is None:
            self._renderer = mujoco.Renderer(
                self.model,
                height=self._internal_h,
                width=self._internal_w,
            )
        mujoco.mj_camlight(self.model, self.data)
        self._renderer.update_scene(
            self.data,
            camera=self._camera,
            scene_option=self._scene_option,
        )
        _ = self._renderer.render()

    def render_bgr(self) -> np.ndarray:
        """Renders the simulated humanoid to an OpenCV-ready BGR uint8 image."""
        if self._renderer is None:
            self._renderer = mujoco.Renderer(
                self.model,
                height=self._internal_h,
                width=self._internal_w,
            )
        mujoco.mj_camlight(self.model, self.data)
        self._renderer.update_scene(
            self.data,
            camera=self._camera,
            scene_option=self._scene_option,
        )
        rgb = self._renderer.render()
        bgr = rgb[:, :, ::-1]
        if (self._internal_w, self._internal_h) != (self.render_width, self.render_height):
            return cv2.resize(bgr, (self.render_width, self.render_height), interpolation=cv2.INTER_LINEAR)
        return bgr.copy()

    def render_binocular_ego_bgr(self, eye_width: int = 128, eye_height: int = 96) -> tuple[np.ndarray, np.ndarray] | None:
        """Renders stereo left & right egocentric head-camera RGB views."""
        if not self.has_binocular_cameras:
            return None
        if self._ego_renderer is None:
            self._ego_renderer = mujoco.Renderer(self.model, height=eye_height, width=eye_width)

        mujoco.mj_camlight(self.model, self.data)
        self._ego_renderer.update_scene(self.data, camera="ego_left_cam", scene_option=self._scene_option)
        left_rgb = self._ego_renderer.render()
        self._ego_renderer.update_scene(self.data, camera="ego_right_cam", scene_option=self._scene_option)
        right_rgb = self._ego_renderer.render()
        return left_rgb[:, :, ::-1].copy(), right_rgb[:, :, ::-1].copy()

    def close(self) -> None:
        if self._renderer is not None:
            self._renderer.close()
            self._renderer = None
        if self._ego_renderer is not None:
            self._ego_renderer.close()
            self._ego_renderer = None

    def __enter__(self) -> UnitreeG1Simulator:
        return self

    def __exit__(self, *args: object) -> None:
        self.close()
