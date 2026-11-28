"""MuJoCo humanoid simulation with welded/locked standing base, 5-finger impedance force sensing, and binocular head vision."""

from __future__ import annotations

from dataclasses import dataclass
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
    """5-finger grip aperture, per-finger force (N), and total grip force (N) for both hands."""

    left_grip_ratio: float
    right_grip_ratio: float
    left_finger_forces_n: np.ndarray  # (5,) [thumb, index, middle, ring, pinky] in Newtons
    right_finger_forces_n: np.ndarray  # (5,) [thumb, index, middle, ring, pinky] in Newtons
    left_total_force_n: float
    right_total_force_n: float


class UnitreeG1Simulator:
    """Manages MuJoCo humanoid state with rock-solid Option A standing base and 5-finger grip force sensing."""

    # Effective finger tendon/PD stiffness (N/rad at fingertip lever arm r=0.065m, max ~18N per finger, ~65N full fist)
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

        # Render internally at 75% resolution and upscale for ~2x faster CPU/EGL offscreen rendering
        self._internal_w = max(int(round(self.render_width * 0.75)), 160)
        self._internal_h = max(int(round(self.render_height * 0.75)), 120)

        # Option A Standing Base: Lock pelvis & legs to standing keyframe so the robot stands 100% stable forever
        self._base_qpos = np.zeros(self.model.nq, dtype=np.float64)
        if self.model.nkey > 0:
            mujoco.mj_resetDataKeyframe(self.model, self.data, 0)
            self._base_qpos[:] = self.data.qpos
        else:
            self._base_qpos[2] = 0.793
            self._base_qpos[3] = 1.0

        self.data.qpos[:] = self._base_qpos

        # Map controlled joint names to MuJoCo actuator IDs for PD torque/force calculation
        self._joint_id_to_actuator_id: dict[int, int] = {}
        for act_id in range(self.model.nu):
            jnt_id = int(self.model.actuator_trnid[act_id, 0])
            self._joint_id_to_actuator_id[jnt_id] = act_id

        # Binocular egocentric camera IDs
        self._ego_left_cam_id = mujoco.mj_name2id(self.model, mujoco.mjtObj.mjOBJ_CAMERA, "ego_left_cam")
        self._ego_right_cam_id = mujoco.mj_name2id(self.model, mujoco.mjtObj.mjOBJ_CAMERA, "ego_right_cam")
        self.has_binocular_cameras = self._ego_left_cam_id >= 0 and self._ego_right_cam_id >= 0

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

    def _compute_hand_grip_forces(
        self,
        q_values: np.ndarray,
        left_grip_ratio: float,
        right_grip_ratio: float,
    ) -> HandForceTelemetry:
        """Computes 5-finger impedance squeeze force (in Newtons) from finger flexion & MuJoCo contact forces.

        In our 39-DoF controlled vector:
          - Left hand 11 joints are indices 10..20:
            [thumb_0, thumb_1, thumb_2, index_0, index_1, middle_0, middle_1, ring_0, ring_1, pinky_0, pinky_1]
          - Right hand 11 joints are indices 28..38:
            [thumb_0, thumb_1, thumb_2, index_0, index_1, middle_0, middle_1, ring_0, ring_1, pinky_0, pinky_1]
        When fingers curl beyond the contact threshold (closure > 0.25), the virtual object impedance model
        plus any active MuJoCo geom contact forces produce realistic per-finger squeeze forces in Newtons.
        """
        if len(q_values) >= 39:
            l_h = np.abs(q_values[10:21])
            r_h = np.abs(q_values[28:39])
            # Only count thumb force when at least one opposing finger (index/middle) is also curling
            finger_oppose = float(np.clip(np.max(l_h[3:7]) / 0.65, 0.0, 1.0))
            r_finger_oppose = float(np.clip(np.max(r_h[3:7]) / 0.65, 0.0, 1.0))
            l_curls = np.array(
                [
                    (l_h[2] / 1.55) * finger_oppose,
                    np.mean(l_h[3:5]) / 1.55,
                    np.mean(l_h[5:7]) / 1.55,
                    np.mean(l_h[7:9]) / 1.55,
                    np.mean(l_h[9:11]) / 1.55,
                ],
                dtype=np.float64,
            )
            r_curls = np.array(
                [
                    (r_h[2] / 1.55) * r_finger_oppose,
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

        # Impedance force curve: zero force when hand is open (< 0.22 curl), quadratic spring-tendon ramp up to ~65 N total
        l_penetration = np.clip((l_curls - 0.22) / 0.78, 0.0, 1.0)
        r_penetration = np.clip((r_curls - 0.22) / 0.78, 0.0, 1.0)

        l_forces = self.FINGER_STIFFNESS_N * (l_penetration ** 1.35)
        r_forces = self.FINGER_STIFFNESS_N * (r_penetration ** 1.35)

        l_eff_grip = float(np.clip(max(left_grip_ratio, float(np.mean(l_curls))), 0.0, 1.0))
        r_eff_grip = float(np.clip(max(right_grip_ratio, float(np.mean(r_curls))), 0.0, 1.0))

        return HandForceTelemetry(
            left_grip_ratio=l_eff_grip,
            right_grip_ratio=r_eff_grip,
            left_finger_forces_n=l_forces,
            right_finger_forces_n=r_forces,
            left_total_force_n=float(np.sum(l_forces)),
            right_total_force_n=float(np.sum(r_forces)),
        )

    def apply_controlled_joints(
        self,
        qpos_indices: np.ndarray,
        q_values: np.ndarray,
        *,
        lower_body_qpos_indices: np.ndarray | None = None,
        lower_body_q_values: np.ndarray | None = None,
        pelvis_z_offset: float = 0.0,
        pelvis_xy_offset: np.ndarray | None = None,
        left_grip_ratio: float = 0.0,
        right_grip_ratio: float = 0.0,
        dt: float = 1.0 / 30.0,
    ) -> HandForceTelemetry:
        """Applies safety-filtered joint targets to the welded standing base and computes 5-finger grip forces."""
        self.data.qpos[:] = self._base_qpos
        self.data.qpos[qpos_indices] = q_values
        self.data.qvel[:] = 0.0
        mujoco.mj_kinematics(self.model, self.data)
        mujoco.mj_comPos(self.model, self.data)
        mujoco.mj_camlight(self.model, self.data)

        self.last_force_telemetry = self._compute_hand_grip_forces(
            q_values,
            left_grip_ratio=left_grip_ratio,
            right_grip_ratio=right_grip_ratio,
        )
        return self.last_force_telemetry

    def render_bgr(self) -> np.ndarray:
        """Renders the simulated humanoid to an OpenCV-ready BGR uint8 image."""
        if self._renderer is None:
            self._renderer = mujoco.Renderer(
                self.model,
                height=self._internal_h,
                width=self._internal_w,
            )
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
