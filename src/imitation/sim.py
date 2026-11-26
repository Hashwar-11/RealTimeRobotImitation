"""MuJoCo humanoid simulation with PD motor dynamics and binocular egocentric vision."""

from __future__ import annotations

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


class UnitreeG1Simulator:
    """Manages MuJoCo humanoid state, PD motor dynamics, whole-body balance, and binocular head vision."""

    def __init__(
        self,
        scene_xml_path: str | Path,
        *,
        render_width: int = 640,
        render_height: int = 480,
        camera_preset: str = "front_34",
        pd_dynamics: bool = True,
        natural_freq_hz: float = 7.5,
    ) -> None:
        xml_path = Path(scene_xml_path)
        if not xml_path.exists():
            raise FileNotFoundError(f"Humanoid MuJoCo XML not found: {xml_path}")

        self.model = mujoco.MjModel.from_xml_path(str(xml_path))
        self.data = mujoco.MjData(self.model)
        self.render_width = int(render_width)
        self.render_height = int(render_height)
        self.pd_dynamics = bool(pd_dynamics)
        self.omega = float(2.0 * np.pi * natural_freq_hz)

        # Render internally at 75% resolution and upscale for ~2x faster CPU/EGL offscreen rendering
        self._internal_w = max(int(round(self.render_width * 0.75)), 160)
        self._internal_h = max(int(round(self.render_height * 0.75)), 120)

        # Initialize standing base pose
        self._base_qpos = np.zeros(self.model.nq, dtype=np.float64)
        if self.model.nkey > 0:
            mujoco.mj_resetDataKeyframe(self.model, self.data, 0)
            self._base_qpos[:] = self.data.qpos
        else:
            self._base_qpos[2] = 0.793
            self._base_qpos[3] = 1.0

        self.data.qpos[:] = self._base_qpos
        self._q_curr = self._base_qpos.copy()
        self._q_vel = np.zeros(self.model.nq, dtype=np.float64)
        self._initialized_pd = False

        # Binocular egocentric camera IDs (HumanPlus HIT stereo head cameras)
        self._ego_left_cam_id = mujoco.mj_name2id(self.model, mujoco.mjtObj.mjOBJ_CAMERA, "ego_left_cam")
        self._ego_right_cam_id = mujoco.mj_name2id(self.model, mujoco.mjtObj.mjOBJ_CAMERA, "ego_right_cam")
        self.has_binocular_cameras = self._ego_left_cam_id >= 0 and self._ego_right_cam_id >= 0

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

    def apply_controlled_joints(
        self,
        qpos_indices: np.ndarray,
        q_values: np.ndarray,
        *,
        lower_body_qpos_indices: np.ndarray | None = None,
        lower_body_q_values: np.ndarray | None = None,
        pelvis_z_offset: float = 0.0,
        pelvis_xy_offset: np.ndarray | None = None,
        dt: float = 1.0 / 30.0,
    ) -> None:
        """Applies 51-DoF whole-body targets + root translation via critically-damped PD motor dynamics."""
        q_target_full = self._base_qpos.copy()
        q_target_full[qpos_indices] = q_values

        if lower_body_qpos_indices is not None and lower_body_q_values is not None:
            if len(lower_body_qpos_indices) == len(lower_body_q_values):
                q_target_full[lower_body_qpos_indices] = lower_body_q_values
        if pelvis_xy_offset is not None and len(pelvis_xy_offset) == 2:
            q_target_full[0] = self._base_qpos[0] + float(pelvis_xy_offset[0])
            q_target_full[1] = self._base_qpos[1] + float(pelvis_xy_offset[1])
        q_target_full[2] = self._base_qpos[2] + float(pelvis_z_offset)

        if not self.pd_dynamics or not self._initialized_pd:
            self._q_curr[:] = q_target_full
            self._q_vel[:] = 0.0
            self._initialized_pd = True
        else:
            sub_steps = 4
            sub_dt = min(max(float(dt), 1e-3), 0.08) / sub_steps
            w = self.omega
            w2 = w * w
            for _ in range(sub_steps):
                err = q_target_full - self._q_curr
                acc = w2 * err - (2.0 * w) * self._q_vel
                self._q_vel += acc * sub_dt
                self._q_curr += self._q_vel * sub_dt

            quat_norm = float(np.linalg.norm(self._q_curr[3:7]))
            if quat_norm > 1e-6:
                self._q_curr[3:7] /= quat_norm

        self.data.qpos[:] = self._q_curr
        self.data.qvel[:] = 0.0
        mujoco.mj_kinematics(self.model, self.data)
        mujoco.mj_comPos(self.model, self.data)
        mujoco.mj_camlight(self.model, self.data)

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
        """Renders stereo left & right egocentric head-camera RGB views (HumanPlus HIT binocular vision)."""
        if not self.has_binocular_cameras:
            return None
        if self._ego_renderer is None:
            self._ego_renderer = mujoco.Renderer(self.model, height=eye_height, width=eye_width)

        self._ego_renderer.update_scene(self.data, camera="ego_left_cam", scene_option=self._scene_option)
        left_rgb = self._ego_renderer.render()
        self._ego_renderer.update_scene(self.data, camera="ego_right_cam", scene_option=self._scene_option)
        right_rgb = self._ego_renderer.render()
        return left_rgb[:, :, ::-1].copy(), right_rgb[:, :, ::-1].copy()

    def extract_ego_visual_embedding(self, stereo_pair: tuple[np.ndarray, np.ndarray] | None = None) -> np.ndarray:
        """Extracts a compact 48-D stereo visual feature token for HIT policy."""
        feat = np.zeros(48, dtype=np.float64)
        if stereo_pair is not None:
            l_bgr, r_bgr = stereo_pair
            l_grid = cv2.resize(l_bgr, (4, 2), interpolation=cv2.INTER_AREA).astype(np.float64) / 255.0
            r_grid = cv2.resize(r_bgr, (4, 2), interpolation=cv2.INTER_AREA).astype(np.float64) / 255.0
            feat[:24] = l_grid.reshape(-1)
            feat[24:48] = r_grid.reshape(-1)
        return feat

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
