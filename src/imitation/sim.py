"""MuJoCo Unitree G1 simulation wrapper and offscreen RGB renderer."""

from __future__ import annotations

from pathlib import Path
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
    """Manages MuJoCo Unitree G1 model state, kinematics, and offscreen rendering."""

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
            raise FileNotFoundError(f"Unitree G1 MuJoCo XML not found: {xml_path}")

        self.model = mujoco.MjModel.from_xml_path(str(xml_path))
        self.data = mujoco.MjData(self.model)
        self.render_width = int(render_width)
        self.render_height = int(render_height)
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

        # Ensure standing pose has valid bounds
        self.data.qpos[:] = self._base_qpos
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

    def apply_controlled_joints(self, qpos_indices: np.ndarray, q_values: np.ndarray) -> None:
        """Applies safety-filtered joint targets to the standing humanoid and updates kinematics."""
        self.data.qpos[:] = self._base_qpos
        self.data.qpos[qpos_indices] = q_values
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
            import cv2
            return cv2.resize(bgr, (self.render_width, self.render_height), interpolation=cv2.INTER_LINEAR)
        return bgr.copy()

    def close(self) -> None:
        if self._renderer is not None:
            self._renderer.close()
            self._renderer = None

    def __enter__(self) -> UnitreeG1Simulator:
        return self

    def __exit__(self, *args: object) -> None:
        self.close()
