"""Homogeneous 4x4 SE(3) coordinate transformations and multi-frame kinematic tree (meters & radians)."""

from __future__ import annotations

from dataclasses import dataclass
import math

import mujoco
import numpy as np

from perception.perception_types import CameraExtrinsics


def _validate_rotation(rot: np.ndarray) -> np.ndarray:
    r = np.asarray(rot, dtype=np.float64).reshape(3, 3)
    if not np.all(np.isfinite(r)):
        raise ValueError("Non-finite rotation matrix")
    err = float(np.max(np.abs(r.T @ r - np.eye(3))))
    if err > 1e-3:
        raise ValueError(f"Rotation matrix is not orthonormal (max error {err:.5f})")
    return r


@dataclass(frozen=True)
class Transform3D:
    """SE(3) rigid transform mapping points in `source_frame` into `target_frame` (`p_target = T @ p_source`)."""

    target_frame: str
    source_frame: str
    matrix: np.ndarray  # (4, 4) float64

    def __post_init__(self) -> None:
        m = np.asarray(self.matrix, dtype=np.float64)
        if m.shape != (4, 4) or not np.all(np.isfinite(m)):
            raise ValueError(f"Invalid SE(3) matrix shape/values: {m.shape}")
        _validate_rotation(m[:3, :3])

    @classmethod
    def identity(cls, target_frame: str, source_frame: str) -> Transform3D:
        return cls(target_frame=target_frame, source_frame=source_frame, matrix=np.eye(4, dtype=np.float64))

    @classmethod
    def from_Rt(
        cls,
        target_frame: str,
        source_frame: str,
        rotation: np.ndarray,
        translation_m: np.ndarray | tuple[float, float, float],
    ) -> Transform3D:
        m = np.eye(4, dtype=np.float64)
        m[:3, :3] = _validate_rotation(np.asarray(rotation, dtype=np.float64))
        t = np.asarray(translation_m, dtype=np.float64).reshape(3)
        if not np.all(np.isfinite(t)):
            raise ValueError("Non-finite translation vector")
        m[:3, 3] = t
        return cls(target_frame=target_frame, source_frame=source_frame, matrix=m)

    @classmethod
    def from_euler_xyz(
        cls,
        target_frame: str,
        source_frame: str,
        translation_m: tuple[float, float, float],
        rpy_rad: tuple[float, float, float],
    ) -> Transform3D:
        roll, pitch, yaw = [float(a) for a in rpy_rad]
        cr, sr = math.cos(roll), math.sin(roll)
        cp, sp = math.cos(pitch), math.sin(pitch)
        cy, sy = math.cos(yaw), math.sin(yaw)
        rx = np.array([[1, 0, 0], [0, cr, -sr], [0, sr, cr]], dtype=np.float64)
        ry = np.array([[cp, 0, sp], [0, 1, 0], [-sp, 0, cp]], dtype=np.float64)
        rz = np.array([[cy, -sy, 0], [sy, cy, 0], [0, 0, 1]], dtype=np.float64)
        return cls.from_Rt(target_frame, source_frame, rz @ ry @ rx, translation_m)

    @property
    def rotation(self) -> np.ndarray:
        return self.matrix[:3, :3].copy()

    @property
    def translation_m(self) -> np.ndarray:
        return self.matrix[:3, 3].copy()

    def inverse(self) -> Transform3D:
        r_t = self.matrix[:3, :3].T
        t = self.matrix[:3, 3]
        inv_m = np.eye(4, dtype=np.float64)
        inv_m[:3, :3] = r_t
        inv_m[:3, 3] = -(r_t @ t)
        return Transform3D(
            target_frame=self.source_frame,
            source_frame=self.target_frame,
            matrix=inv_m,
        )

    def compose(self, other: Transform3D) -> Transform3D:
        if self.source_frame != other.target_frame:
            raise ValueError(
                f"Incompatible frame composition: ({self.target_frame}<-{self.source_frame}) * "
                f"({other.target_frame}<-{other.source_frame})"
            )
        return Transform3D(
            target_frame=self.target_frame,
            source_frame=other.source_frame,
            matrix=self.matrix @ other.matrix,
        )

    def transform_point(self, point_m: np.ndarray | tuple[float, float, float]) -> np.ndarray:
        p = np.asarray(point_m, dtype=np.float64).reshape(3)
        return (self.matrix[:3, :3] @ p) + self.matrix[:3, 3]

    def transform_points(self, points_m: np.ndarray) -> np.ndarray:
        pts = np.asarray(points_m, dtype=np.float64).reshape(-1, 3)
        return (pts @ self.matrix[:3, :3].T) + self.matrix[:3, 3]


# Standard OpenGL camera (+X right, +Y up, -Z forward) <-> OpenCV optical (+X right, +Y down, +Z forward).
T_CAM_GL_FROM_CAM_OPTICAL = Transform3D.from_Rt(
    "camera_gl",
    "camera_optical",
    np.diag([1.0, -1.0, -1.0]),
    (0.0, 0.0, 0.0),
)


class TransformTree:
    """Stores transforms relative to `world` across robot_base, torso, arms, camera_gl, and camera_optical."""

    def __init__(self) -> None:
        self._world_from_frame: dict[str, Transform3D] = {
            "world": Transform3D.identity("world", "world"),
        }

    def set_world_transform(self, tf_world_from_frame: Transform3D) -> None:
        if tf_world_from_frame.target_frame != "world":
            raise ValueError("TransformTree entries must have target_frame='world'")
        self._world_from_frame[tf_world_from_frame.source_frame] = tf_world_from_frame

    def set_camera_extrinsics(self, extrinsics: CameraExtrinsics) -> None:
        tf_world_cam_gl = Transform3D.from_Rt(
            "world",
            "camera_gl",
            extrinsics.rotation_matrix(),
            extrinsics.position_vector(),
        )
        self.set_world_transform(tf_world_cam_gl)
        self.set_world_transform(tf_world_cam_gl.compose(T_CAM_GL_FROM_CAM_OPTICAL))

    @classmethod
    def from_mujoco(
        cls,
        model: mujoco.MjModel,
        data: mujoco.MjData,
        *,
        extrinsics: CameraExtrinsics | None = None,
    ) -> TransformTree:
        tree = cls()
        frame_body_map = {
            "robot_base": "pelvis",
            "robot_torso": "torso_link",
            "left_arm": "left_shoulder_pitch_link",
            "right_arm": "right_shoulder_pitch_link",
        }
        for frame_id, body_name in frame_body_map.items():
            bid = mujoco.mj_name2id(model, mujoco.mjtObj.mjOBJ_BODY, body_name)
            if bid >= 0:
                tree.set_world_transform(
                    Transform3D.from_Rt(
                        "world",
                        frame_id,
                        data.xmat[bid].reshape(3, 3),
                        data.xpos[bid],
                    )
                )
        if extrinsics is not None:
            tree.set_camera_extrinsics(extrinsics)
        return tree

    def get_transform(self, target_frame: str, source_frame: str) -> Transform3D:
        if source_frame not in self._world_from_frame:
            raise KeyError(f"Unknown source frame {source_frame!r}")
        if target_frame not in self._world_from_frame:
            raise KeyError(f"Unknown target frame {target_frame!r}")
        tf_w_s = self._world_from_frame[source_frame]
        tf_t_w = self._world_from_frame[target_frame].inverse()
        return tf_t_w.compose(tf_w_s)
