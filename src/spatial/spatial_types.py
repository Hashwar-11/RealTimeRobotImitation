"""Typed spatial localization, pose, calibration, and workspace boundary schemas (all SI meters/radians)."""

from __future__ import annotations

from dataclasses import asdict, dataclass, field
from typing import Any

import numpy as np

from perception.perception_types import CameraExtrinsics, CameraIntrinsics


@dataclass(frozen=True)
class Pose3D:
    """3D pose in a named coordinate frame (`position_m` in meters, `rotation_matrix` in SO(3))."""

    frame_id: str
    position_m: tuple[float, float, float]
    rotation_matrix: tuple[
        tuple[float, float, float],
        tuple[float, float, float],
        tuple[float, float, float],
    ] = (
        (1.0, 0.0, 0.0),
        (0.0, 1.0, 0.0),
        (0.0, 0.0, 1.0),
    )

    def position_vector(self) -> np.ndarray:
        return np.asarray(self.position_m, dtype=np.float64)

    def rot_matrix(self) -> np.ndarray:
        return np.asarray(self.rotation_matrix, dtype=np.float64).reshape(3, 3)

    def to_dict(self) -> dict[str, Any]:
        return {
            "frame_id": self.frame_id,
            "position_m": [round(float(v), 5) for v in self.position_m],
            "rotation_matrix": [[round(float(x), 5) for x in r] for r in self.rotation_matrix],
        }


@dataclass(frozen=True)
class CameraCalibration:
    """Validated camera intrinsic & extrinsic calibration record."""

    camera_name: str
    intrinsics: CameraIntrinsics
    extrinsics: CameraExtrinsics | None = None
    calibrated: bool = False
    units: str = "meters"
    notes: str = ""

    def to_dict(self) -> dict[str, Any]:
        return {
            "camera_name": self.camera_name,
            "intrinsics": self.intrinsics.to_dict(),
            "extrinsics": self.extrinsics.to_dict() if self.extrinsics is not None else None,
            "calibrated": bool(self.calibrated),
            "units": self.units,
            "notes": self.notes,
        }


@dataclass(frozen=True)
class LocalizedObject:
    """Metric 3D localized object state with explicit depth provenance and uncertainty."""

    track_id: int
    object_class: str
    color: str
    position_world_m: tuple[float, float, float]
    position_base_m: tuple[float, float, float]
    dimensions_m: tuple[float, float, float]  # (width_y, depth_x, height_z) approximate bounds
    distance_from_base_m: float
    confidence: float
    localization_uncertainty_m: float
    timestamp_s: float
    metric_valid: bool
    depth_source: str  # "mujoco_depth" | "rgbd" | "stereo" | "monocular_approx"
    valid_point_count: int = 0
    support_surface: str | None = None
    reachable_hint: bool | None = None
    bbox_xyxy: tuple[float, float, float, float] = (0.0, 0.0, 0.0, 0.0)
    principal_axis_world: tuple[float, float, float] = (0.0, 0.0, 1.0)
    tilt_rad: float = 0.0

    def world_vector(self) -> np.ndarray:
        return np.asarray(self.position_world_m, dtype=np.float64)

    def base_vector(self) -> np.ndarray:
        return np.asarray(self.position_base_m, dtype=np.float64)

    def to_dict(self) -> dict[str, Any]:
        return {
            "track_id": int(self.track_id),
            "class": self.object_class,
            "color": self.color,
            "position_world_m": [round(float(v), 4) for v in self.position_world_m],
            "position_base_m": [round(float(v), 4) for v in self.position_base_m],
            "dimensions_m": [round(float(v), 4) for v in self.dimensions_m],
            "distance_from_base_m": round(float(self.distance_from_base_m), 4),
            "confidence": round(float(self.confidence), 4),
            "localization_uncertainty_m": round(float(self.localization_uncertainty_m), 4),
            "timestamp_s": round(float(self.timestamp_s), 6),
            "metric_valid": bool(self.metric_valid),
            "depth_source": self.depth_source,
            "valid_point_count": int(self.valid_point_count),
            "support_surface": self.support_surface,
            "reachable_hint": self.reachable_hint,
            "tilt_deg": round(float(np.degrees(self.tilt_rad)), 1),
        }


@dataclass(frozen=True)
class WorkspaceBounds:
    """Cartesian manipulation workspace and tabletop boundaries in world meters."""

    table_center_world_m: tuple[float, float, float] = (0.46, 0.0, 0.78)
    table_size_xyz_m: tuple[float, float, float] = (0.50, 0.76, 0.04)
    min_reach_from_shoulder_m: float = 0.16
    max_reach_from_shoulder_m: float = 0.56
    safe_min_xyz_m: tuple[float, float, float] = (0.14, -0.50, 0.76)
    safe_max_xyz_m: tuple[float, float, float] = (0.72, 0.50, 1.45)

    def is_on_table(self, pos_world_m: tuple[float, float, float] | np.ndarray, *, tol_m: float = 0.04) -> bool:
        p = np.asarray(pos_world_m, dtype=np.float64)
        tc = np.asarray(self.table_center_world_m, dtype=np.float64)
        ts = np.asarray(self.table_size_xyz_m, dtype=np.float64)
        dx = abs(float(p[0] - tc[0])) <= 0.5 * float(ts[0]) + tol_m
        dy = abs(float(p[1] - tc[1])) <= 0.5 * float(ts[1]) + tol_m
        dz = float(p[2]) >= float(tc[2]) - tol_m
        return bool(dx and dy and dz)

    def to_dict(self) -> dict[str, Any]:
        return asdict(self)
