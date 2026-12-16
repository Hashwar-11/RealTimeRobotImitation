"""Object geometry estimator decoupled from visual class labels."""

from __future__ import annotations

import numpy as np

from manipulation.grasp_types import ObjectGeometry
from spatial.spatial_types import LocalizedObject


def estimate_object_geometry(obj: LocalizedObject) -> ObjectGeometry:
    """Derives metric collision, orientation, and grasp geometry from 3D localization."""
    wy, dx, hz = [float(max(v, 0.02)) for v in obj.dimensions_m]
    shape = "box" if obj.object_class == "box" else "cylinder"
    is_lying = bool(
        obj.tilt_rad >= 0.80
        or (obj.object_class in ("bottle", "cup") and hz < 0.072 and max(wy, dx) >= 0.075)
    )
    if obj.object_class in ("bottle", "cup"):
        minor_dim = min(wy, dx, hz) if is_lying else min(wy, dx)
        diam = float(np.clip(minor_dim * 1.15, 0.048, 0.095))
    else:
        diam = float(np.clip(min(wy, dx) * 1.10, 0.045, 0.25))
    return ObjectGeometry(
        shape_type=shape,
        diameter_m=diam,
        height_m=hz,
        width_x_m=dx,
        width_y_m=wy,
        center_world_m=obj.position_world_m,
        confidence=float(obj.confidence),
        principal_axis_world=obj.principal_axis_world,
        tilt_rad=float(obj.tilt_rad),
        is_lying=is_lying,
    )
