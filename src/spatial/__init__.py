"""Phase 4 3D object localization, SE(3) transforms, camera calibration, and spatial map."""

from spatial.camera_calibration import (
    calibration_from_mujoco,
    load_calibration_json,
    project_cam_gl_to_pixel,
    save_calibration_json,
    unproject_pixel_to_cam_gl,
    validate_calibration,
)
from spatial.coordinate_transforms import (
    T_CAM_GL_FROM_CAM_OPTICAL,
    Transform3D,
    TransformTree,
)
from spatial.depth_processor import (
    DepthProcessor,
    DepthROIResult,
    MonocularApproxDepthBackend,
)
from spatial.object_localizer import ObjectLocalizer
from spatial.pose_estimation import estimate_object_center_and_dims
from spatial.spatial_map import SpatialMap
from spatial.spatial_types import (
    CameraCalibration,
    LocalizedObject,
    Pose3D,
    WorkspaceBounds,
)

__all__ = [
    "CameraCalibration",
    "DepthProcessor",
    "DepthROIResult",
    "LocalizedObject",
    "MonocularApproxDepthBackend",
    "ObjectLocalizer",
    "Pose3D",
    "SpatialMap",
    "T_CAM_GL_FROM_CAM_OPTICAL",
    "Transform3D",
    "TransformTree",
    "WorkspaceBounds",
    "calibration_from_mujoco",
    "estimate_object_center_and_dims",
    "load_calibration_json",
    "project_cam_gl_to_pixel",
    "save_calibration_json",
    "unproject_pixel_to_cam_gl",
    "validate_calibration",
]
