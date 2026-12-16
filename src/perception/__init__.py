"""Phase 3 Visual Perception, Object Detection, Tracking, and Scene Understanding package."""

from perception.camera_interface import (
    CameraInterface,
    MuJoCoCamera,
    RGBDCameraInterface,
    StereoCameraInterface,
    VideoFileCamera,
    WebcamCamera,
)
from perception.camera_manager import CameraManager
from perception.frame_processor import FrameProcessor, draw_perception_overlay
from perception.object_attributes import classify_region_color
from perception.object_detector import (
    ObjectDetector,
    OpenCVColorShapeDetector,
    ReplayObjectDetector,
    UltralyticsYOLODetector,
)
from perception.object_registry import ObjectRegistry
from perception.object_tracker import IoUKalmanObjectTracker, compute_iou_xyxy
from perception.perception_pipeline import PerceptionPipeline, PerceptionStepResult
from perception.perception_types import (
    CameraExtrinsics,
    CameraFrame,
    CameraIntrinsics,
    Detection2D,
    SceneObjectSummary,
    SceneQueryResult,
    TrackedObject,
)
from perception.scene_understanding import SceneUnderstanding

__all__ = [
    "CameraExtrinsics",
    "CameraFrame",
    "CameraInterface",
    "CameraIntrinsics",
    "CameraManager",
    "Detection2D",
    "FrameProcessor",
    "IoUKalmanObjectTracker",
    "MuJoCoCamera",
    "ObjectDetector",
    "ObjectRegistry",
    "OpenCVColorShapeDetector",
    "PerceptionPipeline",
    "PerceptionStepResult",
    "RGBDCameraInterface",
    "ReplayObjectDetector",
    "SceneObjectSummary",
    "SceneQueryResult",
    "SceneUnderstanding",
    "StereoCameraInterface",
    "TrackedObject",
    "UltralyticsYOLODetector",
    "VideoFileCamera",
    "WebcamCamera",
    "classify_region_color",
    "compute_iou_xyxy",
    "draw_perception_overlay",
]
