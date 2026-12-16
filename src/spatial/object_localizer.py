"""Converts tracked 2D detections + depth frames into validated 3D LocalizedObjects."""

from __future__ import annotations

import numpy as np

from perception.perception_types import CameraFrame, SceneObjectSummary, TrackedObject
from spatial.camera_calibration import validate_calibration
from spatial.coordinate_transforms import TransformTree
from spatial.depth_processor import DepthProcessor, MonocularApproxDepthBackend
from spatial.pose_estimation import estimate_object_pose_and_dims
from spatial.spatial_types import CameraCalibration, LocalizedObject, WorkspaceBounds


class ObjectLocalizer:
    """Localizes tracked 2D objects into world & robot-base 3D frames using metric depth."""

    def __init__(
        self,
        *,
        depth_processor: DepthProcessor | None = None,
        workspace: WorkspaceBounds | None = None,
        allow_monocular_approx: bool = False,
        max_observation_age_s: float = 1.0,
    ) -> None:
        self.depth_processor = depth_processor or DepthProcessor()
        self.workspace = workspace or WorkspaceBounds()
        self.allow_monocular_approx = bool(allow_monocular_approx)
        self.max_observation_age_s = float(max_observation_age_s)
        self._mono_fallback = MonocularApproxDepthBackend()

    def localize(
        self,
        frame: CameraFrame,
        obj: TrackedObject | SceneObjectSummary,
        transforms: TransformTree,
        *,
        calibration: CameraCalibration | None = None,
        current_time_s: float | None = None,
    ) -> tuple[LocalizedObject | None, str]:
        if not obj.visible:
            return None, "object_currently_occluded_or_not_visible"

        obs_t = float(obj.last_seen_s)
        if current_time_s is not None and (float(current_time_s) - obs_t) > self.max_observation_age_s:
            return None, f"stale_observation_age:{float(current_time_s) - obs_t:.2f}s"

        if calibration is not None:
            cal_ok, cal_reason = validate_calibration(calibration)
            if not cal_ok:
                return None, f"invalid_calibration:{cal_reason}"
            intr = calibration.intrinsics
        else:
            intr = frame.intrinsics

        roi = self.depth_processor.extract_object_pointcloud(
            frame,
            obj.bbox_xyxy,
            intrinsics_override=intr,
        )
        if not roi.valid:
            if self.allow_monocular_approx:
                roi = self._mono_fallback.estimate_approximate(obj.bbox_xyxy, intr)
            if not roi.valid:
                return None, roi.reason

        tf_world_cam_gl = transforms.get_transform("world", "camera_gl")
        center_world, dims_m, axis_w, tilt_rad = estimate_object_pose_and_dims(roi.points_cam_gl, tf_world_cam_gl)

        tf_base_world = transforms.get_transform("robot_base", "world")
        center_base = tf_base_world.transform_point(center_world)
        dist_base = float(np.linalg.norm(center_base))

        # Check shoulder-to-object distance hint if arm frames exist
        reach_hint: bool | None = None
        for arm_frame in ("right_arm", "left_arm"):
            try:
                tf_arm_world = transforms.get_transform(arm_frame, "world")
                d_sh = float(np.linalg.norm(tf_arm_world.transform_point(center_world)))
                if (
                    self.workspace.min_reach_from_shoulder_m
                    <= d_sh
                    <= self.workspace.max_reach_from_shoulder_m
                ):
                    reach_hint = True
            except KeyError:
                pass
        if reach_hint is None:
            reach_hint = False

        on_table = self.workspace.is_on_table(center_world)
        loc = LocalizedObject(
            track_id=obj.track_id,
            object_class=obj.object_class,
            color=obj.color,
            position_world_m=(float(center_world[0]), float(center_world[1]), float(center_world[2])),
            position_base_m=(float(center_base[0]), float(center_base[1]), float(center_base[2])),
            dimensions_m=dims_m,
            distance_from_base_m=dist_base,
            confidence=float(obj.confidence * (0.95 if roi.metric_valid else 0.45)),
            localization_uncertainty_m=roi.uncertainty_m,
            timestamp_s=obs_t,
            metric_valid=roi.metric_valid,
            depth_source=roi.depth_source,
            valid_point_count=int(roi.points_cam_gl.shape[0]),
            support_surface="table" if on_table else None,
            reachable_hint=reach_hint,
            bbox_xyxy=obj.bbox_xyxy,
            principal_axis_world=axis_w,
            tilt_rad=tilt_rad,
        )
        return loc, "ok"
