"""Single-frame processor connecting detection, region color attributes, tracking, and overlay."""

from __future__ import annotations

import cv2
import numpy as np

from perception.object_attributes import classify_region_color
from perception.object_detector import ObjectDetector
from perception.object_registry import ObjectRegistry
from perception.object_tracker import IoUKalmanObjectTracker
from perception.perception_types import CameraFrame, Detection2D, SceneObjectSummary, TrackedObject


class FrameProcessor:
    """Runs detection -> HSV region color classification -> IoU-Kalman tracking on a CameraFrame."""

    def __init__(
        self,
        detector: ObjectDetector,
        tracker: IoUKalmanObjectTracker,
        registry: ObjectRegistry,
        *,
        confidence_threshold: float = 0.35,
    ) -> None:
        self.detector = detector
        self.tracker = tracker
        self.registry = registry
        self.confidence_threshold = float(confidence_threshold)

    def process(
        self,
        frame: CameraFrame,
    ) -> tuple[list[Detection2D], list[TrackedObject], list[SceneObjectSummary]]:
        detections = self.detector.detect(frame, confidence_threshold=self.confidence_threshold)
        colors: list[tuple[str, float]] = []
        for det in detections:
            cname, cconf = classify_region_color(frame.color_bgr, det.bbox_xyxy)
            if cname == "unknown" and det.color_hint:
                cname, cconf = det.color_hint, 0.70
            colors.append((cname, cconf))

        tracks = self.tracker.update(
            detections,
            timestamp_s=frame.timestamp_s,
            colors=colors,
        )

        # Quick median ROI range preview in meters when depth is available (full 3D localization lives in src/spatial/).
        distances: dict[int, float] = {}
        if frame.depth_m is not None and frame.depth_valid:
            h_d, w_d = frame.depth_m.shape[:2]
            for tr in tracks:
                x1, y1, x2, y2 = tr.bbox_xyxy
                ix1 = max(0, min(w_d - 1, int(round(x1 + 0.25 * (x2 - x1)))))
                ix2 = max(ix1 + 1, min(w_d, int(round(x2 - 0.25 * (x2 - x1)))))
                iy1 = max(0, min(h_d - 1, int(round(y1 + 0.25 * (y2 - y1)))))
                iy2 = max(iy1 + 1, min(h_d, int(round(y2 - 0.25 * (y2 - y1)))))
                patch = frame.depth_m[iy1:iy2, ix1:ix2]
                valid = patch[np.isfinite(patch) & (patch > 0.08) & (patch < 8.0)]
                if valid.size > 0:
                    distances[tr.track_id] = float(np.median(valid))

        summaries = self.registry.update(
            tracks,
            image_width=frame.width,
            image_height=frame.height,
            distances_by_track=distances,
        )
        return detections, tracks, summaries


def draw_perception_overlay(
    color_bgr: np.ndarray,
    summaries: list[SceneObjectSummary],
    *,
    latency_ms: float | None = None,
) -> np.ndarray:
    """Draws bounding boxes, persistent track IDs, colors, and distances for debugging."""
    vis = color_bgr.copy()
    palette = {
        "red": (60, 60, 240),
        "blue": (240, 110, 40),
        "green": (60, 200, 60),
        "yellow": (40, 210, 220),
    }
    for obj in summaries:
        x1, y1, x2, y2 = [int(round(v)) for v in obj.bbox_xyxy]
        bgr = palette.get(obj.color, (200, 200, 60))
        cv2.rectangle(vis, (x1, y1), (x2, y2), bgr, 2)
        tag = f"#{obj.track_id} {obj.color} {obj.object_class} {obj.confidence:.2f}"
        if obj.distance_m is not None:
            tag += f" {obj.distance_m:.2f}m"
        cv2.putText(
            vis,
            tag,
            (x1, max(14, y1 - 5)),
            cv2.FONT_HERSHEY_SIMPLEX,
            0.42,
            bgr,
            1,
            cv2.LINE_AA,
        )
    if latency_ms is not None:
        cv2.putText(
            vis,
            f"perc: {latency_ms:.1f}ms | objs: {len(summaries)}",
            (8, 18),
            cv2.FONT_HERSHEY_SIMPLEX,
            0.48,
            (240, 240, 240),
            1,
            cv2.LINE_AA,
        )
    return vis
