"""Integrated PerceptionPipeline with CPU latency, FPS, and RAM telemetry."""

from __future__ import annotations

from dataclasses import dataclass, field
import os
import time

import numpy as np

from perception.camera_interface import CameraInterface
from perception.camera_manager import CameraManager
from perception.frame_processor import FrameProcessor
from perception.object_detector import ObjectDetector, OpenCVColorShapeDetector
from perception.object_registry import ObjectRegistry
from perception.object_tracker import IoUKalmanObjectTracker
from perception.perception_types import (
    CameraFrame,
    Detection2D,
    SceneObjectSummary,
    SceneQueryResult,
    TrackedObject,
)
from perception.scene_understanding import SceneUnderstanding


def _read_rss_mb() -> float:
    """Reads current process RSS memory in MiB from Linux `/proc/self/statm` without extra deps."""
    try:
        with open("/proc/self/statm", "r", encoding="utf-8") as fh:
            parts = fh.read().split()
        if len(parts) >= 2:
            pages = int(parts[1])
            return float(pages * os.sysconf("SC_PAGE_SIZE")) / (1024.0 * 1024.0)
    except Exception:
        pass
    return 0.0


@dataclass
class PerceptionStepResult:
    """Complete output of one PerceptionPipeline step."""

    frame: CameraFrame
    detections: list[Detection2D] = field(default_factory=list)
    tracks: list[TrackedObject] = field(default_factory=list)
    scene_objects: list[SceneObjectSummary] = field(default_factory=list)
    latency_ms: float = 0.0
    rss_mb: float = 0.0


class PerceptionPipeline:
    """Modular visual perception pipeline decoupling camera/detector from TaskManager."""

    def __init__(
        self,
        *,
        camera: CameraInterface | None = None,
        detector: ObjectDetector | None = None,
        tracker: IoUKalmanObjectTracker | None = None,
        confidence_threshold: float = 0.35,
    ) -> None:
        self.camera_manager = CameraManager()
        if camera is not None:
            self.camera_manager.register(camera, set_active=True)
        self.detector: ObjectDetector = (
            detector if detector is not None else OpenCVColorShapeDetector()
        )
        self.tracker = tracker if tracker is not None else IoUKalmanObjectTracker()
        self.registry = ObjectRegistry()
        self.scene = SceneUnderstanding(self.registry)
        self.processor = FrameProcessor(
            self.detector,
            self.tracker,
            self.registry,
            confidence_threshold=confidence_threshold,
        )
        self._latencies_ms: list[float] = []
        self._last_result: PerceptionStepResult | None = None

    def start(self) -> None:
        self.camera_manager.start_all()

    def stop(self) -> None:
        self.camera_manager.stop_all()

    def step_frame(self, frame: CameraFrame) -> PerceptionStepResult:
        t0 = time.perf_counter()
        detections, tracks, summaries = self.processor.process(frame)
        lat_ms = (time.perf_counter() - t0) * 1000.0
        self._latencies_ms.append(lat_ms)
        if len(self._latencies_ms) > 500:
            self._latencies_ms = self._latencies_ms[-500:]
        res = PerceptionStepResult(
            frame=frame,
            detections=detections,
            tracks=tracks,
            scene_objects=summaries,
            latency_ms=lat_ms,
            rss_mb=_read_rss_mb(),
        )
        self._last_result = res
        return res

    def observe_once(self, *, timeout_s: float = 0.5) -> PerceptionStepResult | None:
        frame = self.camera_manager.read_latest(timeout_s=timeout_s)
        if frame is None:
            return None
        return self.step_frame(frame)

    def query_scene(
        self,
        *,
        object_class: str | None = None,
        color: str | None = None,
        spatial: str | None = None,
        support_surface: str | None = None,
    ) -> SceneQueryResult:
        return self.scene.query(
            object_class=object_class,
            color=color,
            spatial=spatial,
            support_surface=support_surface,
        )

    @property
    def last_result(self) -> PerceptionStepResult | None:
        return self._last_result

    def performance_stats(self) -> dict[str, object]:
        lats = np.asarray(self._latencies_ms, dtype=np.float64)
        mean_ms = float(np.mean(lats)) if lats.size > 0 else 0.0
        p95_ms = float(np.percentile(lats, 95)) if lats.size > 0 else 0.0
        return {
            "frames_processed": len(self._latencies_ms),
            "detector_backend": self.detector.backend_name,
            "mean_latency_ms": round(mean_ms, 3),
            "p95_latency_ms": round(p95_ms, 3),
            "effective_fps": round(1000.0 / mean_ms, 2) if mean_ms > 0.0 else 0.0,
            "rss_mb": round(_read_rss_mb(), 2),
            "camera_stats": self.camera_manager.stats(),
        }
