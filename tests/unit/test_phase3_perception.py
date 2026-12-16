"""Unit and recorded-video tests for Phase 3 visual perception, tracking, attributes, and scene queries."""

from __future__ import annotations

from pathlib import Path
import sys

import cv2
import numpy as np
import pytest

PROJECT_ROOT = Path(__file__).resolve().parents[2]
SRC_DIR = PROJECT_ROOT / "src"
if str(SRC_DIR) not in sys.path:
    sys.path.insert(0, str(SRC_DIR))

from perception import (
    CameraFrame,
    Detection2D,
    IoUKalmanObjectTracker,
    OpenCVColorShapeDetector,
    PerceptionPipeline,
    RGBDCameraInterface,
    ReplayObjectDetector,
    StereoCameraInterface,
    UltralyticsYOLODetector,
    VideoFileCamera,
    classify_region_color,
)


def _render_synthetic_tabletop_video(path: Path, *, num_frames: int = 12) -> Path:
    """Writes a real MP4 recorded video with a moving red bottle and static blue cup (plus occlusion frame)."""
    w, h = 320, 240
    writer = cv2.VideoWriter(str(path), cv2.VideoWriter_fourcc(*"mp4v"), 15.0, (w, h))
    for i in range(num_frames):
        frame = np.full((h, w, 3), 185, dtype=np.uint8)
        # Tabletop background band
        cv2.rectangle(frame, (0, 145), (w, h), (150, 145, 138), -1)
        # Moving tall red bottle (skip drawing during frames 5-6 to simulate temporary occlusion)
        if i not in (5, 6):
            bx = 60 + i * 5
            cv2.rectangle(frame, (bx, 75), (bx + 26, 165), (20, 20, 220), -1)
        # Static shorter blue cup
        cv2.rectangle(frame, (220, 110), (262, 166), (225, 45, 20), -1)
        writer.write(frame)
    writer.release()
    return path


def test_detector_interface_and_yolo_dependency_guard() -> None:
    yolo = UltralyticsYOLODetector(model_path="yolov8n.pt", device="cpu")
    avail, reason = yolo.is_available()
    assert avail is False
    assert "ultralytics" in reason.lower()
    dummy = CameraFrame(frame_id=1, timestamp_s=0.0, color_bgr=np.zeros((120, 160, 3), dtype=np.uint8))
    with pytest.raises(RuntimeError, match="ultralytics"):
        yolo.detect(dummy)

    with pytest.raises(RuntimeError, match="RGB-D"):
        RGBDCameraInterface().start()
    with pytest.raises(RuntimeError, match="Stereo"):
        StereoCameraInterface().start()


def test_recorded_video_detection_tracking_occlusion_and_attributes(tmp_path: Path) -> None:
    vid_path = _render_synthetic_tabletop_video(tmp_path / "tabletop.mp4", num_frames=12)
    cam = VideoFileCamera(vid_path, fps_override=15.0)
    pipeline = PerceptionPipeline(camera=cam, detector=OpenCVColorShapeDetector(min_area_px=250.0))
    pipeline.start()

    bottle_ids: set[int] = set()
    cup_ids: set[int] = set()
    occluded_visible_state: list[bool] = []
    try:
        for i in range(12):
            res = pipeline.observe_once()
            assert res is not None
            for obj in res.scene_objects:
                if obj.object_class == "bottle" and obj.color == "red":
                    bottle_ids.add(obj.track_id)
                    if i in (5, 6):
                        occluded_visible_state.append(obj.visible)
                elif obj.object_class == "cup" and obj.color == "blue":
                    cup_ids.add(obj.track_id)
    finally:
        pipeline.stop()

    # Persistent single ID across motion + 2-frame temporary occlusion!
    assert len(bottle_ids) == 1
    assert len(cup_ids) == 1
    assert occluded_visible_state == [False, False]

    # Scene queries & latency stats
    q_red_bottle = pipeline.query_scene(object_class="bottle", color="red")
    assert q_red_bottle.found is True and q_red_bottle.selected is not None
    assert q_red_bottle.selected.track_id in bottle_ids
    stats = pipeline.performance_stats()
    assert stats["frames_processed"] == 12
    assert float(stats["mean_latency_ms"]) >= 0.0


def test_confidence_threshold_and_stale_track_pruning() -> None:
    tracker = IoUKalmanObjectTracker(max_missed_frames=2, max_stale_age_s=0.4)
    det = ReplayObjectDetector(
        lambda f: (
            [Detection2D("bottle", 0.90, (20, 20, 50, 100), "replay", f.timestamp_s, "red"),
             Detection2D("cup", 0.20, (120, 50, 155, 100), "replay", f.timestamp_s, "blue")]
            if f.frame_id == 1
            else []
        )
    )
    img = np.zeros((160, 240, 3), dtype=np.uint8)
    f1 = CameraFrame(frame_id=1, timestamp_s=0.0, color_bgr=img)
    d1 = det.detect(f1, confidence_threshold=0.5)
    assert len(d1) == 1 and d1[0].object_class == "bottle"
    t1 = tracker.update(d1, timestamp_s=0.0)
    assert len(t1) == 1 and t1[0].visible is True

    # 3 missed frames -> track becomes temporarily invisible, then pruned cleanly as stale
    t2 = tracker.update([], timestamp_s=0.1)
    assert len(t2) == 1 and t2[0].visible is False and t2[0].missed_frames == 1
    _ = tracker.update([], timestamp_s=0.2)
    t4 = tracker.update([], timestamp_s=0.5)
    assert len(t4) == 0


def test_color_lighting_uncertainty_and_ambiguous_scene_query() -> None:
    dark = np.zeros((100, 100, 3), dtype=np.uint8)
    col, conf = classify_region_color(dark, (10, 10, 90, 90))
    assert col == "unknown" and conf == 0.0

    # Two red bottles in scene -> asking for "the red bottle" must ask for clarification!
    det = ReplayObjectDetector(
        lambda f: [
            Detection2D("bottle", 0.92, (20, 40, 50, 130), "replay", f.timestamp_s, "red"),
            Detection2D("bottle", 0.91, (220, 40, 250, 130), "replay", f.timestamp_s, "red"),
        ]
    )
    img = np.full((240, 320, 3), 120, dtype=np.uint8)
    img[40:130, 20:50] = (15, 15, 220)
    img[40:130, 220:250] = (15, 15, 220)
    depth = np.full((240, 320), 1.0, dtype=np.float32)
    depth[40:130, 220:250] = 0.55

    pipe = PerceptionPipeline(detector=det)
    pipe.step_frame(CameraFrame(frame_id=1, timestamp_s=0.1, color_bgr=img, depth_m=depth, depth_valid=True))
    res = pipe.query_scene(object_class="bottle", color="red")
    assert res.found is False
    assert res.ambiguous is True
    assert res.selected is None
    assert res.clarification_prompt is not None and len(res.candidates) == 2

    # Nearest query resolves unambiguously using measured depth range
    res_near = pipe.query_scene(object_class="bottle", spatial="nearest")
    assert res_near.found is True and res_near.selected is not None
    assert abs(float(res_near.selected.distance_m or 0.0) - 0.55) < 0.05
