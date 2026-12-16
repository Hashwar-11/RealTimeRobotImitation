# Phase 3 Milestone Report — Visual Perception & Object Detection

**Validation Classification Summary:**
- `CameraInterface`, `WebcamCamera` (async bounded queue), `VideoFileCamera`, `MuJoCoCamera`, `ObjectAttributes`, `IoUKalmanObjectTracker`, `ObjectRegistry`, `SceneUnderstanding`, `PerceptionPipeline`: **Unit Tested** & **Integration Tested** (4/4 in `tests/unit/test_phase3_perception.py`), **Tested with Recorded Data** (synthesized 12-frame MP4 tabletop video with moving occluded red bottle & static blue cup), **Tested in Dynamic MuJoCo Simulation** (`table_rgbd_cam` detecting `bottle`, `cup`, `box`, `chair`).
- `UltralyticsYOLODetector`: **Implemented + Dependency Guard Tested** (`ultralytics` absent in `.venv`, cleanly reports unavailable without silent model downloads).
- `RGBDCameraInterface`, `StereoCameraInterface`: **Implemented + Hardware Unavailable Guard Tested** (no physical RGB-D/stereo hardware attached).
- Live webcam detection accuracy: **Not Tested on Live Objects** in automated suite (webcam async bounded-queue capture implemented in `WebcamCamera`; CPU-only machine has `/dev/video0`, not evaluated against labeled real tabletop objects).

---

## 1. What Was Implemented (`src/perception/`)
- [perception_types.py](file:///home/catrovert/Desktop/Pieas/Semesters/Semester%205/ICV/Project/Real%20Time%20Imitation/src/perception/perception_types.py): `CameraIntrinsics`, `CameraExtrinsics`, `CameraFrame`, `Detection2D`, `TrackedObject`, `SceneObjectSummary`, `SceneQueryResult`.
- [camera_interface.py](file:///home/catrovert/Desktop/Pieas/Semesters/Semester%205/ICV/Project/Real%20Time%20Imitation/src/perception/camera_interface.py): `CameraInterface`, threaded bounded-queue `WebcamCamera`, `VideoFileCamera`, `MuJoCoCamera` (RGB + float32 depth), `RGBDCameraInterface`, `StereoCameraInterface`.
- [camera_manager.py](file:///home/catrovert/Desktop/Pieas/Semesters/Semester%205/ICV/Project/Real%20Time%20Imitation/src/perception/camera_manager.py): Single-stream camera coordinator & drop statistics.
- [object_attributes.py](file:///home/catrovert/Desktop/Pieas/Semesters/Semester%205/ICV/Project/Real%20Time%20Imitation/src/perception/object_attributes.py): `classify_region_color()` using inner 60% HSV patch with dark/low-saturation `"unknown"` fallback.
- [object_detector.py](file:///home/catrovert/Desktop/Pieas/Semesters/Semester%205/ICV/Project/Real%20Time%20Imitation/src/perception/object_detector.py): Replaceable `ObjectDetector` ABC, `UltralyticsYOLODetector`, genuine image-pixel `OpenCVColorShapeDetector`, and `ReplayObjectDetector`.
- [object_tracker.py](file:///home/catrovert/Desktop/Pieas/Semesters/Semester%205/ICV/Project/Real%20Time%20Imitation/src/perception/object_tracker.py): 6-state constant-velocity Kalman filter `[cx, cy, w, h, vx, vy]` + IoU/centroid association (`IoUKalmanObjectTracker`) with occlusion coasting and stale track pruning.
- [object_registry.py](file:///home/catrovert/Desktop/Pieas/Semesters/Semester%205/ICV/Project/Real%20Time%20Imitation/src/perception/object_registry.py), [scene_understanding.py](file:///home/catrovert/Desktop/Pieas/Semesters/Semester%205/ICV/Project/Real%20Time%20Imitation/src/perception/scene_understanding.py), [frame_processor.py](file:///home/catrovert/Desktop/Pieas/Semesters/Semester%205/ICV/Project/Real%20Time%20Imitation/src/perception/frame_processor.py), [perception_pipeline.py](file:///home/catrovert/Desktop/Pieas/Semesters/Semester%205/ICV/Project/Real%20Time%20Imitation/src/perception/perception_pipeline.py).

## 2. Measured Performance & Test Results
- `MUJOCO_GL=egl .venv/bin/pytest tests/unit/test_phase3_perception.py -v`: **4 passed in 0.92s**.
- Persistent tracking across 12-frame MP4 video including 2-frame total occlusion (`visible=False` during occlusion, single `track_id` preserved before and after reappearance).
- Dynamic MuJoCo scene (`320x240` `table_rgbd_cam`): detected `#1 green box (0.59m)`, `#2 blue cup (0.50m)`, `#3 red bottle (0.47m)`, `#4 yellow chair (1.18m)` with pure image pixels (`OpenCVColorShapeDetector`, zero ground-truth peeking); warm-frame perception latency `2.89–4.76 ms` (`210–346 FPS` single-frame OpenCV processing on i7-6650U; cold first-frame `17.57 ms`).
- Ambiguous multi-object queries (`2` red bottles) cleanly set `ambiguous=True` and return a clarification prompt rather than guessing.

## 3. Reproduction Command
```bash
MUJOCO_GL=egl .venv/bin/pytest tests/unit/test_phase3_perception.py -v
```
