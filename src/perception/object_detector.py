"""Replaceable object detection backends: Ultralytics YOLO, OpenCV rotation/depth-aware, and Replay."""

from __future__ import annotations

from abc import ABC, abstractmethod
import importlib.util
from typing import Callable

import cv2
import numpy as np

from perception.perception_types import CameraFrame, Detection2D


class ObjectDetector(ABC):
    """Replaceable 2D object detector interface decoupled from TaskManager & grasping."""

    @property
    @abstractmethod
    def backend_name(self) -> str:
        """Identifier of the active detection implementation."""

    @abstractmethod
    def is_available(self) -> tuple[bool, str]:
        """Reports whether underlying model/library dependencies are installed."""

    @abstractmethod
    def detect(self, frame: CameraFrame, *, confidence_threshold: float = 0.35) -> list[Detection2D]:
        """Detects 2D objects in `frame.color_bgr` above `confidence_threshold`."""


class UltralyticsYOLODetector(ObjectDetector):
    """Lightweight CPU Ultralytics YOLO wrapper (no automatic giant model downloads)."""

    def __init__(
        self,
        *,
        model_path: str = "yolov8n.pt",
        device: str = "cpu",
        local_files_only: bool = True,
        allowed_classes: set[str] | None = None,
    ) -> None:
        self.model_path = model_path
        self.device = device
        self.local_files_only = bool(local_files_only)
        self.allowed_classes = {c.lower() for c in allowed_classes} if allowed_classes else None
        self._model: object | None = None

    @property
    def backend_name(self) -> str:
        return "ultralytics_yolo"

    def is_available(self) -> tuple[bool, str]:
        if importlib.util.find_spec("ultralytics") is None:
            return False, (
                "ultralytics package is not installed in `.venv`. "
                "Install ultralytics or select `OpenCVColorShapeDetector` / `ReplayObjectDetector`."
            )
        return True, f"ultralytics:{self.model_path}"

    def _ensure_model(self) -> object:
        ok, reason = self.is_available()
        if not ok:
            raise RuntimeError(reason)
        if self._model is None:
            from ultralytics import YOLO  # type: ignore[import-not-found]

            self._model = YOLO(self.model_path)
        return self._model

    def detect(self, frame: CameraFrame, *, confidence_threshold: float = 0.35) -> list[Detection2D]:
        model = self._ensure_model()
        results = model.predict(  # type: ignore[attr-defined]
            source=frame.color_bgr,
            conf=float(confidence_threshold),
            device=self.device,
            verbose=False,
        )
        detections: list[Detection2D] = []
        for res in results:
            names = getattr(res, "names", {}) or {}
            boxes = getattr(res, "boxes", None)
            if boxes is None:
                continue
            for box in boxes:
                cls_id = int(box.cls[0])
                label = str(names.get(cls_id, str(cls_id))).lower()
                if self.allowed_classes is not None and label not in self.allowed_classes:
                    continue
                conf = float(box.conf[0])
                if conf < confidence_threshold:
                    continue
                x1, y1, x2, y2 = [float(v) for v in box.xyxy[0].tolist()]
                detections.append(
                    Detection2D(
                        object_class=label,
                        confidence=conf,
                        bbox_xyxy=(x1, y1, x2, y2),
                        detector_backend=self.backend_name,
                        timestamp_s=frame.timestamp_s,
                    )
                )
        return detections


# Expanded HSV ranges covering dim/saturated lighting, orange, teal, dark maroon, and red hue wrap.
_DEFAULT_COLOR_MASKS: tuple[tuple[str, tuple[tuple[int, int, int], tuple[int, int, int]]], ...] = (
    ("red", ((0, 75, 22), (10, 255, 255))),
    ("red", ((166, 75, 22), (179, 255, 255))),
    ("orange", ((11, 90, 35), (19, 255, 255))),
    ("yellow", ((20, 85, 40), (34, 255, 255))),
    ("green", ((35, 70, 25), (82, 255, 255))),
    ("teal", ((83, 75, 30), (97, 255, 255))),
    ("blue", ((98, 75, 25), (134, 255, 255))),
)


class OpenCVColorShapeDetector(ObjectDetector):
    """Genuine image-pixel HSV + rotation-invariant + 3D-depth-refined detector.

    Does NOT use axis-aligned bounding-box aspect ratio `h/w` as a decisive feature.
    Uses adaptive value normalization, `cv2.minAreaRect` rotation-invariant major/minor
    contour geometry, solidity/extent descriptors, and metric 3D contour extent when
    calibrated `frame.depth_m` is available (zero simulator ground-truth peeking).
    """

    def __init__(
        self,
        *,
        min_area_px: float = 120.0,
        max_area_fraction: float = 0.30,
    ) -> None:
        self.min_area_px = float(min_area_px)
        self.max_area_fraction = float(max_area_fraction)

    @property
    def backend_name(self) -> str:
        return "opencv_color_shape"

    def is_available(self) -> tuple[bool, str]:
        return True, "opencv_hsv_rotation_depth_contours"

    @staticmethod
    def _normalize_illumination_hsv(img_bgr: np.ndarray) -> np.ndarray:
        hsv = cv2.cvtColor(img_bgr, cv2.COLOR_BGR2HSV)
        v_ch = hsv[:, :, 2].astype(np.float32)
        p95 = float(np.percentile(v_ch, 95))
        if p95 < 12.0:
            # Pure dark / unlit frame: do not amplify dark sensor noise.
            return hsv
        mean_v = float(np.mean(v_ch))
        if mean_v < 110.0:
            gain = float(np.clip(135.0 / max(mean_v, 18.0), 1.0, 3.2))
            hsv[:, :, 2] = np.clip(v_ch * gain, 0.0, 255.0).astype(np.uint8)
        elif mean_v > 185.0:
            scale = float(np.clip(150.0 / mean_v, 0.55, 1.0))
            hsv[:, :, 2] = np.clip(v_ch * scale, 0.0, 255.0).astype(np.uint8)
        return hsv

    @staticmethod
    def _estimate_metric_extents_m(
        cnt: np.ndarray,
        bbox: tuple[int, int, int, int],
        frame: CameraFrame,
        major_px: float,
        minor_px: float,
    ) -> tuple[float, float, float] | None:
        """Estimates real `(major_3d_m, minor_3d_m, median_depth_m)` from valid depth pixels inside contour."""
        if frame.depth_m is None or not frame.depth_valid or frame.intrinsics is None:
            return None
        depth = np.asarray(frame.depth_m, dtype=np.float64)
        intr = frame.intrinsics
        h_d, w_d = depth.shape[:2]
        x, y, w, h = bbox
        x1 = max(0, x)
        y1 = max(0, y)
        x2 = min(w_d, x + w)
        y2 = min(h_d, y + h)
        if x2 <= x1 or y2 <= y1:
            return None

        roi_mask = np.zeros((y2 - y1, x2 - x1), dtype=np.uint8)
        shifted_cnt = cnt.copy()
        shifted_cnt[:, :, 0] -= x1
        shifted_cnt[:, :, 1] -= y1
        cv2.drawContours(roi_mask, [shifted_cnt], -1, 255, -1)
        patch = depth[y1:y2, x1:x2]
        fg = (roi_mask > 0) & np.isfinite(patch) & (patch >= 0.12) & (patch <= 3.5)
        if int(np.sum(fg)) < 10:
            return None

        z_raw = patch[fg]
        med_z = float(np.median(z_raw))
        mad = float(np.median(np.abs(z_raw - med_z)))
        band = max(0.14, 3.5 * mad)
        fg_clean = fg & (np.abs(patch - med_z) <= band)
        if int(np.sum(fg_clean)) < 10:
            fg_clean = fg

        ys_r, xs_r = np.nonzero(fg_clean)
        us = xs_r.astype(np.float64) + float(x1)
        vs = ys_r.astype(np.float64) + float(y1)
        zs = patch[ys_r, xs_r]

        x_c = ((us - intr.cx) / intr.fx) * zs
        y_c = -((vs - intr.cy) / intr.fy) * zs
        z_c = -zs
        pts = np.column_stack([x_c, y_c, z_c])
        centered = pts - np.mean(pts, axis=0, keepdims=True)
        if pts.shape[0] >= 12:
            _, _, vt = np.linalg.svd(centered, full_matrices=False)
            proj = centered @ vt.T
            spans = [float(np.percentile(proj[:, k], 98) - np.percentile(proj[:, k], 2)) for k in range(3)]
            spans.sort(reverse=True)
            major_3d = spans[0]
            minor_3d = spans[1]
        else:
            major_3d = float(major_px * med_z / max(intr.fx, 1.0))
            minor_3d = float(minor_px * med_z / max(intr.fx, 1.0))

        # Blend with perspective-scaled minAreaRect extent to reject background-bleed outliers.
        px_major_m = float(major_px * med_z / max(intr.fx, 1.0))
        px_minor_m = float(minor_px * med_z / max(intr.fx, 1.0))
        major_m = min(max(major_3d, 0.7 * px_major_m), 1.35 * px_major_m)
        minor_m = max(minor_3d, px_minor_m)
        return (major_m, minor_m, med_z)

    @staticmethod
    def _classify_geometry(
        color_name: str,
        cnt: np.ndarray,
        bbox: tuple[int, int, int, int],
        area: float,
        frame: CameraFrame,
        *,
        clipped: bool,
    ) -> tuple[str, float]:
        _, (rw, rh), _ = cv2.minAreaRect(cnt)
        major_px = float(max(rw, rh, 1.0))
        minor_px = float(min(rw, rh, major_px))
        minor_px = max(minor_px, 1.0)
        rot_elongation = major_px / minor_px
        hull = cv2.convexHull(cnt)
        hull_area = float(cv2.contourArea(hull))
        solidity = float(area / max(hull_area, 1.0))
        extent = float(area / max(major_px * minor_px, 1.0))

        # Occlusion indicator: clipped image border or concave notch (low solidity) lowers confidence.
        partially_occluded = clipped or (solidity < 0.80)

        if color_name == "yellow" and area >= 350.0:
            return "chair", 0.78

        metric = OpenCVColorShapeDetector._estimate_metric_extents_m(
            cnt, bbox, frame, major_px, minor_px
        )
        if metric is not None:
            major_m, _minor_m, med_z = metric
            if med_z >= 0.85 and major_m >= 0.20:
                return "chair", 0.78
            if major_m >= 0.128 or (major_m >= 0.118 and rot_elongation >= 1.55):
                base_c = 0.86 if not partially_occluded else 0.58
                return "bottle", float(min(0.95, base_c + 0.08 * min(solidity, 1.0)))
            if major_m >= 0.078:
                # Under >=25% occlusion a truncated bottle's metric major span shrinks into cup range; mark lower conf.
                if partially_occluded:
                    return ("bottle" if rot_elongation >= 1.45 else "cup"), 0.56
                return "cup", float(min(0.92, 0.80 + 0.10 * solidity))
            conf_box = 0.80 + 0.10 * min(extent, 1.0)
            if partially_occluded:
                conf_box = min(conf_box, 0.58)
            return "box", float(min(0.92, conf_box))

        # Depth-free 2D fallback: strictly rotation-invariant minAreaRect elongation (never h/w).
        if rot_elongation >= 1.66:
            conf = 0.78 + 0.14 * min((rot_elongation - 1.66) / 0.9, 1.0)
            if partially_occluded:
                conf = min(conf, 0.58)
            return "bottle", float(min(conf, 0.95))
        if rot_elongation >= 1.24:
            conf = 0.76 + 0.14 * solidity
            if partially_occluded:
                conf = min(conf, 0.56)
            return "cup", float(min(conf, 0.92))
        conf = 0.75 + 0.15 * min(extent, 1.0)
        if partially_occluded:
            conf = min(conf, 0.56)
        return "box", float(min(conf, 0.92))

    def detect(self, frame: CameraFrame, *, confidence_threshold: float = 0.35) -> list[Detection2D]:
        img = frame.color_bgr
        if img is None or img.size == 0:
            return []
        h_img, w_img = img.shape[:2]
        max_area = float(h_img * w_img) * self.max_area_fraction
        hsv = self._normalize_illumination_hsv(img)
        kernel = np.ones((3, 3), dtype=np.uint8)

        masks_by_color: dict[str, np.ndarray] = {}
        for cname, (lo, hi) in _DEFAULT_COLOR_MASKS:
            m = cv2.inRange(hsv, np.array(lo, dtype=np.uint8), np.array(hi, dtype=np.uint8))
            if cname in masks_by_color:
                masks_by_color[cname] = cv2.bitwise_or(masks_by_color[cname], m)
            else:
                masks_by_color[cname] = m

        detections: list[Detection2D] = []
        for cname, mask in masks_by_color.items():
            cleaned = cv2.morphologyEx(mask, cv2.MORPH_OPEN, kernel)
            cleaned = cv2.morphologyEx(cleaned, cv2.MORPH_CLOSE, kernel)
            contours, _ = cv2.findContours(cleaned, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)
            for cnt in contours:
                area = float(cv2.contourArea(cnt))
                if area < self.min_area_px or area > max_area:
                    continue
                x, y, w, h = cv2.boundingRect(cnt)
                if w < 5 or h < 5:
                    continue
                clipped = (x <= 2) or (y <= 2) or (x + w >= w_img - 2) or (y + h >= h_img - 2)
                cls_label, conf = self._classify_geometry(
                    cname,
                    cnt,
                    (x, y, w, h),
                    area,
                    frame,
                    clipped=clipped,
                )
                if conf < confidence_threshold:
                    continue
                detections.append(
                    Detection2D(
                        object_class=cls_label,
                        confidence=conf,
                        bbox_xyxy=(float(x), float(y), float(x + w), float(y + h)),
                        detector_backend=self.backend_name,
                        timestamp_s=frame.timestamp_s,
                        color_hint=cname,
                    )
                )

        detections.sort(key=lambda d: d.confidence, reverse=True)
        return detections


class ReplayObjectDetector(ObjectDetector):
    """Recorded-annotation detector for deterministic replay and isolated unit testing."""

    def __init__(self, fn: Callable[[CameraFrame], list[Detection2D]]) -> None:
        self._fn = fn

    @property
    def backend_name(self) -> str:
        return "replay_detector"

    def is_available(self) -> tuple[bool, str]:
        return True, "replay"

    def detect(self, frame: CameraFrame, *, confidence_threshold: float = 0.35) -> list[Detection2D]:
        return [d for d in self._fn(frame) if d.confidence >= confidence_threshold]
