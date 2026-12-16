"""Typed schemas for Phase 3 visual perception, object tracking, and scene understanding."""

from __future__ import annotations

from dataclasses import asdict, dataclass, field
from typing import Any

import numpy as np


@dataclass(frozen=True)
class CameraIntrinsics:
    """Pinhole camera intrinsic parameters (pixels and SI dimensions)."""

    width: int
    height: int
    fx: float
    fy: float
    cx: float
    cy: float
    distortion_coeffs: tuple[float, ...] = (0.0, 0.0, 0.0, 0.0, 0.0)
    fovy_deg: float | None = None

    def to_matrix(self) -> np.ndarray:
        return np.array(
            [
                [float(self.fx), 0.0, float(self.cx)],
                [0.0, float(self.fy), float(self.cy)],
                [0.0, 0.0, 1.0],
            ],
            dtype=np.float64,
        )

    def to_dict(self) -> dict[str, Any]:
        return asdict(self)


@dataclass(frozen=True)
class CameraExtrinsics:
    """Camera pose in world frame (`cam_gl`: +X right, +Y up, -Z forward)."""

    camera_name: str
    frame_id: str
    parent_frame: str
    position_world_m: tuple[float, float, float]
    rotation_world_cam_gl: tuple[
        tuple[float, float, float],
        tuple[float, float, float],
        tuple[float, float, float],
    ]

    def rotation_matrix(self) -> np.ndarray:
        return np.asarray(self.rotation_world_cam_gl, dtype=np.float64).reshape(3, 3)

    def position_vector(self) -> np.ndarray:
        return np.asarray(self.position_world_m, dtype=np.float64).reshape(3)

    def to_dict(self) -> dict[str, Any]:
        return asdict(self)


@dataclass
class CameraFrame:
    """Time-stamped image (and optional metric depth) frame with camera metadata."""

    frame_id: int
    timestamp_s: float
    color_bgr: np.ndarray
    depth_m: np.ndarray | None = None
    intrinsics: CameraIntrinsics | None = None
    extrinsics: CameraExtrinsics | None = None
    source_name: str = "unknown"
    source_type: str = "rgb"  # "webcam" | "video" | "mujoco_rgbd" | "rgbd" | "stereo"
    depth_valid: bool = False

    @property
    def width(self) -> int:
        return int(self.color_bgr.shape[1])

    @property
    def height(self) -> int:
        return int(self.color_bgr.shape[0])


@dataclass(frozen=True)
class Detection2D:
    """Single 2D object detection in image pixel coordinates `[x1, y1, x2, y2]`."""

    object_class: str
    confidence: float
    bbox_xyxy: tuple[float, float, float, float]
    detector_backend: str = "unknown"
    timestamp_s: float = 0.0
    color_hint: str | None = None

    @property
    def center_xy(self) -> tuple[float, float]:
        x1, y1, x2, y2 = self.bbox_xyxy
        return (0.5 * (x1 + x2), 0.5 * (y1 + y2))

    @property
    def width_px(self) -> float:
        return max(0.0, self.bbox_xyxy[2] - self.bbox_xyxy[0])

    @property
    def height_px(self) -> float:
        return max(0.0, self.bbox_xyxy[3] - self.bbox_xyxy[1])

    @property
    def area_px(self) -> float:
        return self.width_px * self.height_px

    def to_dict(self) -> dict[str, Any]:
        return {
            "class": self.object_class,
            "confidence": round(float(self.confidence), 4),
            "bbox": [round(float(v), 2) for v in self.bbox_xyxy],
            "detector_backend": self.detector_backend,
            "timestamp_s": round(float(self.timestamp_s), 6),
            "color_hint": self.color_hint,
        }


@dataclass
class TrackedObject:
    """Persistently tracked object state across frames."""

    track_id: int
    object_class: str
    bbox_xyxy: tuple[float, float, float, float]
    confidence: float
    color: str = "unknown"
    color_confidence: float = 0.0
    velocity_px_per_s: tuple[float, float] = (0.0, 0.0)
    visible: bool = True
    missed_frames: int = 0
    hits: int = 1
    first_seen_s: float = 0.0
    last_seen_s: float = 0.0
    approximate_size_px: tuple[float, float] = (0.0, 0.0)
    detector_backend: str = "unknown"

    @property
    def center_xy(self) -> tuple[float, float]:
        x1, y1, x2, y2 = self.bbox_xyxy
        return (0.5 * (x1 + x2), 0.5 * (y1 + y2))

    def to_dict(self) -> dict[str, Any]:
        return {
            "track_id": int(self.track_id),
            "class": self.object_class,
            "color": self.color,
            "color_confidence": round(float(self.color_confidence), 4),
            "confidence": round(float(self.confidence), 4),
            "bbox": [round(float(v), 2) for v in self.bbox_xyxy],
            "velocity_px_per_s": [round(float(v), 2) for v in self.velocity_px_per_s],
            "visible": bool(self.visible),
            "missed_frames": int(self.missed_frames),
            "hits": int(self.hits),
            "first_seen_s": round(float(self.first_seen_s), 6),
            "last_seen_s": round(float(self.last_seen_s), 6),
            "approximate_size_px": [round(float(v), 2) for v in self.approximate_size_px],
            "detector_backend": self.detector_backend,
        }


@dataclass(frozen=True)
class SceneObjectSummary:
    """Rich scene representation entry combining track identity, attributes, and optional range."""

    track_id: int
    object_class: str
    color: str
    confidence: float
    bbox_xyxy: tuple[float, float, float, float]
    center_norm_xy: tuple[float, float]
    visible: bool
    last_seen_s: float
    distance_m: float | None = None
    horizontal_region: str = "center"  # "left" | "center" | "right"
    support_surface: str | None = None

    def describe(self) -> str:
        prefix = f"{self.color} " if self.color and self.color != "unknown" else ""
        dist = f" at {self.distance_m:.2f}m" if self.distance_m is not None else ""
        return f"#{self.track_id} {prefix}{self.object_class} ({self.horizontal_region}{dist})"

    def to_dict(self) -> dict[str, Any]:
        return {
            "track_id": int(self.track_id),
            "class": self.object_class,
            "color": self.color,
            "confidence": round(float(self.confidence), 4),
            "bbox": [round(float(v), 2) for v in self.bbox_xyxy],
            "center_norm_xy": [round(float(v), 4) for v in self.center_norm_xy],
            "visible": bool(self.visible),
            "last_seen_s": round(float(self.last_seen_s), 6),
            "distance_m": round(float(self.distance_m), 4) if self.distance_m is not None else None,
            "horizontal_region": self.horizontal_region,
            "support_surface": self.support_surface,
        }


@dataclass
class SceneQueryResult:
    """Outcome of querying the scene model, preserving ambiguity & failure honesty."""

    found: bool
    ambiguous: bool = False
    selected: SceneObjectSummary | None = None
    candidates: list[SceneObjectSummary] = field(default_factory=list)
    clarification_prompt: str | None = None
    reason: str = ""

    def to_dict(self) -> dict[str, Any]:
        return {
            "found": bool(self.found),
            "ambiguous": bool(self.ambiguous),
            "selected": self.selected.to_dict() if self.selected is not None else None,
            "candidates": [c.to_dict() for c in self.candidates],
            "clarification_prompt": self.clarification_prompt,
            "reason": self.reason,
        }
