"""Depth ROI extraction, outlier filtering, metric validation, and explicit monocular warnings."""

from __future__ import annotations

from dataclasses import dataclass

import numpy as np

from perception.perception_types import CameraFrame, CameraIntrinsics


@dataclass
class DepthROIResult:
    """Filtered 3D points extracted from a detection bounding box."""

    valid: bool
    metric_valid: bool
    depth_source: str
    points_cam_gl: np.ndarray  # (N, 3) meters
    median_depth_m: float = 0.0
    valid_fraction: float = 0.0
    uncertainty_m: float = 0.0
    reason: str = ""


class DepthProcessor:
    """Extracts validated metric 3D point clouds from RGB-D/MuJoCo depth or rejects invalid depth."""

    def __init__(
        self,
        *,
        min_depth_m: float = 0.12,
        max_depth_m: float = 3.50,
        min_valid_fraction: float = 0.12,
        min_valid_points: int = 12,
        roi_inner_margin: float = 0.18,
    ) -> None:
        self.min_depth_m = float(min_depth_m)
        self.max_depth_m = float(max_depth_m)
        self.min_valid_fraction = float(min_valid_fraction)
        self.min_valid_points = int(min_valid_points)
        self.roi_inner_margin = float(roi_inner_margin)

    def extract_object_pointcloud(
        self,
        frame: CameraFrame,
        bbox_xyxy: tuple[float, float, float, float],
        *,
        intrinsics_override: CameraIntrinsics | None = None,
    ) -> DepthROIResult:
        intr = intrinsics_override or frame.intrinsics
        if intr is None:
            return DepthROIResult(
                valid=False,
                metric_valid=False,
                depth_source=frame.source_type,
                points_cam_gl=np.zeros((0, 3), dtype=np.float64),
                reason="missing_camera_intrinsics",
            )

        if frame.depth_m is None or not frame.depth_valid:
            return DepthROIResult(
                valid=False,
                metric_valid=False,
                depth_source="monocular_approx" if frame.source_type == "webcam" else frame.source_type,
                points_cam_gl=np.zeros((0, 3), dtype=np.float64),
                uncertainty_m=1.0,
                reason="no_metric_depth_available_monocular_only",
            )

        depth = np.asarray(frame.depth_m, dtype=np.float64)
        h, w = depth.shape[:2]
        x1, y1, x2, y2 = bbox_xyxy
        bw = max(1.0, x2 - x1)
        bh = max(1.0, y2 - y1)

        # Keep pixels inside inner ROI vertically and central horizontal band (fits upright cylinders & boxes).
        mx = self.roi_inner_margin
        my = min(self.roi_inner_margin, 0.08)
        ix1 = max(0, min(w - 1, int(round(x1 + mx * bw))))
        ix2 = max(ix1 + 1, min(w, int(round(x2 - mx * bw))))
        iy1 = max(0, min(h - 1, int(round(y1 + my * bh))))
        iy2 = max(iy1 + 1, min(h, int(round(y2 - my * bh))))

        patch = depth[iy1:iy2, ix1:ix2]
        if patch.size == 0:
            return DepthROIResult(
                valid=False,
                metric_valid=False,
                depth_source=frame.source_type,
                points_cam_gl=np.zeros((0, 3), dtype=np.float64),
                reason="empty_depth_roi",
            )

        finite_mask = np.isfinite(patch) & (patch >= self.min_depth_m) & (patch <= self.max_depth_m)
        valid_frac = float(np.mean(finite_mask))
        if valid_frac < self.min_valid_fraction or int(np.sum(finite_mask)) < self.min_valid_points:
            return DepthROIResult(
                valid=False,
                metric_valid=False,
                depth_source=frame.source_type,
                points_cam_gl=np.zeros((0, 3), dtype=np.float64),
                valid_fraction=valid_frac,
                reason=f"insufficient_valid_depth_pixels:{int(np.sum(finite_mask))}",
            )

        # Keep symmetric foreground band around median object depth (preserves top-to-bottom extent).
        z_vals = patch[finite_mask]
        med = float(np.median(z_vals))
        mad = float(np.median(np.abs(z_vals - med)))
        half_band = max(0.14, 3.5 * mad)
        band_hi = med + half_band
        band_lo = max(self.min_depth_m, med - half_band)

        fg_mask = finite_mask & (patch >= band_lo) & (patch <= band_hi)
        if int(np.sum(fg_mask)) < self.min_valid_points:
            fg_mask = finite_mask

        ys_rel, xs_rel = np.nonzero(fg_mask)
        us = xs_rel.astype(np.float64) + float(ix1)
        vs = ys_rel.astype(np.float64) + float(iy1)
        zs = patch[ys_rel, xs_rel]

        x_gl = ((us - intr.cx) / intr.fx) * zs
        y_gl = -((vs - intr.cy) / intr.fy) * zs
        z_gl = -zs
        pts_gl = np.column_stack([x_gl, y_gl, z_gl])

        spread = float(np.std(zs))
        unc = float(np.clip(0.008 + spread * 0.5 + (1.0 - valid_frac) * 0.02, 0.005, 0.15))
        src_tag = "mujoco_depth" if frame.source_type == "mujoco_rgbd" else frame.source_type
        return DepthROIResult(
            valid=True,
            metric_valid=True,
            depth_source=src_tag,
            points_cam_gl=pts_gl,
            median_depth_m=float(np.median(zs)),
            valid_fraction=valid_frac,
            uncertainty_m=unc,
            reason="ok",
        )


class MonocularApproxDepthBackend:
    """Explicitly non-metric monocular size prior fallback (NEVER valid for 3D manipulation)."""

    def estimate_approximate(
        self,
        bbox_xyxy: tuple[float, float, float, float],
        intrinsics: CameraIntrinsics | None,
        *,
        assumed_height_m: float = 0.16,
    ) -> DepthROIResult:
        if intrinsics is None:
            return DepthROIResult(
                valid=False,
                metric_valid=False,
                depth_source="monocular_approx",
                points_cam_gl=np.zeros((0, 3), dtype=np.float64),
                uncertainty_m=1.0,
                reason="missing_intrinsics_for_monocular_approx",
            )
        bh = max(4.0, float(bbox_xyxy[3] - bbox_xyxy[1]))
        z_est = float(np.clip((assumed_height_m * intrinsics.fy) / bh, 0.25, 3.0))
        u = 0.5 * (bbox_xyxy[0] + bbox_xyxy[2])
        v = 0.5 * (bbox_xyxy[1] + bbox_xyxy[3])
        pt = np.array(
            [[((u - intrinsics.cx) / intrinsics.fx) * z_est, -((v - intrinsics.cy) / intrinsics.fy) * z_est, -z_est]],
            dtype=np.float64,
        )
        return DepthROIResult(
            valid=True,
            metric_valid=False,  # Strictly forbidden from pretending monocular approx is metric!
            depth_source="monocular_approx",
            points_cam_gl=pt,
            median_depth_m=z_est,
            valid_fraction=0.0,
            uncertainty_m=0.35 * z_est,
            reason="monocular_approx_not_metric_safe",
        )
