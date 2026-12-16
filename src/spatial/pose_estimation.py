"""Robust 3D center, dimensions, and principal-axis estimation from camera-frame point clouds."""

from __future__ import annotations

import math

import numpy as np

from spatial.coordinate_transforms import Transform3D


def estimate_object_pose_and_dims(
    points_cam_gl: np.ndarray,
    tf_world_from_cam_gl: Transform3D,
) -> tuple[np.ndarray, tuple[float, float, float], tuple[float, float, float], float]:
    """Estimates `(center_world, (width_y, depth_x, height_z), principal_axis_world, tilt_rad)`."""
    pts_cam = np.asarray(points_cam_gl, dtype=np.float64).reshape(-1, 3)
    pts_world = tf_world_from_cam_gl.transform_points(pts_cam)

    x_lo, x_hi = np.percentile(pts_world[:, 0], [10, 90])
    y_lo, y_hi = np.percentile(pts_world[:, 1], [10, 90])
    z_lo, z_hi = np.percentile(pts_world[:, 2], [2, 98])

    span_y = max(float(y_hi - y_lo), 0.02)
    span_z = max(float(z_hi - z_lo), 0.02)

    cam_origin = tf_world_from_cam_gl.translation_m
    front_med = np.median(pts_world, axis=0)
    ray_xy = front_med[:2] - cam_origin[:2]
    ray_xy_norm = float(np.linalg.norm(ray_xy))

    # 3D PCA principal axis + true object spans along PCA eigenvectors.
    axis_w = np.array([0.0, 0.0, 1.0], dtype=np.float64)
    tilt_rad = 0.0
    if pts_world.shape[0] >= 12:
        centered = pts_world - np.mean(pts_world, axis=0, keepdims=True)
        _, _, vt = np.linalg.svd(centered, full_matrices=False)
        cand_axis = vt[0].copy()
        norm_ax = float(np.linalg.norm(cand_axis))
        if norm_ax > 1e-6:
            cand_axis /= norm_ax
            # Disambiguate sign so upright components point +Z (or +X when horizontal).
            if cand_axis[2] < 0.0 or (abs(cand_axis[2]) < 0.05 and cand_axis[0] < 0.0):
                cand_axis = -cand_axis
            axis_w = cand_axis
            tilt_rad = float(math.acos(float(np.clip(abs(axis_w[2]), 0.0, 1.0))))

    center_world = front_med.copy()
    if ray_xy_norm > 1e-4 and pts_cam.shape[0] >= 8:
        minor_app = min(span_y, max(float(x_hi - x_lo), 0.02)) if tilt_rad > 0.7 else span_y
        apparent_radius = float(np.clip(0.5 * minor_app, 0.015, 0.05))
        center_world[:2] = front_med[:2] + (ray_xy / ray_xy_norm) * apparent_radius
    center_world[2] = 0.5 * (float(z_lo) + float(z_hi))

    est_depth_x = max(float(x_hi - x_lo), span_y)
    return (
        center_world,
        (span_y, est_depth_x, span_z),
        (float(axis_w[0]), float(axis_w[1]), float(axis_w[2])),
        tilt_rad,
    )


def estimate_object_center_and_dims(
    points_cam_gl: np.ndarray,
    tf_world_from_cam_gl: Transform3D,
) -> tuple[np.ndarray, tuple[float, float, float]]:
    """Backward-compatible wrapper returning `(center_world, (width_y, depth_x, height_z))`."""
    c, dims, _, _ = estimate_object_pose_and_dims(points_cam_gl, tf_world_from_cam_gl)
    return c, dims
