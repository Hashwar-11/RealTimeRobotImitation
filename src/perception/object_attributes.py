"""Lighting-aware region color attribute extraction inside bounding boxes."""

from __future__ import annotations

import cv2
import numpy as np


def classify_region_color(
    color_bgr: np.ndarray,
    bbox_xyxy: tuple[float, float, float, float],
    *,
    min_saturation: float = 35.0,
    min_value: float = 22.0,
) -> tuple[str, float]:
    """Classifies dominant color inside the central 60% crop of `bbox_xyxy`.

    Returns `("unknown", 0.0)` when lighting is too dark/overexposed or unsaturated
    so uncertain colors are never misrepresented as high-confidence labels.
    """
    h_img, w_img = color_bgr.shape[:2]
    x1, y1, x2, y2 = bbox_xyxy
    bw = max(1.0, x2 - x1)
    bh = max(1.0, y2 - y1)

    # Focus on inner 60% to avoid tabletop background pixels along bbox edges.
    ix1 = max(0, min(w_img - 1, int(round(x1 + 0.20 * bw))))
    ix2 = max(ix1 + 1, min(w_img, int(round(x2 - 0.20 * bw))))
    iy1 = max(0, min(h_img - 1, int(round(y1 + 0.20 * bh))))
    iy2 = max(iy1 + 1, min(h_img, int(round(y2 - 0.20 * bh))))

    roi = color_bgr[iy1:iy2, ix1:ix2]
    if roi.size == 0:
        return "unknown", 0.0

    hsv = cv2.cvtColor(roi, cv2.COLOR_BGR2HSV)
    hue = hsv[:, :, 0].astype(np.float32)
    sat = hsv[:, :, 1].astype(np.float32)
    val = hsv[:, :, 2].astype(np.float32)

    valid_mask = val >= min_value
    if float(np.mean(valid_mask)) < 0.12:
        return "unknown", 0.0

    sat_mask = valid_mask & (sat >= min_saturation)
    sat_ratio = float(np.mean(sat_mask))

    if sat_ratio < 0.20:
        mean_v = float(np.mean(val[valid_mask]))
        if mean_v >= 205.0:
            return "white", 0.55
        if float(np.mean(val)) < 50.0:
            return "black", 0.55
        return "unknown", 0.25

    h_vals = hue[sat_mask]
    # OpenCV HSV hue range is [0, 179] (~2 deg per unit).
    bins: dict[str, int] = {
        "red": int(np.sum((h_vals <= 10.0) | (h_vals >= 166.0))),
        "orange": int(np.sum((h_vals > 10.0) & (h_vals <= 19.0))),
        "yellow": int(np.sum((h_vals > 19.0) & (h_vals <= 34.0))),
        "green": int(np.sum((h_vals > 34.0) & (h_vals <= 82.0))),
        "teal": int(np.sum((h_vals > 82.0) & (h_vals <= 97.0))),
        "blue": int(np.sum((h_vals > 97.0) & (h_vals <= 134.0))),
    }
    best_color, best_count = max(bins.items(), key=lambda kv: kv[1])
    total = max(int(len(h_vals)), 1)
    frac = float(best_count) / float(total)
    conf = float(np.clip(0.55 * frac + 0.45 * sat_ratio, 0.0, 0.99))
    if frac < 0.30:
        return "unknown", conf * 0.5
    return best_color, conf
