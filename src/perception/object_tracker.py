"""IoU + constant-velocity Kalman temporal object tracker with temporal class/color voting."""

from __future__ import annotations

from dataclasses import dataclass, field
import math
from typing import Sequence

import numpy as np

from perception.perception_types import Detection2D, TrackedObject


def compute_iou_xyxy(a: tuple[float, float, float, float], b: tuple[float, float, float, float]) -> float:
    ax1, ay1, ax2, ay2 = a
    bx1, by1, bx2, by2 = b
    ix1 = max(ax1, bx1)
    iy1 = max(ay1, by1)
    ix2 = min(ax2, bx2)
    iy2 = min(ay2, by2)
    inter = max(0.0, ix2 - ix1) * max(0.0, iy2 - iy1)
    if inter <= 0.0:
        return 0.0
    area_a = max(0.0, ax2 - ax1) * max(0.0, ay2 - ay1)
    area_b = max(0.0, bx2 - bx1) * max(0.0, by2 - by1)
    union = area_a + area_b - inter
    return float(inter / max(union, 1e-6))


@dataclass
class _KalmanTrack:
    track_id: int
    object_class: str
    state: np.ndarray  # [cx, cy, w, h, vx, vy]
    cov: np.ndarray    # (6, 6)
    confidence: float
    color: str
    color_confidence: float
    hits: int
    missed_frames: int
    first_seen_s: float
    last_seen_s: float
    last_predict_s: float
    detector_backend: str
    class_votes: dict[str, float] = field(default_factory=dict)
    color_votes: dict[str, float] = field(default_factory=dict)

    def bbox(self) -> tuple[float, float, float, float]:
        cx, cy, w, h = self.state[:4]
        hw = 0.5 * max(float(w), 2.0)
        hh = 0.5 * max(float(h), 2.0)
        return (float(cx - hw), float(cy - hh), float(cx + hw), float(cy + hh))


class IoUKalmanObjectTracker:
    """Maintains persistent track IDs and temporal class/color stability across frames."""

    def __init__(
        self,
        *,
        iou_threshold: float = 0.15,
        max_center_dist_px: float = 75.0,
        max_missed_frames: int = 12,
        max_stale_age_s: float = 1.5,
    ) -> None:
        self.iou_threshold = float(iou_threshold)
        self.max_center_dist_px = float(max_center_dist_px)
        self.max_missed_frames = int(max_missed_frames)
        self.max_stale_age_s = float(max_stale_age_s)
        self._next_track_id = 1
        self._tracks: dict[int, _KalmanTrack] = {}

    def reset(self) -> None:
        self._next_track_id = 1
        self._tracks.clear()

    def _predict_track(self, tr: _KalmanTrack, timestamp_s: float) -> float:
        dt = float(np.clip(timestamp_s - tr.last_predict_s, 0.0, 0.5))
        tr.last_predict_s = float(timestamp_s)
        if dt <= 0.0:
            return 0.0
        F = np.eye(6, dtype=np.float64)
        F[0, 4] = dt
        F[1, 5] = dt
        # Preserve constant-velocity momentum when actively tracked; damp mildly only while coasting.
        if tr.missed_frames > 0:
            F[4, 4] = 0.90
            F[5, 5] = 0.90
        Q = np.diag([4.0, 4.0, 4.0, 4.0, 3600.0, 3600.0]) * max(dt, 0.01)
        tr.state = F @ tr.state
        tr.state[2] = max(tr.state[2], 4.0)
        tr.state[3] = max(tr.state[3], 4.0)
        tr.cov = F @ tr.cov @ F.T + Q
        return dt

    def _update_track(self, tr: _KalmanTrack, det: Detection2D, color: str, color_conf: float) -> None:
        cx, cy = det.center_xy
        z = np.array([cx, cy, det.width_px, det.height_px], dtype=np.float64)
        H = np.zeros((4, 6), dtype=np.float64)
        H[:4, :4] = np.eye(4, dtype=np.float64)
        R = np.diag([4.0, 4.0, 9.0, 9.0])
        y = z - H @ tr.state
        S = H @ tr.cov @ H.T + R
        K = tr.cov @ H.T @ np.linalg.inv(S)
        tr.state = tr.state + K @ y
        tr.state[2] = max(tr.state[2], 4.0)
        tr.state[3] = max(tr.state[3], 4.0)
        tr.cov = (np.eye(6) - K @ H) @ tr.cov

        # Exponentially decayed temporal class voting reduces single-frame occlusion label flips.
        for k in list(tr.class_votes.keys()):
            tr.class_votes[k] *= 0.80
        tr.class_votes[det.object_class] = tr.class_votes.get(det.object_class, 0.0) + float(det.confidence)
        tr.object_class = max(tr.class_votes.items(), key=lambda kv: kv[1])[0]

        tr.confidence = 0.60 * tr.confidence + 0.40 * det.confidence
        if color != "unknown":
            for k in list(tr.color_votes.keys()):
                tr.color_votes[k] *= 0.80
            tr.color_votes[color] = tr.color_votes.get(color, 0.0) + max(float(color_conf), 0.35)
            tr.color = max(tr.color_votes.items(), key=lambda kv: kv[1])[0]
            tr.color_confidence = max(float(color_conf), 0.65 * tr.color_confidence)
        elif tr.color == "unknown":
            tr.color_confidence = float(color_conf)

        tr.hits += 1
        tr.missed_frames = 0
        tr.last_seen_s = float(det.timestamp_s)
        tr.detector_backend = det.detector_backend

    def update(
        self,
        detections: Sequence[Detection2D],
        *,
        timestamp_s: float,
        colors: Sequence[tuple[str, float]] | None = None,
    ) -> list[TrackedObject]:
        max_dt = 0.0
        for tr in self._tracks.values():
            dt = self._predict_track(tr, timestamp_s)
            if dt > max_dt:
                max_dt = dt

        det_list = list(detections)
        color_list = (
            list(colors)
            if colors is not None
            else [(d.color_hint or "unknown", 0.7 if d.color_hint else 0.0) for d in det_list]
        )

        # Association combining IoU + velocity-aware center gating + color/class agreement.
        pairs: list[tuple[float, int, int]] = []
        for tid, tr in self._tracks.items():
            tb = tr.bbox()
            tcx = 0.5 * (tb[0] + tb[2])
            tcy = 0.5 * (tb[1] + tb[3])
            speed_px_s = math.hypot(float(tr.state[4]), float(tr.state[5]))
            gate_dist = max(self.max_center_dist_px, speed_px_s * max(max_dt, 0.04) * 1.8 + 45.0)
            for didx, det in enumerate(det_list):
                c_name, _ = color_list[didx]
                same_class = det.object_class == tr.object_class
                same_color = (c_name == tr.color) and (c_name != "unknown")
                iou = compute_iou_xyxy(tb, det.bbox_xyxy)
                if not same_class and not (same_color and iou >= 0.25):
                    continue
                dcx, dcy = det.center_xy
                dist = math.hypot(dcx - tcx, dcy - tcy)
                if iou < self.iou_threshold and dist > gate_dist:
                    continue
                score = iou + max(0.0, 1.0 - dist / max(gate_dist, 1.0)) * 0.65
                if same_class:
                    score += 0.25
                if same_color:
                    score += 0.20
                pairs.append((score, tid, didx))

        pairs.sort(key=lambda item: item[0], reverse=True)
        matched_tracks: set[int] = set()
        matched_dets: set[int] = set()
        for _score, tid, didx in pairs:
            if tid in matched_tracks or didx in matched_dets:
                continue
            c_name, c_conf = color_list[didx]
            self._update_track(self._tracks[tid], det_list[didx], c_name, c_conf)
            matched_tracks.add(tid)
            matched_dets.add(didx)

        # Unmatched single-track fallback for high-speed impulses (e.g. 80 px/frame on cold start).
        unmatched_t = [tid for tid in self._tracks if tid not in matched_tracks]
        unmatched_d = [didx for didx in range(len(det_list)) if didx not in matched_dets]
        if len(unmatched_t) == 1 and len(unmatched_d) == 1:
            tid = unmatched_t[0]
            didx = unmatched_d[0]
            tr = self._tracks[tid]
            det = det_list[didx]
            c_name, c_conf = color_list[didx]
            dist = math.hypot(det.center_xy[0] - float(tr.state[0]), det.center_xy[1] - float(tr.state[1]))
            if (
                det.object_class == tr.object_class
                and (c_name == tr.color or tr.color == "unknown")
                and dist <= 110.0
            ):
                self._update_track(tr, det, c_name, c_conf)
                matched_tracks.add(tid)
                matched_dets.add(didx)

        # Unmatched active tracks become temporarily occluded/missed, or expire if stale.
        to_remove: list[int] = []
        for tid, tr in self._tracks.items():
            if tid in matched_tracks:
                continue
            tr.missed_frames += 1
            tr.confidence = max(0.0, tr.confidence * 0.92)
            age_s = float(timestamp_s) - tr.last_seen_s
            if tr.missed_frames > self.max_missed_frames or age_s > self.max_stale_age_s:
                to_remove.append(tid)
        for tid in to_remove:
            del self._tracks[tid]

        # Spawn tracks for unmatched new detections.
        for didx, det in enumerate(det_list):
            if didx in matched_dets:
                continue
            cx, cy = det.center_xy
            c_name, c_conf = color_list[didx]
            tid = self._next_track_id
            self._next_track_id += 1
            self._tracks[tid] = _KalmanTrack(
                track_id=tid,
                object_class=det.object_class,
                state=np.array([cx, cy, max(det.width_px, 4.0), max(det.height_px, 4.0), 0.0, 0.0], dtype=np.float64),
                cov=np.diag([16.0, 16.0, 16.0, 16.0, 2500.0, 2500.0]),
                confidence=float(det.confidence),
                color=c_name,
                color_confidence=float(c_conf),
                hits=1,
                missed_frames=0,
                first_seen_s=float(timestamp_s),
                last_seen_s=float(timestamp_s),
                last_predict_s=float(timestamp_s),
                detector_backend=det.detector_backend,
                class_votes={det.object_class: float(det.confidence)},
                color_votes={c_name: max(float(c_conf), 0.35)} if c_name != "unknown" else {},
            )

        out: list[TrackedObject] = []
        for tr in sorted(self._tracks.values(), key=lambda t: t.track_id):
            bbox = tr.bbox()
            out.append(
                TrackedObject(
                    track_id=tr.track_id,
                    object_class=tr.object_class,
                    bbox_xyxy=bbox,
                    confidence=float(tr.confidence),
                    color=tr.color,
                    color_confidence=float(tr.color_confidence),
                    velocity_px_per_s=(float(tr.state[4]), float(tr.state[5])),
                    visible=(tr.missed_frames == 0),
                    missed_frames=tr.missed_frames,
                    hits=tr.hits,
                    first_seen_s=tr.first_seen_s,
                    last_seen_s=tr.last_seen_s,
                    approximate_size_px=(bbox[2] - bbox[0], bbox[3] - bbox[1]),
                    detector_backend=tr.detector_backend,
                )
            )
        return out
