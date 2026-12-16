"""Real-time human pose and 5-finger hand perception with uncertainty estimation, bone-length outlier rejection, and monotonic timestamps."""

from __future__ import annotations

from concurrent.futures import Future, ThreadPoolExecutor
from dataclasses import dataclass, field
from pathlib import Path
import threading
import time
import numpy as np
import cv2
import mediapipe as mp
from mediapipe.tasks import python as mp_python
from mediapipe.tasks.python import vision as mp_vision

from imitation.filters import OneEuroFilter


# MediaPipe Pose landmark indices (BlazePose 33 landmarks)
NOSE = 0
LEFT_EYE = 2
RIGHT_EYE = 5
LEFT_EAR = 7
RIGHT_EAR = 8
LEFT_SHOULDER = 11
RIGHT_SHOULDER = 12
LEFT_ELBOW = 13
RIGHT_ELBOW = 14
LEFT_WRIST = 15
RIGHT_WRIST = 16
LEFT_PINKY = 17
RIGHT_PINKY = 18
LEFT_INDEX = 19
RIGHT_INDEX = 20
LEFT_THUMB = 21
RIGHT_THUMB = 22
LEFT_HIP = 23
RIGHT_HIP = 24

UPPER_BODY_KEYPOINTS = (
    NOSE,
    LEFT_SHOULDER,
    RIGHT_SHOULDER,
    LEFT_ELBOW,
    RIGHT_ELBOW,
    LEFT_WRIST,
    RIGHT_WRIST,
    LEFT_HIP,
    RIGHT_HIP,
)

# MediaPipe Hand 21 landmark indices
HAND_WRIST = 0
THUMB_CMC = 1
THUMB_MCP = 2
THUMB_IP = 3
THUMB_TIP = 4
INDEX_MCP = 5
INDEX_PIP = 6
INDEX_DIP = 7
INDEX_TIP = 8
MIDDLE_MCP = 9
MIDDLE_PIP = 10
MIDDLE_DIP = 11
MIDDLE_TIP = 12
RING_MCP = 13
RING_PIP = 14
RING_DIP = 15
RING_TIP = 16
PINKY_MCP = 17
PINKY_PIP = 18
PINKY_DIP = 19
PINKY_TIP = 20


@dataclass
class HandObservation:
    """Detected 2D and 3D landmarks for a single hand with confidence, validity, and uncertainty."""

    handedness: str  # "left" or "right" in robot/human anatomical convention
    landmarks_2d: np.ndarray  # (21, 3) normalized image coords (x, y, z)
    landmarks_3d: np.ndarray  # (21, 3) metric wrist-centered coords (meters)
    score: float
    timestamp: float = 0.0
    tracking_valid: bool = True
    uncertainty_m: np.ndarray = field(default_factory=lambda: np.full(21, 0.015, dtype=np.float64))
    is_held: bool = False  # True when held during interleaved hand_stride frames or brief occlusion
    is_fresh: bool = True  # Strictly True only for freshly observed (non-held) detections
    landmark_confidence: np.ndarray = field(default_factory=lambda: np.ones(21, dtype=np.float64))
    landmark_valid_mask: np.ndarray = field(default_factory=lambda: np.ones(21, dtype=bool))
    is_occluded: bool = False  # True when hands overlap or landmarks are severely degraded
    overlap_iou: float = 0.0  # 2D bounding-box IoU with the other hand
    identity_confidence: float = 1.0  # Confidence in left/right identity assignment in [0, 1]
    identity_ambiguous: bool = False  # True when left/right evidence was ambiguous
    palm_basis: np.ndarray | None = None  # (3, 3) orthonormal palm frame [x_fwd, y_lat, z_normal]
    palm_orientation_jump_rad: float = 0.0  # Geodesic palm rotation jump vs previous frame (rad)
    finger_angle_jump_rad: float = 0.0  # Peak finger bend-angle discontinuity vs previous frame (rad)
    hold_age_s: float = 0.0  # Seconds elapsed since last fresh observation (0.0 when fresh)


@dataclass
class HeadOrientationEstimate:
    """Estimated human head orientation `[yaw, pitch, roll]` in radians relative to torso frame."""

    yaw_rad: float = 0.0
    pitch_rad: float = 0.0
    roll_rad: float = 0.0
    confidence: float = 0.0
    valid: bool = False


@dataclass
class PerceptionResult:
    """Structured perception interface exposing position, confidence, visibility, timestamp, validity, and 3D uncertainty."""

    pose_detected: bool
    pose_2d: np.ndarray | None  # (33, 3) normalized image coords
    pose_3d: np.ndarray | None  # (33, 3) metric world coords (hip-centered, meters)
    pose_visibility: np.ndarray | None  # (33,) effective confidence/visibility in [0, 1]
    left_hand: HandObservation | None
    right_hand: HandObservation | None
    occlusion_warning: bool
    timestamp: float = 0.0
    tracking_valid: bool = False
    pose_confidence: np.ndarray | None = None  # (33,) raw presence*visibility confidence
    pose_uncertainty_m: np.ndarray | None = None  # (33,) estimated 1-sigma 3D uncertainty in meters
    outlier_rejected_joints: list[int] = field(default_factory=list)
    hands_overlapping: bool = False
    hand_overlap_iou: float = 0.0
    hand_identity_ambiguous: bool = False
    hand_identity_switch_event: bool = False
    hand_handedness_override_event: bool = False
    ambiguous_hand_count: int = 0
    left_hand_recovery_time_s: float = 0.0
    right_hand_recovery_time_s: float = 0.0
    head_orientation: HeadOrientationEstimate | None = None
    left_hand_in_frame: bool = False
    right_hand_in_frame: bool = False
    hand_result_age_s: float = 0.0


def estimate_head_orientation(
    pose_3d: np.ndarray | None,
    pose_2d: np.ndarray | None,
    pose_vis: np.ndarray | None,
) -> HeadOrientationEstimate:
    """Estimates human head `[yaw, pitch, roll]` (rad) in the torso frame (+yaw = turn toward anatomical left)."""
    if pose_3d is None or pose_3d.shape[0] < 13 or not np.all(np.isfinite(pose_3d[[NOSE, LEFT_EYE, RIGHT_EYE, LEFT_EAR, RIGHT_EAR, LEFT_SHOULDER, RIGHT_SHOULDER]])):
        return HeadOrientationEstimate()

    vis = pose_vis if pose_vis is not None else np.ones(33, dtype=np.float64)
    l_side_conf = max(float(vis[LEFT_EAR]), float(vis[LEFT_EYE]))
    r_side_conf = max(float(vis[RIGHT_EAR]), float(vis[RIGHT_EYE]))
    sh_conf = min(float(vis[LEFT_SHOULDER]), float(vis[RIGHT_SHOULDER]))
    conf = float(np.clip(min(float(vis[NOSE]), l_side_conf, r_side_conf, max(sh_conf, 0.35)), 0.0, 1.0))
    if conf < 0.40:
        return HeadOrientationEstimate(confidence=conf, valid=False)

    # Torso basis [x_fwd, y_left, z_up] in MediaPipe world coordinates (Y-down, -Z forward)
    gravity_up = np.array([0.0, -1.0, 0.0], dtype=np.float64)
    y_raw = pose_3d[LEFT_SHOULDER] - pose_3d[RIGHT_SHOULDER]
    y_norm = float(np.linalg.norm(y_raw))
    if y_norm < 1e-4:
        return HeadOrientationEstimate(confidence=conf, valid=False)
    y_left_raw = y_raw / y_norm
    x_raw = np.cross(y_left_raw, gravity_up)
    x_norm = float(np.linalg.norm(x_raw))
    x_fwd = (x_raw / x_norm) if x_norm > 1e-4 else np.array([0.0, 0.0, -1.0], dtype=np.float64)
    y_left = np.cross(gravity_up, x_fwd)
    y_left = y_left / max(float(np.linalg.norm(y_left)), 1e-6)

    # Use ears when reliable, else eyes as head center baseline
    if min(float(vis[LEFT_EAR]), float(vis[RIGHT_EAR])) >= 0.35:
        head_l_3d, head_r_3d = pose_3d[LEFT_EAR], pose_3d[RIGHT_EAR]
        l_idx_2d, r_idx_2d = LEFT_EAR, RIGHT_EAR
    else:
        head_l_3d, head_r_3d = pose_3d[LEFT_EYE], pose_3d[RIGHT_EYE]
        l_idx_2d, r_idx_2d = LEFT_EYE, RIGHT_EYE

    head_mid_3d = 0.5 * (head_l_3d + head_r_3d)
    nose_vec = pose_3d[NOSE] - head_mid_3d
    n_fwd = float(np.dot(nose_vec, x_fwd))
    n_left = float(np.dot(nose_vec, y_left))
    n_up = float(np.dot(nose_vec, gravity_up))

    yaw_3d = float(np.arctan2(n_left, max(n_fwd, 0.025)))
    yaw_rad = yaw_3d
    if pose_2d is not None and np.all(np.isfinite(pose_2d[[NOSE, l_idx_2d, r_idx_2d], :2])):
        ear_dx = float(pose_2d[l_idx_2d, 0] - pose_2d[r_idx_2d, 0])
        if abs(ear_dx) > 0.02:
            mid_x = 0.5 * float(pose_2d[l_idx_2d, 0] + pose_2d[r_idx_2d, 0])
            asym = float(np.clip((float(pose_2d[NOSE, 0]) - mid_x) / (0.5 * ear_dx), -0.95, 0.95))
            yaw_2d = float(np.arcsin(asym))
            yaw_rad = 0.40 * yaw_3d + 0.60 * yaw_2d

    horiz = float(np.hypot(max(n_fwd, 0.02), n_left))
    # BlazePose NOSE sits ~0.26 rad below the ear-line in neutral forward gaze
    pitch_rad = float(np.arctan2(n_up, horiz)) + 0.26

    eye_vec = pose_3d[LEFT_EYE] - pose_3d[RIGHT_EYE]
    roll_rad = float(np.arctan2(float(np.dot(eye_vec, gravity_up)), max(float(np.dot(eye_vec, y_left)), 0.015)))

    return HeadOrientationEstimate(
        yaw_rad=float(np.clip(yaw_rad, -1.35, 1.35)),
        pitch_rad=float(np.clip(pitch_rad, -0.85, 0.85)),
        roll_rad=float(np.clip(roll_rad, -0.75, 0.75)),
        confidence=conf,
        valid=True,
    )


# Finger kinematic chains (MCP, PIP, DIP, TIP) for geometric validation & discontinuity checks
_FINGER_CHAINS: tuple[tuple[int, int, int, int], ...] = (
    (THUMB_CMC, THUMB_MCP, THUMB_IP, THUMB_TIP),
    (INDEX_MCP, INDEX_PIP, INDEX_DIP, INDEX_TIP),
    (MIDDLE_MCP, MIDDLE_PIP, MIDDLE_DIP, MIDDLE_TIP),
    (RING_MCP, RING_PIP, RING_DIP, RING_TIP),
    (PINKY_MCP, PINKY_PIP, PINKY_DIP, PINKY_TIP),
)


def _hand_bbox_2d(pts_2d: np.ndarray) -> tuple[float, float, float, float]:
    """Returns `(xmin, ymin, xmax, ymax)` in normalized image coordinates."""
    xy = np.asarray(pts_2d[:, :2], dtype=np.float64)
    return (
        float(np.min(xy[:, 0])),
        float(np.min(xy[:, 1])),
        float(np.max(xy[:, 0])),
        float(np.max(xy[:, 1])),
    )


def _bbox_iou(box_a: tuple[float, float, float, float], box_b: tuple[float, float, float, float]) -> float:
    """Computes 2D Intersection-over-Union in [0, 1] between two axis-aligned boxes."""
    ix1 = max(box_a[0], box_b[0])
    iy1 = max(box_a[1], box_b[1])
    ix2 = min(box_a[2], box_b[2])
    iy2 = min(box_a[3], box_b[3])
    inter = max(0.0, ix2 - ix1) * max(0.0, iy2 - iy1)
    if inter <= 0.0:
        return 0.0
    area_a = max(0.0, box_a[2] - box_a[0]) * max(0.0, box_a[3] - box_a[1])
    area_b = max(0.0, box_b[2] - box_b[0]) * max(0.0, box_b[3] - box_b[1])
    denom = area_a + area_b - inter
    return float(inter / max(denom, 1e-9))


def compute_palm_basis_3d(pts_3d: np.ndarray, side: str) -> tuple[np.ndarray | None, float]:
    """Computes a right-handed orthonormal palm basis `[x_fwd, y_lat, z_normal]` and palm width (m).

    Returns `(None, palm_width)` if the palm geometry is degenerate/collapsed.
    """
    pts = np.asarray(pts_3d, dtype=np.float64)
    if pts.shape != (21, 3) or not np.all(np.isfinite(pts)):
        return None, 0.0

    fwd_raw = 0.5 * (pts[INDEX_MCP] + pts[RING_MCP]) - pts[HAND_WRIST]
    lat_raw = pts[INDEX_MCP] - pts[PINKY_MCP]
    palm_len = float(np.linalg.norm(fwd_raw))
    palm_width = float(np.linalg.norm(lat_raw))
    if palm_len < 0.015 or palm_width < 0.015:
        return None, palm_width

    x_fwd = fwd_raw / palm_len
    y_lat_unit = lat_raw / palm_width
    z_raw = np.cross(x_fwd, y_lat_unit)
    z_norm = float(np.linalg.norm(z_raw))
    if z_norm < 1e-4:
        return None, palm_width

    z_normal = z_raw / z_norm
    if side == "right":
        z_normal = -z_normal
    y_ortho = np.cross(z_normal, x_fwd)
    y_ortho_norm = float(np.linalg.norm(y_ortho))
    if y_ortho_norm < 1e-4:
        return None, palm_width
    y_ortho = y_ortho / y_ortho_norm
    return np.column_stack([x_fwd, y_ortho, z_normal]), palm_width


def _rotation_angle_rad(r_a: np.ndarray, r_b: np.ndarray) -> float:
    """Computes geodesic rotation angle in [0, pi] between two 3x3 orthonormal bases."""
    tr = float(np.trace(r_a.T @ r_b))
    cos_theta = float(np.clip(0.5 * (tr - 1.0), -1.0, 1.0))
    return float(np.arccos(cos_theta))


def compute_finger_bend_angles_3d(pts_3d: np.ndarray) -> np.ndarray:
    """Computes representative bend angle (rad) for each of the 5 fingers `[thumb..pinky]`."""
    pts = np.asarray(pts_3d, dtype=np.float64)
    angles = np.zeros(5, dtype=np.float64)
    for f_idx, (a_i, b_i, c_i, d_i) in enumerate(_FINGER_CHAINS):
        v0 = pts[b_i] - pts[a_i]
        v1 = pts[c_i] - pts[b_i]
        v2 = pts[d_i] - pts[c_i]
        n0, n1, n2 = float(np.linalg.norm(v0)), float(np.linalg.norm(v1)), float(np.linalg.norm(v2))
        if n0 < 1e-5 or n1 < 1e-5 or n2 < 1e-5:
            continue
        c1 = float(np.clip(np.dot(v0 / n0, v1 / n1), -1.0, 1.0))
        c2 = float(np.clip(np.dot(v1 / n1, v2 / n2), -1.0, 1.0))
        angles[f_idx] = 0.5 * (float(np.arccos(c1)) + float(np.arccos(c2)))
    return angles


def assess_hand_landmark_confidence(
    pts_2d: np.ndarray,
    pts_3d: np.ndarray,
    base_score: float,
    *,
    raw_landmark_conf: np.ndarray | None = None,
    overlap_iou: float = 0.0,
) -> tuple[np.ndarray, np.ndarray, bool]:
    """Computes per-landmark confidence `(21,)`, boolean validity mask `(21,)`, and collapse flag.

    Never fabricates landmarks: only scores genuine observed coordinates using finite checks,
    2D image-border margins, anatomical palm/phalanx plausibility, and overlap occlusion discount.
    """
    p2 = np.asarray(pts_2d, dtype=np.float64)
    p3 = np.asarray(pts_3d, dtype=np.float64)
    finite_mask = np.all(np.isfinite(p2), axis=-1) & np.all(np.isfinite(p3), axis=-1)
    if not np.all(finite_mask):
        conf = np.where(finite_mask, float(np.clip(base_score, 0.0, 1.0)), 0.0)
        return conf, finite_mask & (conf >= 0.35), True

    if raw_landmark_conf is not None and len(raw_landmark_conf) == 21:
        lm_base = np.clip(np.asarray(raw_landmark_conf, dtype=np.float64), 0.0, 1.0)
    else:
        lm_base = np.ones(21, dtype=np.float64)

    # Smooth 2D border margin penalty
    mx = np.minimum(np.clip(p2[:, 0] / 0.04, 0.0, 1.0), np.clip((1.0 - p2[:, 0]) / 0.04, 0.0, 1.0))
    my = np.minimum(np.clip(p2[:, 1] / 0.04, 0.0, 1.0), np.clip((1.0 - p2[:, 1]) / 0.04, 0.0, 1.0))
    border_w = 0.25 + 0.75 * np.minimum(mx, my)

    # Anatomical palm plausibility check
    palm_w = float(np.linalg.norm(p3[INDEX_MCP] - p3[PINKY_MCP]))
    palm_l = float(np.linalg.norm(p3[MIDDLE_MCP] - p3[HAND_WRIST]))
    is_collapsed = bool(palm_w < 0.018 or palm_l < 0.018 or palm_w > 0.32 or palm_l > 0.35)

    geom_w = np.ones(21, dtype=np.float64)
    if is_collapsed:
        geom_w[:] = 0.20
    else:
        # Check per-finger phalanx plausibility (discount collapsed/exploded segments)
        for a_i, b_i, c_i, d_i in _FINGER_CHAINS:
            for u, v in ((a_i, b_i), (b_i, c_i), (c_i, d_i)):
                seg_len = float(np.linalg.norm(p3[v] - p3[u]))
                if seg_len < 0.0025 or seg_len > 0.16:
                    geom_w[v] = min(geom_w[v], 0.30)

    overlap_discount = 1.0 - 0.55 * float(np.clip(overlap_iou, 0.0, 1.0))
    score_w = float(np.clip(base_score, 0.0, 1.0))
    conf = np.clip(score_w * lm_base * border_w * geom_w * overlap_discount, 0.0, 1.0)
    valid_mask = finite_mask & (conf >= 0.35) & (not is_collapsed)
    return conf, valid_mask, is_collapsed


@dataclass
class _RawHandCandidate:
    """Single MediaPipe HandLandmarker detection prior to left/right identity resolution."""

    raw_label: str
    score: float
    pts_2d: np.ndarray
    pts_3d: np.ndarray
    raw_landmark_conf: np.ndarray
    bbox_2d: tuple[float, float, float, float]
    wrist_xy: np.ndarray
    centroid_xy: np.ndarray


@dataclass
class _IdentityAssignmentResult:
    """Output of joint temporal + pose + handedness identity assignment."""

    left_cand: _RawHandCandidate | None = None
    right_cand: _RawHandCandidate | None = None
    left_identity_conf: float = 0.0
    right_identity_conf: float = 0.0
    hands_overlapping: bool = False
    overlap_iou: float = 0.0
    identity_ambiguous: bool = False
    ambiguous_count: int = 0
    identity_switch_event: bool = False
    handedness_override_event: bool = False


class _HandIdentityTracker:
    """Persistent left/right hand identity tracker using temporal continuity, pose wrists, and handedness.

    Resolves 1 or 2 detected hands jointly (never assigning two detections to the same side),
    discounts unreliable MediaPipe handedness during hand-to-hand overlap, filters far background
    distractor hands via pose wrist gating, and explicitly detects ambiguous identity or unsafe
    track swaps rather than silently exchanging anatomical labels.
    """

    MAX_TRACK_AGE_S = 0.60
    OVERLAP_IOU_THRESHOLD = 0.12
    OVERLAP_WRIST_DIST_THRESHOLD = 0.085
    AMBIGUITY_MARGIN = 0.055
    MAX_POSE_WRIST_ASSOC_DIST = 0.24
    SWAP_GUARD_MARGIN = 0.06

    def __init__(self) -> None:
        self._tracks: dict[str, dict[str, object]] = {}
        self._last_assigned: dict[str, tuple[np.ndarray, float]] = {}

    def reset(self) -> None:
        self._tracks.clear()
        self._last_assigned.clear()

    def _predict_track_xy(self, side: str, t_sec: float) -> tuple[np.ndarray | None, float]:
        tr = self._tracks.get(side)
        if tr is None:
            return None, 0.0
        age = max(0.0, float(t_sec) - float(tr["t"]))
        if age > self.MAX_TRACK_AGE_S:
            return None, 0.0
        pos = np.asarray(tr["xy"], dtype=np.float64)
        vel = np.asarray(tr["vel"], dtype=np.float64)
        # Keep velocity extrapolation short & damped so approaching tracks never overshoot past each other during overlap
        pred = pos + np.clip(vel * min(age, 0.035) * 0.45, -0.025, 0.025)
        freshness = float(np.clip(1.0 - age / self.MAX_TRACK_AGE_S, 0.15, 1.0))
        return pred, freshness

    def _update_track(self, side: str, xy: np.ndarray, t_sec: float) -> None:
        prev = self._tracks.get(side)
        vel = np.zeros(2, dtype=np.float64)
        if prev is not None:
            dt = float(t_sec) - float(prev["t"])
            if 1e-3 <= dt <= 0.35:
                inst_vel = (xy - np.asarray(prev["xy"], dtype=np.float64)) / dt
                vel = 0.65 * np.asarray(prev["vel"], dtype=np.float64) + 0.35 * np.clip(inst_vel, -2.0, 2.0)
        self._tracks[side] = {"xy": xy.copy(), "vel": vel, "t": float(t_sec)}

    @staticmethod
    def _mp_expected_side(raw_label: str, mirrored: bool) -> str:
        lbl = raw_label.lower()
        if mirrored:
            return "right" if lbl == "left" else "left"
        return lbl

    @staticmethod
    def _filter_pose_outliers(
        candidates: list[_RawHandCandidate],
        pose_2d: np.ndarray | None,
        pose_vis: np.ndarray | None,
    ) -> list[_RawHandCandidate]:
        """Drops background/distractor hand detections far from both visible pose wrists."""
        if (
            pose_2d is None
            or pose_vis is None
            or float(pose_vis[LEFT_WRIST]) < 0.40
            or float(pose_vis[RIGHT_WRIST]) < 0.40
        ):
            return candidates
        l_w = pose_2d[LEFT_WRIST, :2]
        r_w = pose_2d[RIGHT_WRIST, :2]
        kept: list[_RawHandCandidate] = []
        for cand in candidates:
            d_min = min(
                float(np.linalg.norm(cand.wrist_xy - l_w)),
                float(np.linalg.norm(cand.wrist_xy - r_w)),
            )
            if d_min <= _HandIdentityTracker.MAX_POSE_WRIST_ASSOC_DIST:
                kept.append(cand)
        return kept

    def _candidate_side_cost(
        self,
        cand: _RawHandCandidate,
        side: str,
        *,
        t_sec: float,
        pose_2d: np.ndarray | None,
        pose_vis: np.ndarray | None,
        mirrored: bool,
        hands_overlapping: bool,
    ) -> float:
        cost = 0.0

        # 1. Temporal track continuity (strongest cue during overlap)
        pred_xy, freshness = self._predict_track_xy(side, t_sec)
        if pred_xy is not None:
            d_track = float(np.linalg.norm(cand.wrist_xy - pred_xy))
            cost += (1.25 if hands_overlapping else 1.05) * freshness * min(d_track, 0.60)
        else:
            # Small prior penalty for assigning to an untracked side when the other side is tracked
            other_side = "right" if side == "left" else "left"
            other_pred, other_fresh = self._predict_track_xy(other_side, t_sec)
            if other_pred is not None:
                cost += 0.12 * other_fresh

        # 2. Pose-wrist proximity when wrists are visible and separated
        if (
            pose_2d is not None
            and pose_vis is not None
            and float(pose_vis[LEFT_WRIST]) >= 0.35
            and float(pose_vis[RIGHT_WRIST]) >= 0.35
        ):
            l_w = pose_2d[LEFT_WRIST, :2]
            r_w = pose_2d[RIGHT_WRIST, :2]
            wrist_sep = float(np.linalg.norm(l_w - r_w))
            if wrist_sep > 0.035:
                target_w = l_w if side == "left" else r_w
                d_pose = float(np.linalg.norm(cand.wrist_xy - target_w))
                pose_w = 1.45 * float(np.clip((wrist_sep - 0.035) / 0.10, 0.35, 1.0))
                cost += pose_w * min(d_pose, 0.60)
        elif pose_2d is not None and pose_vis is not None:
            side_idx = LEFT_WRIST if side == "left" else RIGHT_WRIST
            other_idx = RIGHT_WRIST if side == "left" else LEFT_WRIST
            if float(pose_vis[side_idx]) >= 0.35:
                cost += 0.75 * min(float(np.linalg.norm(cand.wrist_xy - pose_2d[side_idx, :2])), 0.60)
            elif float(pose_vis[other_idx]) >= 0.35:
                d_other = float(np.linalg.norm(cand.wrist_xy - pose_2d[other_idx, :2]))
                if d_other < 0.08:
                    cost += 0.35 * (0.08 - d_other) / 0.08

        # 3. MediaPipe handedness classifier (discounted so spatial+temporal alignment dominates)
        mp_side = self._mp_expected_side(cand.raw_label, mirrored)
        mp_weight = (0.05 if hands_overlapping else 0.14) * float(np.clip(cand.score, 0.0, 1.0))
        if mp_side != side:
            cost += mp_weight

        return cost

    def assign(
        self,
        candidates: list[_RawHandCandidate],
        pose_2d: np.ndarray | None,
        pose_vis: np.ndarray | None,
        t_sec: float,
        mirrored: bool,
    ) -> _IdentityAssignmentResult:
        res = _IdentityAssignmentResult()
        filtered = self._filter_pose_outliers(candidates, pose_2d, pose_vis)
        if not filtered:
            return res

        # Keep top-2 highest-scoring detections if more than 2 ever arrive
        cands = sorted(filtered, key=lambda c: c.score, reverse=True)[:2]

        pose_both_ok = (
            pose_2d is not None
            and pose_vis is not None
            and float(pose_vis[LEFT_WRIST]) >= 0.35
            and float(pose_vis[RIGHT_WRIST]) >= 0.35
        )
        l_pose_w = pose_2d[LEFT_WRIST, :2] if pose_both_ok else None
        r_pose_w = pose_2d[RIGHT_WRIST, :2] if pose_both_ok else None
        pose_wrist_sep = float(np.linalg.norm(l_pose_w - r_pose_w)) if (l_pose_w is not None and r_pose_w is not None) else 0.0

        if len(cands) == 2:
            iou = _bbox_iou(cands[0].bbox_2d, cands[1].bbox_2d)
            w_dist = float(np.linalg.norm(cands[0].wrist_xy - cands[1].wrist_xy))
            res.overlap_iou = iou
            res.hands_overlapping = bool(
                iou >= self.OVERLAP_IOU_THRESHOLD or w_dist <= self.OVERLAP_WRIST_DIST_THRESHOLD
            )

            c0_l = self._candidate_side_cost(
                cands[0], "left", t_sec=t_sec, pose_2d=pose_2d, pose_vis=pose_vis,
                mirrored=mirrored, hands_overlapping=res.hands_overlapping,
            )
            c0_r = self._candidate_side_cost(
                cands[0], "right", t_sec=t_sec, pose_2d=pose_2d, pose_vis=pose_vis,
                mirrored=mirrored, hands_overlapping=res.hands_overlapping,
            )
            c1_l = self._candidate_side_cost(
                cands[1], "left", t_sec=t_sec, pose_2d=pose_2d, pose_vis=pose_vis,
                mirrored=mirrored, hands_overlapping=res.hands_overlapping,
            )
            c1_r = self._candidate_side_cost(
                cands[1], "right", t_sec=t_sec, pose_2d=pose_2d, pose_vis=pose_vis,
                mirrored=mirrored, hands_overlapping=res.hands_overlapping,
            )

            cost_lr = c0_l + c1_r
            cost_rl = c0_r + c1_l
            margin = abs(cost_lr - cost_rl)

            if margin < self.AMBIGUITY_MARGIN:
                # Evidence is genuinely ambiguous: do NOT force left/right identity
                res.identity_ambiguous = True
                res.ambiguous_count = 2
                return res

            if cost_lr <= cost_rl:
                left_c, right_c = cands[0], cands[1]
            else:
                left_c, right_c = cands[1], cands[0]

            # Silent-swap guard: prevent sudden mutual identity exchange without pose corroboration
            if "left" in self._last_assigned and "right" in self._last_assigned:
                prev_l, t_l = self._last_assigned["left"]
                prev_r, t_r = self._last_assigned["right"]
                if 0.0 <= (t_sec - t_l) <= 0.35 and 0.0 <= (t_sec - t_r) <= 0.35:
                    direct_d = float(np.linalg.norm(left_c.wrist_xy - prev_l) + np.linalg.norm(right_c.wrist_xy - prev_r))
                    swapped_d = float(np.linalg.norm(left_c.wrist_xy - prev_r) + np.linalg.norm(right_c.wrist_xy - prev_l))
                    if swapped_d + self.SWAP_GUARD_MARGIN < direct_d:
                        pose_corrob = False
                        if pose_both_ok and l_pose_w is not None and r_pose_w is not None and pose_wrist_sep > 0.06:
                            p_dir = float(np.linalg.norm(left_c.wrist_xy - l_pose_w) + np.linalg.norm(right_c.wrist_xy - r_pose_w))
                            p_swp = float(np.linalg.norm(left_c.wrist_xy - r_pose_w) + np.linalg.norm(right_c.wrist_xy - l_pose_w))
                            pose_corrob = (p_dir + 0.05) < p_swp
                        if not pose_corrob:
                            res.identity_ambiguous = True
                            res.ambiguous_count = 2
                            res.identity_switch_event = False
                            return res
                        res.identity_switch_event = True

            id_conf = float(np.clip(margin / 0.25, 0.30, 1.0))
            res.left_cand = left_c
            res.right_cand = right_c
            res.left_identity_conf = id_conf
            res.right_identity_conf = id_conf

            # Track MediaPipe handedness disagreement separately from true anatomical identity switches
            mp_l = self._mp_expected_side(left_c.raw_label, mirrored)
            mp_r = self._mp_expected_side(right_c.raw_label, mirrored)
            if mp_l != "left" or mp_r != "right":
                res.handedness_override_event = True

            if not res.hands_overlapping or id_conf >= 0.55:
                self._update_track("left", left_c.wrist_xy, t_sec)
                self._update_track("right", right_c.wrist_xy, t_sec)
                self._last_assigned["left"] = (left_c.wrist_xy.copy(), float(t_sec))
                self._last_assigned["right"] = (right_c.wrist_xy.copy(), float(t_sec))
            return res

        # Single candidate case
        cand = cands[0]
        pred_l, _ = self._predict_track_xy("left", t_sec)
        pred_r, _ = self._predict_track_xy("right", t_sec)

        # Check if 1 candidate sits right in the middle of two active overlapping tracks (complete occlusion!)
        if pred_l is not None and pred_r is not None:
            track_sep = float(np.linalg.norm(pred_l - pred_r))
            d_l = float(np.linalg.norm(cand.wrist_xy - pred_l))
            d_r = float(np.linalg.norm(cand.wrist_xy - pred_r))
            if track_sep <= self.OVERLAP_WRIST_DIST_THRESHOLD * 1.4 or (
                d_l < 0.085 and d_r < 0.085
            ):
                res.hands_overlapping = True
                res.overlap_iou = max(res.overlap_iou, 0.50)
                if abs(d_l - d_r) < 0.035:
                    pose_sep_ok = (
                        pose_both_ok
                        and l_pose_w is not None
                        and r_pose_w is not None
                        and pose_wrist_sep > 0.06
                        and abs(float(np.linalg.norm(cand.wrist_xy - l_pose_w)) - float(np.linalg.norm(cand.wrist_xy - r_pose_w))) >= 0.04
                    )
                    if not pose_sep_ok:
                        res.identity_ambiguous = True
                        res.ambiguous_count = 1
                        res.identity_switch_event = False
                        return res

        c_l = self._candidate_side_cost(
            cand, "left", t_sec=t_sec, pose_2d=pose_2d, pose_vis=pose_vis,
            mirrored=mirrored, hands_overlapping=res.hands_overlapping,
        )
        c_r = self._candidate_side_cost(
            cand, "right", t_sec=t_sec, pose_2d=pose_2d, pose_vis=pose_vis,
            mirrored=mirrored, hands_overlapping=res.hands_overlapping,
        )
        margin = abs(c_l - c_r)

        # Explicit ambiguity detection for 1-hand candidate:
        no_spatial_context = (pred_l is None and pred_r is None) and (
            pose_2d is None
            or pose_vis is None
            or float(pose_vis[LEFT_WRIST]) < 0.35
            or float(pose_vis[RIGHT_WRIST]) < 0.35
        )
        if margin < self.AMBIGUITY_MARGIN or (no_spatial_context and cand.score < 0.58):
            res.identity_ambiguous = True
            res.ambiguous_count = 1
            return res

        chosen_side = "left" if c_l <= c_r else "right"
        other_side = "right" if chosen_side == "left" else "left"

        # 1-candidate silent-swap guard against recent prior tracks
        if chosen_side in self._last_assigned and other_side in self._last_assigned:
            prev_c, t_c = self._last_assigned[chosen_side]
            prev_o, t_o = self._last_assigned[other_side]
            if 0.0 <= (t_sec - t_c) <= 0.25 and 0.0 <= (t_sec - t_o) <= 0.25:
                d_to_c = float(np.linalg.norm(cand.wrist_xy - prev_c))
                d_to_o = float(np.linalg.norm(cand.wrist_xy - prev_o))
                if d_to_o + self.SWAP_GUARD_MARGIN < d_to_c:
                    pose_ok = False
                    if pose_both_ok and l_pose_w is not None and r_pose_w is not None:
                        w_c = l_pose_w if chosen_side == "left" else r_pose_w
                        w_o = r_pose_w if chosen_side == "left" else l_pose_w
                        pose_ok = (float(np.linalg.norm(cand.wrist_xy - w_c)) + 0.04) < float(np.linalg.norm(cand.wrist_xy - w_o))
                    if not pose_ok:
                        res.identity_ambiguous = True
                        res.ambiguous_count = 1
                        res.identity_switch_event = False
                        return res

        id_conf = float(np.clip(margin / 0.22, 0.30, 1.0))
        mp_side = self._mp_expected_side(cand.raw_label, mirrored)
        if mp_side != chosen_side:
            res.handedness_override_event = True

        if chosen_side == "left":
            res.left_cand = cand
            res.left_identity_conf = id_conf
        else:
            res.right_cand = cand
            res.right_identity_conf = id_conf

        if not res.hands_overlapping or id_conf >= 0.55:
            self._update_track(chosen_side, cand.wrist_xy, t_sec)
            self._last_assigned[chosen_side] = (cand.wrist_xy.copy(), float(t_sec))
        return res


class _SynchronousHandStabilizer:
    """Confidence- and occlusion-aware hand landmark stabilizer with palm-basis and finger-angle flip guards."""

    MAX_FINGER_SPEED_MPS = 2.8  # Maximum plausible fingertip speed relative to wrist (m/s)
    MIN_HOLD_CONFIDENCE = 0.40  # Minimum last observed hand score required to hold across stride/brief occlusion
    MAX_HOLD_FRAMES = 6  # Maximum consecutive non-observed frames before resetting stale hand state
    MAX_HOLD_AGE_S = 0.35  # Maximum elapsed time (s) since last fresh detection before resetting stale landmarks
    PALM_FLIP_THRESHOLD_RAD = 1.35  # ~77 deg single-frame palm basis flip threshold
    FINGER_JUMP_THRESHOLD_RAD = 0.85  # Single-frame finger bend jump threshold during occlusion
    RECOVERY_RAMP_FRAMES = 4  # Smooth re-acquisition ramp after occlusion/missing interval

    def __init__(self, side: str) -> None:
        self.side = side
        self._filter_3d = OneEuroFilter(min_cutoff=1.1, beta=0.35, d_cutoff=1.2)
        self._pos_3d: np.ndarray | None = None
        self._pos_2d: np.ndarray | None = None
        self._last_t: float | None = None
        self._last_score: float = 0.0
        self._missing_count: int = 0
        self._uncertainty_m = np.full(21, 0.015, dtype=np.float64)
        self._last_lm_conf = np.ones(21, dtype=np.float64)
        self._palm_basis: np.ndarray | None = None
        self._finger_angles: np.ndarray | None = None
        self._was_occluded_or_missing: bool = False
        self._occlusion_start_t: float | None = None
        self._last_recovery_time_s: float = 0.0
        self._recovery_frames_remaining: int = 0

    def reset(self) -> None:
        self._filter_3d.reset()
        self._pos_3d = None
        self._pos_2d = None
        self._last_t = None
        self._last_score = 0.0
        self._missing_count = 0
        self._uncertainty_m = np.full(21, 0.015, dtype=np.float64)
        self._last_lm_conf = np.ones(21, dtype=np.float64)
        self._palm_basis = None
        self._finger_angles = None
        self._was_occluded_or_missing = False
        self._occlusion_start_t = None
        self._recovery_frames_remaining = 0

    @property
    def last_recovery_time_s(self) -> float:
        return float(self._last_recovery_time_s)

    def update_observed(
        self,
        obs: HandObservation,
        t_sec: float,
        *,
        overlap_iou: float = 0.0,
        is_occluded: bool = False,
        identity_confidence: float = 1.0,
        raw_landmark_conf: np.ndarray | None = None,
    ) -> HandObservation:
        raw_3d = obs.landmarks_3d.copy()
        raw_3d = raw_3d - raw_3d[HAND_WRIST : HAND_WRIST + 1]

        lm_conf, valid_mask, is_collapsed = assess_hand_landmark_confidence(
            obs.landmarks_2d,
            raw_3d,
            obs.score,
            raw_landmark_conf=raw_landmark_conf,
            overlap_iou=overlap_iou,
        )

        # If landmarks are geometrically collapsed (e.g., severe overlap folding), do NOT corrupt state
        if is_collapsed and self._pos_3d is not None:
            held = self.hold_current(
                None,
                t_sec,
                wrist_vis=0.0,
                active_miss=True,
                is_occluded=True,
                overlap_iou=overlap_iou,
            )
            if held is not None:
                return held

        new_palm_basis, _ = compute_palm_basis_3d(raw_3d, self.side)
        new_finger_angles = compute_finger_bend_angles_3d(raw_3d)

        palm_jump_rad = 0.0
        finger_jump_rad = 0.0
        palm_flip_damped = False

        if self._pos_3d is not None and self._last_t is not None:
            dt = max(t_sec - self._last_t, 1e-3)

            # Check for sudden palm orientation flip
            if self._palm_basis is not None and new_palm_basis is not None:
                palm_jump_rad = _rotation_angle_rad(self._palm_basis, new_palm_basis)
                if palm_jump_rad > self.PALM_FLIP_THRESHOLD_RAD and (is_occluded or dt < 0.15):
                    # Strongly damp sudden single-frame palm flip instead of inverting the hand
                    raw_3d = 0.88 * self._pos_3d + 0.12 * raw_3d
                    lm_conf = lm_conf * 0.45
                    valid_mask = lm_conf >= 0.35
                    palm_flip_damped = True

            # Check for sudden finger-angle discontinuities
            if self._finger_angles is not None:
                f_deltas = np.abs(new_finger_angles - self._finger_angles)
                finger_jump_rad = float(np.max(f_deltas))
                if finger_jump_rad > self.FINGER_JUMP_THRESHOLD_RAD and is_occluded:
                    for f_idx, chain in enumerate(_FINGER_CHAINS):
                        if f_deltas[f_idx] > self.FINGER_JUMP_THRESHOLD_RAD:
                            for lm_i in chain:
                                raw_3d[lm_i] = 0.80 * self._pos_3d[lm_i] + 0.20 * raw_3d[lm_i]
                                lm_conf[lm_i] *= 0.50
                    valid_mask = lm_conf >= 0.35

            # Physiological velocity outlier gate (tighter during overlap occlusion)
            speed_limit = self.MAX_FINGER_SPEED_MPS * (0.55 if is_occluded else 1.0)
            max_disp = max(speed_limit * dt, 0.018 if is_occluded else 0.025)
            diff = raw_3d - self._pos_3d
            dist = np.linalg.norm(diff, axis=-1)
            outliers = dist > max_disp
            if np.any(outliers):
                scale = np.minimum(max_disp / np.maximum(dist, 1e-6), 1.0)[:, None]
                raw_3d = self._pos_3d + diff * scale
            self._uncertainty_m = 0.8 * self._uncertainty_m + 0.2 * np.clip(
                dist + (0.025 * overlap_iou if is_occluded else 0.0), 0.004, 0.09
            )

            # Smooth recovery detection when transitioning out of occlusion / missing gap
            if self._was_occluded_or_missing and not is_occluded and not is_collapsed:
                if self._occlusion_start_t is not None:
                    self._last_recovery_time_s = max(0.0, float(t_sec) - self._occlusion_start_t)
                    self._occlusion_start_t = None
                self._was_occluded_or_missing = False
                self._recovery_frames_remaining = self.RECOVERY_RAMP_FRAMES
                if dt > 0.10:
                    self._filter_3d.reset()
        elif is_occluded:
            self._was_occluded_or_missing = True
            if self._occlusion_start_t is None:
                self._occlusion_start_t = float(t_sec)

        if is_occluded:
            self._was_occluded_or_missing = True
            if self._occlusion_start_t is None:
                self._occlusion_start_t = float(t_sec)

        filtered_3d = self._filter_3d.filter(raw_3d, t_sec)

        # Apply smooth re-acquisition ramp after occlusion/separation so hands never snap
        if self._recovery_frames_remaining > 0 and self._pos_3d is not None:
            ramp_alpha = 1.0 / float(self._recovery_frames_remaining + 1)
            filtered_3d = (1.0 - ramp_alpha) * self._pos_3d + ramp_alpha * filtered_3d
            self._recovery_frames_remaining -= 1

        if self._pos_3d is not None and self._pos_2d is not None:
            move_2d = float(np.mean(np.linalg.norm(obs.landmarks_2d[:, :2] - self._pos_2d[:, :2], axis=-1)))
            if move_2d < 0.006:
                filtered_3d = 0.90 * self._pos_3d + 0.10 * filtered_3d

        self._pos_3d = filtered_3d.copy()
        self._pos_2d = obs.landmarks_2d.copy()
        self._last_t = t_sec
        self._last_score = obs.score
        self._missing_count = 0
        self._last_lm_conf = lm_conf.copy()

        # Recompute stabilized palm basis and finger angles from filtered 3D landmarks
        stab_palm_basis, _ = compute_palm_basis_3d(self._pos_3d, self.side)
        if stab_palm_basis is not None and not palm_flip_damped:
            self._palm_basis = stab_palm_basis
        self._finger_angles = compute_finger_bend_angles_3d(self._pos_3d)

        mean_lm_conf = float(np.mean(lm_conf))
        eff_score = float(np.clip(obs.score, 0.0, 1.0))
        return HandObservation(
            handedness=self.side,
            landmarks_2d=self._pos_2d.copy(),
            landmarks_3d=self._pos_3d.copy(),
            score=eff_score,
            timestamp=t_sec,
            tracking_valid=(eff_score >= 0.40 and not is_collapsed and mean_lm_conf >= 0.30),
            uncertainty_m=self._uncertainty_m.copy(),
            is_held=False,
            is_fresh=True,
            landmark_confidence=lm_conf,
            landmark_valid_mask=valid_mask,
            is_occluded=bool(is_occluded or is_collapsed),
            overlap_iou=float(overlap_iou),
            identity_confidence=float(identity_confidence),
            identity_ambiguous=False,
            palm_basis=self._palm_basis.copy() if self._palm_basis is not None else None,
            palm_orientation_jump_rad=float(palm_jump_rad),
            finger_angle_jump_rad=float(finger_jump_rad),
            hold_age_s=0.0,
        )

    def hold_current(
        self,
        pose_2d: np.ndarray | None,
        t_sec: float,
        wrist_vis: float = 1.0,
        *,
        active_miss: bool = False,
        is_occluded: bool = False,
        overlap_iou: float = 0.0,
        identity_ambiguous: bool = False,
    ) -> HandObservation | None:
        """Holds the last observed hand pose across stride frames or brief occlusion using strict TTL & confidence decay.

        Never fabricates landmarks, never marks held landmarks as fresh (`is_fresh=False`, `is_held=True`),
        and never holds missing hand positions indefinitely (`MAX_HOLD_FRAMES`, `MAX_HOLD_AGE_S`).
        """
        if self._pos_3d is None or self._pos_2d is None or self._last_t is None:
            return None

        age_s = max(0.0, float(t_sec) - self._last_t)
        self._missing_count += 2 if active_miss else 1

        if active_miss or is_occluded or identity_ambiguous:
            self._was_occluded_or_missing = True
            if self._occlusion_start_t is None:
                self._occlusion_start_t = float(t_sec)

        if (
            self._last_score < self.MIN_HOLD_CONFIDENCE
            or self._missing_count > self.MAX_HOLD_FRAMES
            or age_s > self.MAX_HOLD_AGE_S
        ):
            self.reset()
            return None

        w_idx = LEFT_WRIST if self.side == "left" else RIGHT_WRIST
        pos_2d = self._pos_2d.copy()
        # Only anchor 2D overlay translation to pose wrist when pose wrist visibility is reliable
        if pose_2d is not None and wrist_vis >= 0.45:
            wrist_shift = pose_2d[w_idx, :2] - pos_2d[HAND_WRIST, :2]
            pos_2d[:, :2] += wrist_shift
            self._pos_2d = pos_2d

        held_unc = np.clip(self._uncertainty_m * (1.15 ** self._missing_count), 0.005, 0.12)
        decayed_score = max(self._last_score * (0.94 ** self._missing_count), 0.25)
        decayed_lm_conf = np.clip(self._last_lm_conf * (0.88 ** self._missing_count), 0.0, 1.0)
        return HandObservation(
            handedness=self.side,
            landmarks_2d=pos_2d,
            landmarks_3d=self._pos_3d.copy(),
            score=decayed_score,
            timestamp=t_sec,
            tracking_valid=(
                self._missing_count <= 4
                and age_s <= 0.25
                and not identity_ambiguous
                and not is_occluded
            ),
            uncertainty_m=held_unc,
            is_held=True,
            is_fresh=False,
            landmark_confidence=decayed_lm_conf,
            landmark_valid_mask=(decayed_lm_conf >= 0.35),
            is_occluded=bool(is_occluded or active_miss),
            overlap_iou=float(overlap_iou),
            identity_confidence=0.0 if identity_ambiguous else max(0.35, 1.0 - 0.12 * self._missing_count),
            identity_ambiguous=bool(identity_ambiguous),
            palm_basis=self._palm_basis.copy() if self._palm_basis is not None else None,
            palm_orientation_jump_rad=0.0,
            finger_angle_jump_rad=0.0,
            hold_age_s=float(age_s),
        )


class _AsyncHandWorker:
    """Single-slot bounded asynchronous HandLandmarker worker with monotonic ordering and clean shutdown.

    Uses a 1-slot latest-frame mailbox (never grows an unbounded queue) so the main perception/control
    loop never blocks on HandLandmarker inference. Out-of-order timestamps are rejected, and stale results
    older than `max_result_age_s` are ignored by the consumer.
    """

    def __init__(self, hand_landmarker: object, *, max_result_age_s: float = 0.25) -> None:
        self._hand_landmarker = hand_landmarker
        self.max_result_age_s = float(max_result_age_s)
        self._lock = threading.Lock()
        self._has_work = threading.Event()
        self._stopped = False

        # Single-slot input mailbox (overwritten with latest frame to prevent queue buildup)
        self._pending_rgb: np.ndarray | None = None
        self._pending_ts_ms: int = -1
        self._last_submitted_ts_ms: int = -1

        # Latest completed result slot
        self._latest_result: object | None = None
        self._latest_result_ts_ms: int = -1
        self._last_consumed_ts_ms: int = -1
        self.last_infer_ms: float = 0.0
        self.error: str | None = None

        self._thread = threading.Thread(target=self._loop, name="async_hand_mp", daemon=True)
        self._thread.start()

    def submit(self, rgb_hand: np.ndarray, ts_ms: int) -> None:
        """Non-blocking overwrite of the 1-slot mailbox with the latest frame."""
        if self._stopped:
            return
        with self._lock:
            if ts_ms <= self._last_submitted_ts_ms:
                return
            self._pending_rgb = rgb_hand
            self._pending_ts_ms = int(ts_ms)
            self._last_submitted_ts_ms = int(ts_ms)
            self._has_work.set()

    def _loop(self) -> None:
        last_ran_ts = -1
        while not self._stopped:
            self._has_work.wait(timeout=0.1)
            with self._lock:
                self._has_work.clear()
                rgb = self._pending_rgb
                ts_ms = self._pending_ts_ms
                self._pending_rgb = None
            if self._stopped or rgb is None or ts_ms <= last_ran_ts:
                continue
            try:
                t_inf0 = time.perf_counter()
                mp_hand_image = mp.Image(image_format=mp.ImageFormat.SRGB, data=rgb)
                res = self._hand_landmarker.detect_for_video(mp_hand_image, ts_ms)
                self.last_infer_ms = (time.perf_counter() - t_inf0) * 1000.0
                last_ran_ts = ts_ms
                with self._lock:
                    if ts_ms > self._latest_result_ts_ms:
                        self._latest_result = res
                        self._latest_result_ts_ms = ts_ms
            except Exception as exc:  # noqa: BLE001
                self.error = str(exc)

    def poll_latest(self, current_t_sec: float) -> tuple[object | None, float | None]:
        """Returns `(hand_res, result_t_sec)` if a fresh, unconsumed, non-stale result is ready, else `(None, None)`."""
        with self._lock:
            res = self._latest_result
            res_ts_ms = self._latest_result_ts_ms
            if res is None or res_ts_ms <= self._last_consumed_ts_ms:
                return None, None
            res_t_sec = res_ts_ms / 1000.0
            age_s = max(0.0, float(current_t_sec) - res_t_sec)
            if age_s > self.max_result_age_s:
                # Mark stale result consumed so we never apply expired landmarks
                self._last_consumed_ts_ms = res_ts_ms
                return None, None
            self._last_consumed_ts_ms = res_ts_ms
            return res, res_t_sec

    def close(self, timeout_s: float = 2.0) -> None:
        self._stopped = True
        self._has_work.set()
        self._thread.join(timeout=timeout_s)


class PoseHandTracker:
    """Synchronous MediaPipe PoseLandmarker + HandLandmarker with bone-length consistency, velocity gating, and uncertainty."""

    # Maximum physically plausible 3D human upper-body joint speed (m/s) before flagging a monocular depth spike
    MAX_JOINT_SPEED_MPS = 4.2

    def __init__(
        self,
        pose_model_path: str | Path,
        hand_model_path: str | Path,
        *,
        min_pose_confidence: float = 0.5,
        min_hand_confidence: float = 0.28,
        visibility_threshold: float = 0.50,
        enable_hands: bool = True,
        hand_stride: int = 2,
        inference_width: int = 256,
        hand_inference_width: int = 384,
        async_hands: bool = False,
        max_async_hand_age_s: float = 0.25,
    ) -> None:
        pose_path = Path(pose_model_path)
        hand_path = Path(hand_model_path)
        if not pose_path.exists():
            raise FileNotFoundError(f"Pose landmarker model not found: {pose_path}")
        if enable_hands and not hand_path.exists():
            raise FileNotFoundError(f"Hand landmarker model not found: {hand_path}")

        self.visibility_threshold = float(visibility_threshold)
        self.enable_hands = bool(enable_hands)
        self.hand_stride = max(int(hand_stride), 1)
        self.inference_width = max(int(inference_width), 160)
        self.hand_inference_width = max(int(hand_inference_width), 160)
        self.async_hands = bool(async_hands) and self.enable_hands
        self.max_async_hand_age_s = float(max_async_hand_age_s)
        self._last_timestamp_ms = -1
        self._last_t_sec: float | None = None
        self._frame_count = 0
        self.last_preprocess_ms: float = 0.0
        self.last_pose_infer_ms: float = 0.0
        self.last_hand_infer_ms: float = 0.0
        self.last_stabilize_ms: float = 0.0
        self._async_hand_worker: _AsyncHandWorker | None = None
        self._hand_executor: ThreadPoolExecutor | None = (
            ThreadPoolExecutor(max_workers=1, thread_name_prefix="hand_mp")
            if (self.enable_hands and not self.async_hands)
            else None
        )

        self._left_stabilizer = _SynchronousHandStabilizer("left")
        self._right_stabilizer = _SynchronousHandStabilizer("right")
        self._identity_tracker = _HandIdentityTracker()

        self._pose_3d_filter = OneEuroFilter(min_cutoff=1.0, beta=0.35, d_cutoff=1.2)
        self._pose_2d_filter = OneEuroFilter(min_cutoff=1.3, beta=0.35, d_cutoff=1.2)
        self._head_rpy_filter = OneEuroFilter(min_cutoff=1.4, beta=0.30, d_cutoff=1.2)
        self._last_valid_3d: np.ndarray | None = None
        self._pose_uncertainty_m = np.full(33, 0.02, dtype=np.float64)

        # Calibrated human segment bone-length EMAs (meters) to enforce anatomical consistency
        self._bone_len_ema: dict[tuple[int, int], float] = {}

        pose_options = mp_vision.PoseLandmarkerOptions(
            base_options=mp_python.BaseOptions(model_asset_path=str(pose_path)),
            running_mode=mp_vision.RunningMode.VIDEO,
            num_poses=1,
            min_pose_detection_confidence=min_pose_confidence,
            min_pose_presence_confidence=min_pose_confidence,
            min_tracking_confidence=min_pose_confidence,
        )
        self._pose_landmarker = mp_vision.PoseLandmarker.create_from_options(pose_options)

        self._hand_landmarker = None
        if self.enable_hands:
            hand_options = mp_vision.HandLandmarkerOptions(
                base_options=mp_python.BaseOptions(model_asset_path=str(hand_path)),
                running_mode=mp_vision.RunningMode.VIDEO,
                num_hands=2,
                min_hand_detection_confidence=min_hand_confidence,
                min_hand_presence_confidence=min_hand_confidence,
                min_tracking_confidence=min(min_hand_confidence, 0.25),
            )
            self._hand_landmarker = mp_vision.HandLandmarker.create_from_options(hand_options)
            if self.async_hands:
                self._async_hand_worker = _AsyncHandWorker(
                    self._hand_landmarker,
                    max_result_age_s=self.max_async_hand_age_s,
                )

    def close(self) -> None:
        async_worker = getattr(self, "_async_hand_worker", None)
        if async_worker is not None:
            async_worker.close()
            self._async_hand_worker = None
        hand_exec = getattr(self, "_hand_executor", None)
        if hand_exec is not None:
            hand_exec.shutdown(wait=True)
            self._hand_executor = None
        if self._pose_landmarker is not None:
            self._pose_landmarker.close()
        if self._hand_landmarker is not None:
            self._hand_landmarker.close()

    def __enter__(self) -> PoseHandTracker:
        return self

    def __exit__(self, *args: object) -> None:
        self.close()

    def _enforce_anatomical_consistency_and_outlier_gate(
        self,
        raw_3d: np.ndarray,
        vis_arr: np.ndarray,
        dt: float,
    ) -> tuple[np.ndarray, list[int]]:
        """Rejects implausible 1-frame monocular 3D jumps and enforces human upper-arm/forearm bone-length stability."""
        cleaned = raw_3d.copy()
        rejected: list[int] = []

        # 1. Velocity outlier gate on upper-body joints
        if self._last_valid_3d is not None:
            max_step = max(self.MAX_JOINT_SPEED_MPS * dt, 0.04)
            for idx in UPPER_BODY_KEYPOINTS:
                if vis_arr[idx] < self.visibility_threshold:
                    # Blend low-confidence landmark smoothly toward last valid position
                    cleaned[idx] = 0.85 * self._last_valid_3d[idx] + 0.15 * cleaned[idx]
                    continue
                delta = cleaned[idx] - self._last_valid_3d[idx]
                dist = float(np.linalg.norm(delta))
                if dist > max_step:
                    rejected.append(idx)
                    cleaned[idx] = self._last_valid_3d[idx] + delta * (max_step / dist)

        # 2. Anatomical bone-length consistency constraint on upper arms and forearms
        bone_pairs = (
            (LEFT_SHOULDER, LEFT_ELBOW),
            (LEFT_ELBOW, LEFT_WRIST),
            (RIGHT_SHOULDER, RIGHT_ELBOW),
            (RIGHT_ELBOW, RIGHT_WRIST),
        )
        for p_idx, c_idx in bone_pairs:
            seg = cleaned[c_idx] - cleaned[p_idx]
            seg_len = float(np.linalg.norm(seg))
            if seg_len < 1e-4:
                continue
            pair_conf = min(float(vis_arr[p_idx]), float(vis_arr[c_idx]))
            key = (p_idx, c_idx)
            if pair_conf >= 0.70 and 0.14 <= seg_len <= 0.45:
                if key not in self._bone_len_ema:
                    self._bone_len_ema[key] = seg_len
                else:
                    self._bone_len_ema[key] = 0.96 * self._bone_len_ema[key] + 0.04 * seg_len
            if key in self._bone_len_ema:
                ref_len = self._bone_len_ema[key]
                # Clamp monocular depth foreshortening stretches within +-20% of calibrated bone length
                clamped_len = float(np.clip(seg_len, 0.80 * ref_len, 1.20 * ref_len))
                if abs(clamped_len - seg_len) > 1e-4:
                    cleaned[c_idx] = cleaned[p_idx] + seg * (clamped_len / seg_len)

        return cleaned, rejected

    @staticmethod
    def _resolve_hand_side(
        raw_label: str,
        pts_2d: np.ndarray,
        pose_2d: np.ndarray | None,
        pose_vis: np.ndarray | None,
        mirrored: bool,
    ) -> str:
        """Resolves anatomical left/right hand identity using high-confidence pose wrists or MediaPipe handedness."""
        if (
            pose_2d is not None
            and pose_vis is not None
            and float(pose_vis[LEFT_WRIST]) >= 0.35
            and float(pose_vis[RIGHT_WRIST]) >= 0.35
        ):
            hand_wrist_xy = pts_2d[HAND_WRIST, :2]
            l_wrist_xy = pose_2d[LEFT_WRIST, :2]
            r_wrist_xy = pose_2d[RIGHT_WRIST, :2]
            wrist_sep = float(np.linalg.norm(l_wrist_xy - r_wrist_xy))
            d_left = float(np.linalg.norm(hand_wrist_xy - l_wrist_xy))
            d_right = float(np.linalg.norm(hand_wrist_xy - r_wrist_xy))
            if wrist_sep > 0.04 and min(d_left, d_right) <= 0.25:
                return "left" if d_left <= d_right else "right"

        if mirrored:
            return "right" if raw_label == "left" else "left"
        return raw_label

    def process(self, bgr_frame: np.ndarray, timestamp_ms: int, mirrored: bool = True) -> PerceptionResult:
        """Runs synchronous body pose + hand landmark detection with uncertainty and outlier rejection."""
        ts_ms = max(int(timestamp_ms), self._last_timestamp_ms + 1)
        self._last_timestamp_ms = ts_ms
        t_sec = ts_ms / 1000.0
        dt = 1.0 / 30.0 if self._last_t_sec is None else max(t_sec - self._last_t_sec, 1e-3)
        self._last_t_sec = t_sec
        self._frame_count += 1

        t_pre0 = time.perf_counter()
        h, w = bgr_frame.shape[:2]
        async_worker = getattr(self, "_async_hand_worker", None)
        run_hands_this_frame = (
            self._hand_landmarker is not None
            and ((self._frame_count - 1) % self.hand_stride == 0)
        )

        # Single BGR->RGB conversion path when running hands at >= pose resolution
        rgb_hand: np.ndarray | None = None
        if run_hands_this_frame and self._hand_landmarker is not None and self.hand_inference_width >= self.inference_width:
            if w > self.hand_inference_width:
                hand_h = max(int(round(h * (self.hand_inference_width / w))), 1)
                hand_bgr = cv2.resize(bgr_frame, (self.hand_inference_width, hand_h), interpolation=cv2.INTER_LINEAR)
            else:
                hand_bgr = bgr_frame
            rgb_hand = cv2.cvtColor(hand_bgr, cv2.COLOR_BGR2RGB)
            if not rgb_hand.flags["C_CONTIGUOUS"]:
                rgb_hand = np.ascontiguousarray(rgb_hand)
            if rgb_hand.shape[1] > self.inference_width:
                new_h = max(int(round(rgb_hand.shape[0] * (self.inference_width / rgb_hand.shape[1]))), 1)
                rgb_small = cv2.resize(rgb_hand, (self.inference_width, new_h), interpolation=cv2.INTER_LINEAR)
            else:
                rgb_small = rgb_hand
        else:
            if w > self.inference_width:
                new_h = max(int(round(h * (self.inference_width / w))), 1)
                small_bgr = cv2.resize(bgr_frame, (self.inference_width, new_h), interpolation=cv2.INTER_LINEAR)
            else:
                small_bgr = bgr_frame
            rgb_small = cv2.cvtColor(small_bgr, cv2.COLOR_BGR2RGB)
        if not rgb_small.flags["C_CONTIGUOUS"]:
            rgb_small = np.ascontiguousarray(rgb_small)
        mp_image = mp.Image(image_format=mp.ImageFormat.SRGB, data=rgb_small)

        hand_future: Future | None = None
        hand_res_sync = None
        sync_hand_ms = 0.0
        if run_hands_this_frame and self._hand_landmarker is not None:
            if rgb_hand is None:
                if w > self.hand_inference_width:
                    hand_h = max(int(round(h * (self.hand_inference_width / w))), 1)
                    hand_bgr = cv2.resize(bgr_frame, (self.hand_inference_width, hand_h), interpolation=cv2.INTER_LINEAR)
                else:
                    hand_bgr = bgr_frame
                rgb_hand = cv2.cvtColor(hand_bgr, cv2.COLOR_BGR2RGB)
                if not rgb_hand.flags["C_CONTIGUOUS"]:
                    rgb_hand = np.ascontiguousarray(rgb_hand)
            if async_worker is not None:
                async_worker.submit(rgb_hand, ts_ms)
            else:
                mp_hand_image = mp.Image(image_format=mp.ImageFormat.SRGB, data=rgb_hand)
                if self._hand_executor is not None:
                    def _timed_hand_call() -> tuple[object, float]:
                        th0 = time.perf_counter()
                        out = self._hand_landmarker.detect_for_video(mp_hand_image, ts_ms)  # type: ignore[union-attr]
                        return out, (time.perf_counter() - th0) * 1000.0
                    hand_future = self._hand_executor.submit(_timed_hand_call)
                else:
                    th0 = time.perf_counter()
                    hand_res_sync = self._hand_landmarker.detect_for_video(mp_hand_image, ts_ms)
                    sync_hand_ms = (time.perf_counter() - th0) * 1000.0

        self.last_preprocess_ms = (time.perf_counter() - t_pre0) * 1000.0
        t_pose0 = time.perf_counter()
        pose_res = self._pose_landmarker.detect_for_video(mp_image, ts_ms)
        self.last_pose_infer_ms = (time.perf_counter() - t_pose0) * 1000.0

        pose_detected = bool(pose_res.pose_landmarks and pose_res.pose_world_landmarks)
        pose_2d: np.ndarray | None = None
        pose_3d: np.ndarray | None = None
        pose_vis: np.ndarray | None = None
        raw_conf: np.ndarray | None = None
        occlusion_warning = not pose_detected
        rejected_joints: list[int] = []

        t_stab0 = time.perf_counter()
        raw_2d: np.ndarray | None = None
        if pose_detected:
            lm_2d = pose_res.pose_landmarks[0]
            lm_3d = pose_res.pose_world_landmarks[0]
            raw_2d = np.array([[p.x, p.y, p.z] for p in lm_2d], dtype=np.float64)
            raw_3d = np.array([[p.x, p.y, p.z] for p in lm_3d], dtype=np.float64)

            raw_conf = np.array(
                [
                    min(
                        float(getattr(p, "visibility", 1.0)),
                        float(getattr(p, "presence", 1.0)),
                    )
                    for p in lm_2d
                ],
                dtype=np.float64,
            )

            # Smooth continuous image-border margin penalty (instead of harsh step discontinuity)
            margin_x = np.minimum(np.clip(raw_2d[:, 0] / 0.06, 0.0, 1.0), np.clip((1.0 - raw_2d[:, 0]) / 0.06, 0.0, 1.0))
            margin_y = np.minimum(np.clip(raw_2d[:, 1] / 0.04, 0.0, 1.0), np.clip((0.97 - raw_2d[:, 1]) / 0.06, 0.0, 1.0))
            border_weight = np.minimum(margin_x, margin_y)
            pose_vis = raw_conf * (0.15 + 0.85 * border_weight)

            cleaned_3d, rejected_joints = self._enforce_anatomical_consistency_and_outlier_gate(
                raw_3d, pose_vis, dt
            )

            pose_2d = self._pose_2d_filter.filter(raw_2d, t_sec)
            pose_3d = self._pose_3d_filter.filter(cleaned_3d, t_sec)

            # Update per-landmark 3D uncertainty estimate (higher when confidence is low or residual is large)
            residual_m = np.linalg.norm(raw_3d - pose_3d, axis=-1)
            conf_uncertainty = 0.008 + 0.075 * (1.0 - pose_vis) ** 2
            self._pose_uncertainty_m = 0.80 * self._pose_uncertainty_m + 0.20 * (conf_uncertainty + 0.5 * residual_m)
            self._last_valid_3d = pose_3d.copy()

            key_arm_indices = (
                LEFT_SHOULDER,
                RIGHT_SHOULDER,
                LEFT_ELBOW,
                RIGHT_ELBOW,
                LEFT_WRIST,
                RIGHT_WRIST,
            )
            if np.any(pose_vis[list(key_arm_indices)] < self.visibility_threshold):
                occlusion_warning = True

            head_est = estimate_head_orientation(pose_3d, pose_2d, pose_vis)
            if head_est.valid:
                head_filter = getattr(self, "_head_rpy_filter", None)
                if head_filter is None:
                    head_filter = OneEuroFilter(min_cutoff=1.4, beta=0.30, d_cutoff=1.2)
                    self._head_rpy_filter = head_filter
                filt_rpy = head_filter.filter(
                    np.array([head_est.yaw_rad, head_est.pitch_rad, head_est.roll_rad], dtype=np.float64),
                    t_sec,
                )
                head_est = HeadOrientationEstimate(
                    yaw_rad=float(filt_rpy[0]),
                    pitch_rad=float(filt_rpy[1]),
                    roll_rad=float(filt_rpy[2]),
                    confidence=head_est.confidence,
                    valid=True,
                )
            else:
                head_filter = getattr(self, "_head_rpy_filter", None)
                if head_filter is not None:
                    head_filter.reset()
        else:
            self._pose_2d_filter.reset()
            self._pose_3d_filter.reset()
            head_filter = getattr(self, "_head_rpy_filter", None)
            if head_filter is not None:
                head_filter.reset()
            self._last_valid_3d = None
            head_est = None

        detected_left: HandObservation | None = None
        detected_right: HandObservation | None = None
        hand_result_evaluated = False
        hand_obs_t_sec = t_sec

        self.last_hand_infer_ms = 0.0
        if async_worker is not None:
            hand_res, res_t_sec = async_worker.poll_latest(t_sec)
            if hand_res is not None:
                hand_result_evaluated = True
                self.last_hand_infer_ms = float(async_worker.last_infer_ms)
                if res_t_sec is not None:
                    hand_obs_t_sec = res_t_sec
        elif run_hands_this_frame and self._hand_landmarker is not None:
            if hand_future is not None:
                hand_res, sync_hand_ms = hand_future.result()
            else:
                hand_res = hand_res_sync
            self.last_hand_infer_ms = float(sync_hand_ms)
            hand_result_evaluated = True
        else:
            hand_res = None

        identity_tracker = getattr(self, "_identity_tracker", None)
        if identity_tracker is None:
            identity_tracker = _HandIdentityTracker()
            self._identity_tracker = identity_tracker

        raw_candidates: list[_RawHandCandidate] = []
        if hand_res is not None and hand_res.hand_landmarks and hand_res.hand_world_landmarks:
            for lm2, lm3, cat_list in zip(
                hand_res.hand_landmarks,
                hand_res.hand_world_landmarks,
                hand_res.handedness,
            ):
                if not cat_list:
                    continue
                raw_label = cat_list[0].category_name.lower()
                score = float(cat_list[0].score)
                pts_2d = np.array([[p.x, p.y, p.z] for p in lm2], dtype=np.float64)
                pts_3d = np.array([[p.x, p.y, p.z] for p in lm3], dtype=np.float64)
                raw_lm_conf = np.array(
                    [
                        min(
                            float(getattr(p, "visibility", 1.0) if getattr(p, "visibility", None) is not None else 1.0),
                            float(getattr(p, "presence", 1.0) if getattr(p, "presence", None) is not None else 1.0),
                        )
                        for p in lm2
                    ],
                    dtype=np.float64,
                )
                raw_candidates.append(
                    _RawHandCandidate(
                        raw_label=raw_label,
                        score=score,
                        pts_2d=pts_2d,
                        pts_3d=pts_3d,
                        raw_landmark_conf=raw_lm_conf,
                        bbox_2d=_hand_bbox_2d(pts_2d),
                        wrist_xy=pts_2d[HAND_WRIST, :2].copy(),
                        centroid_xy=np.mean(pts_2d[:, :2], axis=0),
                    )
                )

        id_assign = identity_tracker.assign(
            raw_candidates,
            pose_2d=pose_2d,
            pose_vis=pose_vis,
            t_sec=hand_obs_t_sec,
            mirrored=mirrored,
        )

        if id_assign.left_cand is not None:
            c = id_assign.left_cand
            detected_left = HandObservation(
                handedness="left",
                landmarks_2d=c.pts_2d,
                landmarks_3d=c.pts_3d,
                score=c.score,
                timestamp=hand_obs_t_sec,
                identity_confidence=id_assign.left_identity_conf,
                is_occluded=id_assign.hands_overlapping,
                overlap_iou=id_assign.overlap_iou,
            )

        if id_assign.right_cand is not None:
            c = id_assign.right_cand
            detected_right = HandObservation(
                handedness="right",
                landmarks_2d=c.pts_2d,
                landmarks_3d=c.pts_3d,
                score=c.score,
                timestamp=hand_obs_t_sec,
                identity_confidence=id_assign.right_identity_conf,
                is_occluded=id_assign.hands_overlapping,
                overlap_iou=id_assign.overlap_iou,
            )

        l_wrist_vis = float(pose_vis[LEFT_WRIST]) if pose_vis is not None else 0.0
        r_wrist_vis = float(pose_vis[RIGHT_WRIST]) if pose_vis is not None else 0.0

        if detected_left is not None and id_assign.left_cand is not None:
            left_hand = self._left_stabilizer.update_observed(
                detected_left,
                hand_obs_t_sec,
                overlap_iou=id_assign.overlap_iou,
                is_occluded=id_assign.hands_overlapping,
                identity_confidence=id_assign.left_identity_conf,
                raw_landmark_conf=id_assign.left_cand.raw_landmark_conf,
            )
        else:
            left_hand = self._left_stabilizer.hold_current(
                pose_2d,
                t_sec,
                wrist_vis=l_wrist_vis,
                active_miss=hand_result_evaluated,
                is_occluded=id_assign.hands_overlapping or id_assign.identity_ambiguous,
                overlap_iou=id_assign.overlap_iou,
                identity_ambiguous=id_assign.identity_ambiguous,
            )

        if detected_right is not None and id_assign.right_cand is not None:
            right_hand = self._right_stabilizer.update_observed(
                detected_right,
                hand_obs_t_sec,
                overlap_iou=id_assign.overlap_iou,
                is_occluded=id_assign.hands_overlapping,
                identity_confidence=id_assign.right_identity_conf,
                raw_landmark_conf=id_assign.right_cand.raw_landmark_conf,
            )
        else:
            right_hand = self._right_stabilizer.hold_current(
                pose_2d,
                t_sec,
                wrist_vis=r_wrist_vis,
                active_miss=hand_result_evaluated,
                is_occluded=id_assign.hands_overlapping or id_assign.identity_ambiguous,
                overlap_iou=id_assign.overlap_iou,
                identity_ambiguous=id_assign.identity_ambiguous,
            )

        sh_valid = (
            pose_detected
            and pose_vis is not None
            and min(float(pose_vis[LEFT_SHOULDER]), float(pose_vis[RIGHT_SHOULDER])) >= 0.45
        )
        left_in_frame = bool(
            (detected_left is not None and 0.02 <= float(detected_left.landmarks_2d[HAND_WRIST, 0]) <= 0.98 and 0.02 <= float(detected_left.landmarks_2d[HAND_WRIST, 1]) <= 0.98)
            or (
                pose_detected
                and raw_2d is not None
                and raw_conf is not None
                and 0.03 <= float(raw_2d[LEFT_WRIST, 0]) <= 0.97
                and 0.03 <= float(raw_2d[LEFT_WRIST, 1]) <= 0.95
                and float(raw_conf[LEFT_WRIST]) >= 0.30
            )
        )
        right_in_frame = bool(
            (detected_right is not None and 0.02 <= float(detected_right.landmarks_2d[HAND_WRIST, 0]) <= 0.98 and 0.02 <= float(detected_right.landmarks_2d[HAND_WRIST, 1]) <= 0.98)
            or (
                pose_detected
                and raw_2d is not None
                and raw_conf is not None
                and 0.03 <= float(raw_2d[RIGHT_WRIST, 0]) <= 0.97
                and 0.03 <= float(raw_2d[RIGHT_WRIST, 1]) <= 0.95
                and float(raw_conf[RIGHT_WRIST]) >= 0.30
            )
        )
        hand_age_s = max(0.0, t_sec - hand_obs_t_sec) if hand_result_evaluated else max(
            float(left_hand.hold_age_s) if left_hand is not None else 0.0,
            float(right_hand.hold_age_s) if right_hand is not None else 0.0,
        )
        self.last_stabilize_ms = max(0.0, (time.perf_counter() - t_stab0) * 1000.0 - (self.last_hand_infer_ms if hand_future is not None else 0.0))

        return PerceptionResult(
            pose_detected=pose_detected,
            pose_2d=pose_2d,
            pose_3d=pose_3d,
            pose_visibility=pose_vis,
            left_hand=left_hand,
            right_hand=right_hand,
            occlusion_warning=occlusion_warning,
            timestamp=t_sec,
            tracking_valid=bool(sh_valid),
            pose_confidence=raw_conf,
            pose_uncertainty_m=self._pose_uncertainty_m.copy() if pose_detected else None,
            outlier_rejected_joints=rejected_joints,
            hands_overlapping=id_assign.hands_overlapping,
            hand_overlap_iou=id_assign.overlap_iou,
            hand_identity_ambiguous=id_assign.identity_ambiguous,
            hand_identity_switch_event=id_assign.identity_switch_event,
            hand_handedness_override_event=id_assign.handedness_override_event,
            ambiguous_hand_count=id_assign.ambiguous_count,
            left_hand_recovery_time_s=self._left_stabilizer.last_recovery_time_s,
            right_hand_recovery_time_s=self._right_stabilizer.last_recovery_time_s,
            head_orientation=head_est,
            left_hand_in_frame=left_in_frame,
            right_hand_in_frame=right_in_frame,
            hand_result_age_s=hand_age_s,
        )
