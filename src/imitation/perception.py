"""Real-time human pose and 5-finger hand perception with uncertainty estimation, bone-length outlier rejection, and monotonic timestamps."""

from __future__ import annotations

from dataclasses import dataclass, field
from pathlib import Path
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
    is_held: bool = False  # True when held during interleaved hand_stride frames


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


class _SynchronousHandStabilizer:
    """Confidence-aware hand landmark stabilizer with physiological velocity outlier rejection."""

    MAX_FINGER_SPEED_MPS = 2.8  # Maximum plausible fingertip speed relative to wrist (m/s)

    def __init__(self, side: str) -> None:
        self.side = side
        self._filter_3d = OneEuroFilter(min_cutoff=1.1, beta=0.35, d_cutoff=1.2)
        self._pos_3d: np.ndarray | None = None
        self._pos_2d: np.ndarray | None = None
        self._last_t: float | None = None
        self._last_score: float = 0.0
        self._missing_count: int = 0
        self._uncertainty_m = np.full(21, 0.015, dtype=np.float64)

    def reset(self) -> None:
        self._filter_3d.reset()
        self._pos_3d = None
        self._pos_2d = None
        self._last_t = None
        self._last_score = 0.0
        self._missing_count = 0
        self._uncertainty_m = np.full(21, 0.015, dtype=np.float64)

    def update_observed(self, obs: HandObservation, t_sec: float) -> HandObservation:
        raw_3d = obs.landmarks_3d.copy()
        raw_3d = raw_3d - raw_3d[HAND_WRIST : HAND_WRIST + 1]

        if self._pos_3d is not None and self._last_t is not None:
            dt = max(t_sec - self._last_t, 1e-3)
            max_disp = max(self.MAX_FINGER_SPEED_MPS * dt, 0.025)
            diff = raw_3d - self._pos_3d
            dist = np.linalg.norm(diff, axis=-1)
            outliers = dist > max_disp
            if np.any(outliers):
                scale = np.minimum(max_disp / np.maximum(dist, 1e-6), 1.0)[:, None]
                raw_3d = self._pos_3d + diff * scale
            self._uncertainty_m = 0.8 * self._uncertainty_m + 0.2 * np.clip(dist, 0.004, 0.08)

        filtered_3d = self._filter_3d.filter(raw_3d, t_sec)
        if self._pos_3d is not None and self._pos_2d is not None:
            move_2d = float(np.mean(np.linalg.norm(obs.landmarks_2d[:, :2] - self._pos_2d[:, :2], axis=-1)))
            if move_2d < 0.006:
                filtered_3d = 0.90 * self._pos_3d + 0.10 * filtered_3d

        self._pos_3d = filtered_3d.copy()
        self._pos_2d = obs.landmarks_2d.copy()
        self._last_t = t_sec
        self._last_score = obs.score
        self._missing_count = 0

        return HandObservation(
            handedness=self.side,
            landmarks_2d=self._pos_2d.copy(),
            landmarks_3d=self._pos_3d.copy(),
            score=obs.score,
            timestamp=t_sec,
            tracking_valid=obs.score >= 0.40,
            uncertainty_m=self._uncertainty_m.copy(),
            is_held=False,
        )

    def hold_current(self, pose_2d: np.ndarray | None, t_sec: float, wrist_vis: float = 1.0) -> HandObservation | None:
        """Holds the last observed hand pose during stride frames while growing uncertainty."""
        if wrist_vis < 0.45:
            self.reset()
            return None
        self._missing_count += 1
        if self._pos_3d is not None and self._pos_2d is not None and self._missing_count <= 10:
            w_idx = LEFT_WRIST if self.side == "left" else RIGHT_WRIST
            pos_2d = self._pos_2d.copy()
            if pose_2d is not None:
                wrist_shift = pose_2d[w_idx, :2] - pos_2d[HAND_WRIST, :2]
                pos_2d[:, :2] += wrist_shift
                self._pos_2d = pos_2d
            held_unc = np.clip(self._uncertainty_m * (1.15 ** self._missing_count), 0.005, 0.12)
            return HandObservation(
                handedness=self.side,
                landmarks_2d=pos_2d,
                landmarks_3d=self._pos_3d.copy(),
                score=max(self._last_score * (0.94 ** self._missing_count), 0.25),
                timestamp=t_sec,
                tracking_valid=self._missing_count <= 4,
                uncertainty_m=held_unc,
                is_held=True,
            )
        return None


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
        min_hand_confidence: float = 0.4,
        visibility_threshold: float = 0.50,
        enable_hands: bool = True,
        hand_stride: int = 2,
        inference_width: int = 256,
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
        self._last_timestamp_ms = -1
        self._last_t_sec: float | None = None
        self._frame_count = 0

        self._left_stabilizer = _SynchronousHandStabilizer("left")
        self._right_stabilizer = _SynchronousHandStabilizer("right")

        self._pose_3d_filter = OneEuroFilter(min_cutoff=1.0, beta=0.35, d_cutoff=1.2)
        self._pose_2d_filter = OneEuroFilter(min_cutoff=1.3, beta=0.35, d_cutoff=1.2)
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
                min_tracking_confidence=min_hand_confidence,
            )
            self._hand_landmarker = mp_vision.HandLandmarker.create_from_options(hand_options)

    def close(self) -> None:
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

    def process(self, bgr_frame: np.ndarray, timestamp_ms: int, mirrored: bool = True) -> PerceptionResult:
        """Runs synchronous body pose + hand landmark detection with uncertainty and outlier rejection."""
        ts_ms = max(int(timestamp_ms), self._last_timestamp_ms + 1)
        self._last_timestamp_ms = ts_ms
        t_sec = ts_ms / 1000.0
        dt = 1.0 / 30.0 if self._last_t_sec is None else max(t_sec - self._last_t_sec, 1e-3)
        self._last_t_sec = t_sec
        self._frame_count += 1

        h, w = bgr_frame.shape[:2]
        if w > self.inference_width:
            new_h = max(int(round(h * (self.inference_width / w))), 1)
            small_bgr = cv2.resize(bgr_frame, (self.inference_width, new_h), interpolation=cv2.INTER_LINEAR)
        else:
            small_bgr = bgr_frame

        rgb_small = np.ascontiguousarray(cv2.cvtColor(small_bgr, cv2.COLOR_BGR2RGB))
        mp_image = mp.Image(image_format=mp.ImageFormat.SRGB, data=rgb_small)

        pose_res = self._pose_landmarker.detect_for_video(mp_image, ts_ms)

        pose_detected = bool(pose_res.pose_landmarks and pose_res.pose_world_landmarks)
        pose_2d: np.ndarray | None = None
        pose_3d: np.ndarray | None = None
        pose_vis: np.ndarray | None = None
        raw_conf: np.ndarray | None = None
        occlusion_warning = not pose_detected
        rejected_joints: list[int] = []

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
        else:
            self._pose_2d_filter.reset()
            self._pose_3d_filter.reset()
            self._last_valid_3d = None
            self._left_stabilizer.reset()
            self._right_stabilizer.reset()

        run_hands_this_frame = (
            self._hand_landmarker is not None
            and pose_detected
            and ((self._frame_count - 1) % self.hand_stride == 0)
        )

        if run_hands_this_frame and pose_vis is not None:
            if pose_vis[LEFT_WRIST] < 0.35 and pose_vis[RIGHT_WRIST] < 0.35:
                run_hands_this_frame = False

        detected_left: HandObservation | None = None
        detected_right: HandObservation | None = None

        if run_hands_this_frame and self._hand_landmarker is not None:
            hand_res = self._hand_landmarker.detect_for_video(mp_image, ts_ms)
            if hand_res.hand_landmarks and hand_res.hand_world_landmarks:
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

                    if pose_2d is not None:
                        hand_wrist_xy = pts_2d[HAND_WRIST, :2]
                        d_left = float(np.linalg.norm(hand_wrist_xy - pose_2d[LEFT_WRIST, :2]))
                        d_right = float(np.linalg.norm(hand_wrist_xy - pose_2d[RIGHT_WRIST, :2]))
                        side = "left" if d_left <= d_right else "right"
                    else:
                        if mirrored:
                            side = "right" if raw_label == "left" else "left"
                        else:
                            side = raw_label

                    obs = HandObservation(
                        handedness=side,
                        landmarks_2d=pts_2d,
                        landmarks_3d=pts_3d,
                        score=score,
                        timestamp=t_sec,
                    )
                    if side == "left" and (detected_left is None or obs.score > detected_left.score):
                        detected_left = obs
                    elif side == "right" and (detected_right is None or obs.score > detected_right.score):
                        detected_right = obs

        l_wrist_vis = float(pose_vis[LEFT_WRIST]) if pose_vis is not None else 0.0
        r_wrist_vis = float(pose_vis[RIGHT_WRIST]) if pose_vis is not None else 0.0

        if detected_left is not None and l_wrist_vis >= 0.35:
            left_hand = self._left_stabilizer.update_observed(detected_left, t_sec)
        elif pose_detected:
            left_hand = self._left_stabilizer.hold_current(pose_2d, t_sec, wrist_vis=l_wrist_vis)
        else:
            left_hand = None

        if detected_right is not None and r_wrist_vis >= 0.35:
            right_hand = self._right_stabilizer.update_observed(detected_right, t_sec)
        elif pose_detected:
            right_hand = self._right_stabilizer.hold_current(pose_2d, t_sec, wrist_vis=r_wrist_vis)
        else:
            right_hand = None

        sh_valid = (
            pose_detected
            and pose_vis is not None
            and min(float(pose_vis[LEFT_SHOULDER]), float(pose_vis[RIGHT_SHOULDER])) >= 0.45
        )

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
        )
