"""Real-time synchronous upper-body pose and 5-finger hand perception with confidence & boundary gating."""

from __future__ import annotations

from dataclasses import dataclass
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
    """Detected 2D and 3D landmarks for a single hand."""

    handedness: str  # "left" or "right" in robot/human anatomical convention
    landmarks_2d: np.ndarray  # (21, 3) normalized image coords (x, y, z)
    landmarks_3d: np.ndarray  # (21, 3) metric world coords (meters)
    score: float


@dataclass
class PerceptionResult:
    """Combined body pose and bilateral hand perception output for one frame."""

    pose_detected: bool
    pose_2d: np.ndarray | None  # (33, 3) normalized image coords
    pose_3d: np.ndarray | None  # (33, 3) metric world coords (hip-centered)
    pose_visibility: np.ndarray | None  # (33,) effective visibility scores in [0, 1] (penalized when off-screen)
    left_hand: HandObservation | None
    right_hand: HandObservation | None
    occlusion_warning: bool


class _SynchronousHandStabilizer:
    """Zero-delay hand landmark stabilizer (no future velocity prediction)."""

    def __init__(self, side: str) -> None:
        self.side = side
        self._filter_3d = OneEuroFilter(min_cutoff=0.85, beta=0.45, d_cutoff=1.2)
        self._pos_3d: np.ndarray | None = None
        self._pos_2d: np.ndarray | None = None
        self._last_score: float = 0.0
        self._missing_count: int = 0

    def reset(self) -> None:
        self._filter_3d.reset()
        self._pos_3d = None
        self._pos_2d = None
        self._last_score = 0.0
        self._missing_count = 0

    def update_observed(self, obs: HandObservation, t_sec: float) -> HandObservation:
        raw_3d = obs.landmarks_3d.copy()
        raw_3d = raw_3d - raw_3d[HAND_WRIST : HAND_WRIST + 1]

        filtered_3d = self._filter_3d.filter(raw_3d, t_sec)
        if self._pos_3d is not None and self._pos_2d is not None:
            move_2d = float(np.mean(np.linalg.norm(obs.landmarks_2d[:, :2] - self._pos_2d[:, :2], axis=-1)))
            if move_2d < 0.009:
                filtered_3d = self._pos_3d.copy()
            elif move_2d < 0.018:
                alpha = (move_2d - 0.009) / (0.018 - 0.009)
                filtered_3d = (1.0 - alpha) * self._pos_3d + alpha * filtered_3d

        self._pos_3d = filtered_3d.copy()
        self._pos_2d = obs.landmarks_2d.copy()
        self._last_score = obs.score
        self._missing_count = 0

        return HandObservation(
            handedness=self.side,
            landmarks_2d=self._pos_2d.copy(),
            landmarks_3d=self._pos_3d.copy(),
            score=obs.score,
        )

    def hold_current(self, pose_2d: np.ndarray | None, wrist_vis: float = 1.0) -> HandObservation | None:
        """Holds the last observed hand pose during stride frames only if the wrist is actually visible in frame."""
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
            return HandObservation(
                handedness=self.side,
                landmarks_2d=pos_2d,
                landmarks_3d=self._pos_3d.copy(),
                score=self._last_score,
            )
        return None


class PoseHandTracker:
    """Synchronous MediaPipe Tasks PoseLandmarker + HandLandmarker with off-screen confidence gating."""

    def __init__(
        self,
        pose_model_path: str | Path,
        hand_model_path: str | Path,
        *,
        min_pose_confidence: float = 0.5,
        min_hand_confidence: float = 0.4,
        visibility_threshold: float = 0.50,
        enable_hands: bool = True,
        hand_stride: int = 3,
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
        self._frame_count = 0

        self._left_stabilizer = _SynchronousHandStabilizer("left")
        self._right_stabilizer = _SynchronousHandStabilizer("right")

        self._pose_3d_filter = OneEuroFilter(min_cutoff=0.9, beta=0.50, d_cutoff=1.2)
        self._pose_2d_filter = OneEuroFilter(min_cutoff=1.2, beta=0.50, d_cutoff=1.2)
        self._last_valid_3d: np.ndarray | None = None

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

    def process(self, bgr_frame: np.ndarray, timestamp_ms: int, mirrored: bool = True) -> PerceptionResult:
        """Runs synchronous body pose + hand landmark detection with off-screen boundary & presence gating."""
        ts_ms = max(int(timestamp_ms), self._last_timestamp_ms + 1)
        self._last_timestamp_ms = ts_ms
        t_sec = ts_ms / 1000.0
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
        occlusion_warning = not pose_detected

        if pose_detected:
            lm_2d = pose_res.pose_landmarks[0]
            lm_3d = pose_res.pose_world_landmarks[0]
            raw_2d = np.array([[p.x, p.y, p.z] for p in lm_2d], dtype=np.float64)
            raw_3d = np.array([[p.x, p.y, p.z] for p in lm_3d], dtype=np.float64)

            # Effective visibility combines MediaPipe visibility * presence AND penalizes landmarks
            # that fall near or outside the camera image borders (x not in [0.03, 0.97] or y not in [0.02, 0.94])
            vis_arr = np.array(
                [
                    min(
                        float(getattr(p, "visibility", 1.0)),
                        float(getattr(p, "presence", 1.0)),
                    )
                    for p in lm_2d
                ],
                dtype=np.float64,
            )
            out_of_bounds = (
                (raw_2d[:, 0] < 0.03)
                | (raw_2d[:, 0] > 0.97)
                | (raw_2d[:, 1] < 0.02)
                | (raw_2d[:, 1] > 0.94)
            )
            vis_arr[out_of_bounds] *= 0.15
            pose_vis = vis_arr

            # Freeze low-confidence 3D landmarks BEFORE One-Euro filtering so off-screen hallucinations
            # never contaminate the filter state
            if self._last_valid_3d is not None:
                low_conf_mask = pose_vis < self.visibility_threshold
                raw_3d[low_conf_mask] = self._last_valid_3d[low_conf_mask]

            pose_2d = self._pose_2d_filter.filter(raw_2d, t_sec)
            pose_3d = self._pose_3d_filter.filter(raw_3d, t_sec)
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
            if pose_vis[LEFT_WRIST] < 0.40 and pose_vis[RIGHT_WRIST] < 0.40:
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
                    )
                    if side == "left" and (detected_left is None or obs.score > detected_left.score):
                        detected_left = obs
                    elif side == "right" and (detected_right is None or obs.score > detected_right.score):
                        detected_right = obs

        l_wrist_vis = float(pose_vis[LEFT_WRIST]) if pose_vis is not None else 0.0
        r_wrist_vis = float(pose_vis[RIGHT_WRIST]) if pose_vis is not None else 0.0

        if detected_left is not None and l_wrist_vis >= 0.40:
            left_hand = self._left_stabilizer.update_observed(detected_left, t_sec)
        elif pose_detected:
            left_hand = self._left_stabilizer.hold_current(pose_2d, wrist_vis=l_wrist_vis)
        else:
            left_hand = None

        if detected_right is not None and r_wrist_vis >= 0.40:
            right_hand = self._right_stabilizer.update_observed(detected_right, t_sec)
        elif pose_detected:
            right_hand = self._right_stabilizer.hold_current(pose_2d, wrist_vis=r_wrist_vis)
        else:
            right_hand = None

        return PerceptionResult(
            pose_detected=pose_detected,
            pose_2d=pose_2d,
            pose_3d=pose_3d,
            pose_visibility=pose_vis,
            left_hand=left_hand,
            right_hand=right_hand,
            occlusion_warning=occlusion_warning,
        )
