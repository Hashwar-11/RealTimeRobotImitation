"""Real-time upper-body pose and hand perception using MediaPipe Tasks."""

from __future__ import annotations

from dataclasses import dataclass
from pathlib import Path
import numpy as np
import cv2
import mediapipe as mp
from mediapipe.tasks import python as mp_python
from mediapipe.tasks.python import vision as mp_vision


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
    pose_visibility: np.ndarray | None  # (33,) visibility scores in [0, 1]
    left_hand: HandObservation | None
    right_hand: HandObservation | None
    occlusion_warning: bool


class PoseHandTracker:
    """Wraps MediaPipe Tasks PoseLandmarker + HandLandmarker in VIDEO mode."""

    def __init__(
        self,
        pose_model_path: str | Path,
        hand_model_path: str | Path,
        *,
        min_pose_confidence: float = 0.5,
        min_hand_confidence: float = 0.5,
        visibility_threshold: float = 0.45,
        enable_hands: bool = True,
    ) -> None:
        pose_path = Path(pose_model_path)
        hand_path = Path(hand_model_path)
        if not pose_path.exists():
            raise FileNotFoundError(f"Pose landmarker model not found: {pose_path}")
        if enable_hands and not hand_path.exists():
            raise FileNotFoundError(f"Hand landmarker model not found: {hand_path}")

        self.visibility_threshold = float(visibility_threshold)
        self.enable_hands = bool(enable_hands)
        self._last_timestamp_ms = -1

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
        """Runs body pose + hand landmark detection on a BGR frame.

        Note: MediaPipe's handedness classifier assumes a selfie-mirrored image.
        When `mirrored=True` (default webcam selfie view), MediaPipe's reported
        'Left' corresponds to the person's left hand on screen (which we map to
        anatomical left/right consistently with pose landmarks).
        """
        ts_ms = max(int(timestamp_ms), self._last_timestamp_ms + 1)
        self._last_timestamp_ms = ts_ms

        rgb = cv2.cvtColor(bgr_frame, cv2.COLOR_BGR2RGB)
        mp_image = mp.Image(image_format=mp.ImageFormat.SRGB, data=rgb)

        pose_res = self._pose_landmarker.detect_for_video(mp_image, ts_ms)

        pose_detected = bool(pose_res.pose_landmarks and pose_res.pose_world_landmarks)
        pose_2d: np.ndarray | None = None
        pose_3d: np.ndarray | None = None
        pose_vis: np.ndarray | None = None
        occlusion_warning = not pose_detected

        if pose_detected:
            lm_2d = pose_res.pose_landmarks[0]
            lm_3d = pose_res.pose_world_landmarks[0]
            pose_2d = np.array([[p.x, p.y, p.z] for p in lm_2d], dtype=np.float64)
            pose_3d = np.array([[p.x, p.y, p.z] for p in lm_3d], dtype=np.float64)
            pose_vis = np.array(
                [getattr(p, "visibility", 1.0) for p in lm_2d], dtype=np.float64
            )
            # Flag occlusion if key upper-body joints (shoulders, elbows, wrists) have low visibility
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

        left_hand: HandObservation | None = None
        right_hand: HandObservation | None = None

        if self._hand_landmarker is not None:
            hand_res = self._hand_landmarker.detect_for_video(mp_image, ts_ms)
            if hand_res.hand_landmarks and hand_res.hand_world_landmarks:
                for lm2, lm3, cat_list in zip(
                    hand_res.hand_landmarks,
                    hand_res.hand_world_landmarks,
                    hand_res.handedness,
                ):
                    if not cat_list:
                        continue
                    raw_label = cat_list[0].category_name.lower()  # "left" or "right"
                    score = float(cat_list[0].score)
                    pts_2d = np.array([[p.x, p.y, p.z] for p in lm2], dtype=np.float64)
                    pts_3d = np.array([[p.x, p.y, p.z] for p in lm3], dtype=np.float64)

                    # Match each hand to the closest pose wrist in 2D image space when pose is available
                    # because MediaPipe's handedness label flips depending on camera mirroring.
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
                    if side == "left" and (left_hand is None or obs.score > left_hand.score):
                        left_hand = obs
                    elif side == "right" and (right_hand is None or obs.score > right_hand.score):
                        right_hand = obs

        return PerceptionResult(
            pose_detected=pose_detected,
            pose_2d=pose_2d,
            pose_3d=pose_3d,
            pose_visibility=pose_vis,
            left_hand=left_hand,
            right_hand=right_hand,
            occlusion_warning=occlusion_warning,
        )
