"""Real-time upper-body pose and hand perception with ROI wrist cropping and kinematic next-frame prediction."""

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
    """Detected or kinematically predicted 2D and 3D landmarks for a single hand."""

    handedness: str  # "left" or "right" in robot/human anatomical convention
    landmarks_2d: np.ndarray  # (21, 3) normalized image coords (x, y, z)
    landmarks_3d: np.ndarray  # (21, 3) metric world coords (meters)
    score: float
    predicted: bool = False  # True when extrapolated by constant-velocity state predictor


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


class _KinematicHandPredictor:
    """Alpha-Beta (Kalman-style constant-velocity) predictor + anatomical finger prior fallback.

    1. Tracks 3D hand landmark positions + velocities when visible.
    2. Rejects physically impossible 1-frame outlier spikes (e.g. MediaPipe flipping palm front/back).
    3. When fingers are self-occluded or between stride frames, predicts the next hand state
       using damped velocity extrapolation anchored to the visible Pose wrist/index/pinky landmarks.
    """

    def __init__(self, side: str) -> None:
        self.side = side
        self._filter_3d = OneEuroFilter(min_cutoff=0.45, beta=0.05, d_cutoff=1.0)
        self._pos_3d: np.ndarray | None = None
        self._vel_3d: np.ndarray | None = None
        self._pos_2d: np.ndarray | None = None
        self._last_t: float | None = None
        self._last_score: float = 0.0
        self._missing_count: int = 0

    def reset(self) -> None:
        self._filter_3d.reset()
        self._pos_3d = None
        self._vel_3d = None
        self._pos_2d = None
        self._last_t = None
        self._last_score = 0.0
        self._missing_count = 0

    def update_observed(self, obs: HandObservation, t_sec: float) -> HandObservation:
        raw_3d = obs.landmarks_3d.copy()
        # Center hand 3D landmarks on wrist so translation jitter doesn't corrupt finger angles
        raw_3d = raw_3d - raw_3d[HAND_WRIST : HAND_WRIST + 1]

        if self._pos_3d is not None and self._last_t is not None:
            dt = max(t_sec - self._last_t, 1e-3)
            # Outlier gate: if palm normal flips or a fingertip teleports > 3.5 cm in one frame,
            # clamp the excursion toward the predicted state so noisy detections don't twitch fingers
            pred_3d = self._pos_3d + (self._vel_3d if self._vel_3d is not None else 0.0) * min(dt, 0.05)
            diff = raw_3d - pred_3d
            dist_per_pt = np.linalg.norm(diff, axis=-1)
            outlier_mask = dist_per_pt > 0.035
            if np.any(outlier_mask):
                scale = np.minimum(0.035 / np.maximum(dist_per_pt, 1e-6), 1.0)[:, None]
                raw_3d = pred_3d + diff * scale

            filtered_3d = self._filter_3d.filter(raw_3d, t_sec)
            # Stationary hand deadband: if 2D hand landmarks barely moved, freeze 3D finger micro-jitter
            if self._pos_2d is not None:
                move_2d = float(np.mean(np.linalg.norm(obs.landmarks_2d[:, :2] - self._pos_2d[:, :2], axis=-1)))
                if move_2d < 0.014:
                    filtered_3d = 0.94 * self._pos_3d + 0.06 * filtered_3d
                elif move_2d < 0.028:
                    filtered_3d = 0.70 * self._pos_3d + 0.30 * filtered_3d

            inst_vel = (filtered_3d - self._pos_3d) / dt
            if self._vel_3d is None:
                self._vel_3d = np.clip(inst_vel, -0.35, 0.35)
            else:
                self._vel_3d = np.clip(0.25 * inst_vel + 0.75 * self._vel_3d, -0.35, 0.35)
            self._pos_3d = filtered_3d.copy()
        else:
            self._pos_3d = self._filter_3d.filter(raw_3d, t_sec)
            self._vel_3d = np.zeros_like(self._pos_3d)

        self._pos_2d = obs.landmarks_2d.copy()
        self._last_t = t_sec
        self._last_score = obs.score
        self._missing_count = 0

        return HandObservation(
            handedness=self.side,
            landmarks_2d=self._pos_2d.copy(),
            landmarks_3d=self._pos_3d.copy(),
            score=obs.score,
            predicted=False,
        )

    def predict_next(
        self,
        t_sec: float,
        pose_2d: np.ndarray | None,
        pose_3d: np.ndarray | None,
        pose_vis: np.ndarray | None,
    ) -> HandObservation | None:
        """Predicts hand landmarks during stride frames or temporary finger/hand occlusion."""
        self._missing_count += 1
        w_idx = LEFT_WRIST if self.side == "left" else RIGHT_WRIST
        i_idx = LEFT_INDEX if self.side == "left" else RIGHT_INDEX
        p_idx = LEFT_PINKY if self.side == "left" else RIGHT_PINKY

        # If we recently saw the hand (up to 18 frames / ~0.6s), extrapolate with strong velocity damping
        if self._pos_3d is not None and self._pos_2d is not None and self._last_t is not None and self._missing_count <= 18:
            dt = max(t_sec - self._last_t, 1e-3)
            self._last_t = t_sec
            # Only extrapolate during the first 2 missing frames with heavy damping, then hold steady
            if self._vel_3d is not None:
                self._vel_3d *= 0.35
                if self._missing_count <= 2:
                    self._pos_3d = self._pos_3d + self._vel_3d * min(dt, 0.03)

            # Anchor 2D overlay position to the tracked Pose wrist so the visual skeleton follows the arm
            pos_2d = self._pos_2d.copy()
            if pose_2d is not None:
                wrist_shift = pose_2d[w_idx, :2] - pos_2d[HAND_WRIST, :2]
                pos_2d[:, :2] += wrist_shift
                self._pos_2d = pos_2d

            return HandObservation(
                handedness=self.side,
                landmarks_2d=pos_2d,
                landmarks_3d=self._pos_3d.copy(),
                score=max(self._last_score * (0.92 ** self._missing_count), 0.3),
                predicted=True,
            )

        # Fallback: synthesize an oriented hand frame from BlazePose wrist/index/pinky tips
        # when the hand detector has never locked on yet but the arm is visible
        if pose_3d is not None and pose_2d is not None and pose_vis is not None:
            if pose_vis[w_idx] >= 0.4:
                return self._synthesize_from_pose(pose_2d, pose_3d, w_idx, i_idx, p_idx)

        return None

    def _synthesize_from_pose(
        self,
        pose_2d: np.ndarray,
        pose_3d: np.ndarray,
        w_idx: int,
        i_idx: int,
        p_idx: int,
    ) -> HandObservation:
        """Synthesizes a natural 21-point hand aligned with BlazePose wrist, index, and pinky keypoints."""
        pts_3d = np.zeros((21, 3), dtype=np.float64)
        w_pt = pose_3d[w_idx]
        idx_vec = pose_3d[i_idx] - w_pt
        pnk_vec = pose_3d[p_idx] - w_pt

        fwd = idx_vec + pnk_vec
        fwd_norm = float(np.linalg.norm(fwd))
        fwd = fwd / fwd_norm if fwd_norm > 1e-4 else np.array([0.0, -1.0, 0.0])

        lat = idx_vec - pnk_vec
        lat_norm = float(np.linalg.norm(lat))
        sign = 1.0 if self.side == "left" else -1.0
        lat = lat / lat_norm if lat_norm > 1e-4 else np.array([sign, 0.0, 0.0])

        normal = np.cross(fwd, lat)
        n_norm = float(np.linalg.norm(normal))
        normal = normal / n_norm if n_norm > 1e-4 else np.array([0.0, 0.0, 1.0])

        # Populate palm MCPs and relaxed extended fingers along the estimated hand basis
        spreads = [(INDEX_MCP, 0.024 * sign), (MIDDLE_MCP, 0.008 * sign), (RING_MCP, -0.008 * sign), (PINKY_MCP, -0.024 * sign)]
        for mcp_i, lat_off in spreads:
            pts_3d[mcp_i] = fwd * 0.08 + lat * lat_off
            pts_3d[mcp_i + 1] = pts_3d[mcp_i] + fwd * 0.032 + normal * 0.006
            pts_3d[mcp_i + 2] = pts_3d[mcp_i + 1] + fwd * 0.022 + normal * 0.008
            pts_3d[mcp_i + 3] = pts_3d[mcp_i + 2] + fwd * 0.016 + normal * 0.008

        pts_3d[THUMB_CMC] = fwd * 0.025 + lat * (0.028 * sign)
        pts_3d[THUMB_MCP] = pts_3d[THUMB_CMC] + fwd * 0.025 + lat * (0.018 * sign)
        pts_3d[THUMB_IP] = pts_3d[THUMB_MCP] + fwd * 0.022 + normal * 0.008
        pts_3d[THUMB_TIP] = pts_3d[THUMB_IP] + fwd * 0.018 + normal * 0.008

        pts_2d = np.tile(pose_2d[w_idx], (21, 1))
        return HandObservation(
            handedness=self.side,
            landmarks_2d=pts_2d,
            landmarks_3d=pts_3d,
            score=0.35,
            predicted=True,
        )


class PoseHandTracker:
    """Wraps MediaPipe Tasks PoseLandmarker + HandLandmarker with wrist ROI zoom & kinematic hand prediction."""

    def __init__(
        self,
        pose_model_path: str | Path,
        hand_model_path: str | Path,
        *,
        min_pose_confidence: float = 0.5,
        min_hand_confidence: float = 0.35,
        visibility_threshold: float = 0.45,
        enable_hands: bool = True,
        hand_stride: int = 2,
        inference_width: int = 384,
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

        self._left_predictor = _KinematicHandPredictor("left")
        self._right_predictor = _KinematicHandPredictor("right")

        self._pose_3d_filter = OneEuroFilter(min_cutoff=1.0, beta=0.20, d_cutoff=1.0)
        self._pose_2d_filter = OneEuroFilter(min_cutoff=1.4, beta=0.22, d_cutoff=1.0)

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
        self._roi_hand_landmarker = None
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

            # Secondary IMAGE-mode detector for zoomed-in wrist ROI rescue when full-frame misses a hand
            roi_options = mp_vision.HandLandmarkerOptions(
                base_options=mp_python.BaseOptions(model_asset_path=str(hand_path)),
                running_mode=mp_vision.RunningMode.IMAGE,
                num_hands=1,
                min_hand_detection_confidence=0.25,
                min_hand_presence_confidence=0.25,
            )
            self._roi_hand_landmarker = mp_vision.HandLandmarker.create_from_options(roi_options)

    def close(self) -> None:
        if self._pose_landmarker is not None:
            self._pose_landmarker.close()
        if self._hand_landmarker is not None:
            self._hand_landmarker.close()
        if self._roi_hand_landmarker is not None:
            self._roi_hand_landmarker.close()

    def __enter__(self) -> PoseHandTracker:
        return self

    def __exit__(self, *args: object) -> None:
        self.close()

    def _detect_hand_in_wrist_roi(
        self,
        full_rgb: np.ndarray,
        pose_2d: np.ndarray,
        side: str,
    ) -> HandObservation | None:
        """Crops a high-resolution square around the tracked wrist to rescue difficult/angled hand poses."""
        if self._roi_hand_landmarker is None:
            return None
        w_idx = LEFT_WRIST if side == "left" else RIGHT_WRIST
        i_idx = LEFT_INDEX if side == "left" else RIGHT_INDEX
        p_idx = LEFT_PINKY if side == "left" else RIGHT_PINKY

        h, w = full_rgb.shape[:2]
        # Center crop between wrist and finger tips
        cx_norm = float(0.45 * pose_2d[w_idx, 0] + 0.275 * pose_2d[i_idx, 0] + 0.275 * pose_2d[p_idx, 0])
        cy_norm = float(0.45 * pose_2d[w_idx, 1] + 0.275 * pose_2d[i_idx, 1] + 0.275 * pose_2d[p_idx, 1])

        box_half = int(max(h, w) * 0.17)
        cx, cy = int(cx_norm * w), int(cy_norm * h)
        x0, x1 = max(cx - box_half, 0), min(cx + box_half, w)
        y0, y1 = max(cy - box_half, 0), min(cy + box_half, h)
        if (x1 - x0) < 40 or (y1 - y0) < 40:
            return None

        crop = np.ascontiguousarray(full_rgb[y0:y1, x0:x1])
        mp_crop = mp.Image(image_format=mp.ImageFormat.SRGB, data=crop)
        res = self._roi_hand_landmarker.detect(mp_crop)
        if not res.hand_landmarks or not res.hand_world_landmarks:
            return None

        lm2 = res.hand_landmarks[0]
        lm3 = res.hand_world_landmarks[0]
        score = float(res.handedness[0][0].score) if res.handedness and res.handedness[0] else 0.5

        pts_2d = np.array(
            [
                [
                    (x0 + p.x * (x1 - x0)) / w,
                    (y0 + p.y * (y1 - y0)) / h,
                    p.z,
                ]
                for p in lm2
            ],
            dtype=np.float64,
        )
        pts_3d = np.array([[p.x, p.y, p.z] for p in lm3], dtype=np.float64)
        return HandObservation(
            handedness=side,
            landmarks_2d=pts_2d,
            landmarks_3d=pts_3d,
            score=score,
            predicted=False,
        )

    def process(self, bgr_frame: np.ndarray, timestamp_ms: int, mirrored: bool = True) -> PerceptionResult:
        """Runs body pose + hand landmark detection with ROI rescue and kinematic next-frame prediction."""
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
            pose_vis = np.array(
                [getattr(p, "visibility", 1.0) for p in lm_2d], dtype=np.float64
            )
            pose_2d = self._pose_2d_filter.filter(raw_2d, t_sec)
            pose_3d = self._pose_3d_filter.filter(raw_3d, t_sec)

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
            self._left_predictor.reset()
            self._right_predictor.reset()

        run_hands_this_frame = (
            self._hand_landmarker is not None
            and pose_detected
            and ((self._frame_count - 1) % self.hand_stride == 0)
        )

        if run_hands_this_frame and pose_vis is not None:
            if pose_vis[LEFT_WRIST] < 0.25 and pose_vis[RIGHT_WRIST] < 0.25:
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

            # High-res wrist ROI crop rescue if full-frame missed a visible hand
            if pose_2d is not None and pose_vis is not None:
                full_rgb: np.ndarray | None = None
                if detected_left is None and pose_vis[LEFT_WRIST] >= 0.55 and self._left_predictor._missing_count >= 4:
                    full_rgb = cv2.cvtColor(bgr_frame, cv2.COLOR_BGR2RGB)
                    roi_l = self._detect_hand_in_wrist_roi(full_rgb, pose_2d, "left")
                    if roi_l is not None and roi_l.score >= 0.60:
                        detected_left = roi_l
                if detected_right is None and pose_vis[RIGHT_WRIST] >= 0.55 and self._right_predictor._missing_count >= 4:
                    if full_rgb is None:
                        full_rgb = cv2.cvtColor(bgr_frame, cv2.COLOR_BGR2RGB)
                    roi_r = self._detect_hand_in_wrist_roi(full_rgb, pose_2d, "right")
                    if roi_r is not None and roi_r.score >= 0.60:
                        detected_right = roi_r

        # Update or predict next hand state via kinematic constant-velocity predictor
        if detected_left is not None:
            left_hand = self._left_predictor.update_observed(detected_left, t_sec)
        elif pose_detected:
            left_hand = self._left_predictor.predict_next(t_sec, pose_2d, pose_3d, pose_vis)
        else:
            left_hand = None

        if detected_right is not None:
            right_hand = self._right_predictor.update_observed(detected_right, t_sec)
        elif pose_detected:
            right_hand = self._right_predictor.predict_next(t_sec, pose_2d, pose_3d, pose_vis)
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
