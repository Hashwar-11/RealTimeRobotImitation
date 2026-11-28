"""Side-by-side visualization, skeleton overlay, and live HUD telemetry."""

from __future__ import annotations

import cv2
import numpy as np

from imitation.metrics import FrameMetrics
from imitation.perception import (
    LEFT_ELBOW,
    LEFT_HIP,
    LEFT_SHOULDER,
    LEFT_WRIST,
    NOSE,
    RIGHT_ELBOW,
    RIGHT_HIP,
    RIGHT_SHOULDER,
    RIGHT_WRIST,
    HandObservation,
    PerceptionResult,
)


UPPER_BODY_EDGES = (
    (LEFT_SHOULDER, RIGHT_SHOULDER),
    (LEFT_HIP, RIGHT_HIP),
    (LEFT_SHOULDER, LEFT_HIP),
    (RIGHT_SHOULDER, RIGHT_HIP),
    (LEFT_SHOULDER, LEFT_ELBOW),
    (LEFT_ELBOW, LEFT_WRIST),
    (RIGHT_SHOULDER, RIGHT_ELBOW),
    (RIGHT_ELBOW, RIGHT_WRIST),
    (NOSE, LEFT_SHOULDER),
    (NOSE, RIGHT_SHOULDER),
)

HAND_EDGES = (
    (0, 1), (1, 2), (2, 3), (3, 4),
    (0, 5), (5, 6), (6, 7), (7, 8),
    (0, 9), (9, 10), (10, 11), (11, 12),
    (0, 13), (13, 14), (14, 15), (15, 16),
    (0, 17), (17, 18), (18, 19), (19, 20),
    (5, 9), (9, 13), (13, 17),
)


def _draw_hand(frame: np.ndarray, hand: HandObservation | None, color: tuple[int, int, int]) -> None:
    if hand is None:
        return
    h, w = frame.shape[:2]
    pts = hand.landmarks_2d
    for a, b in HAND_EDGES:
        pa = (int(pts[a, 0] * w), int(pts[a, 1] * h))
        pb = (int(pts[b, 0] * w), int(pts[b, 1] * h))
        cv2.line(frame, pa, pb, color, 2, cv2.LINE_AA)
    for i in range(len(pts)):
        p = (int(pts[i, 0] * w), int(pts[i, 1] * h))
        cv2.circle(frame, p, 3, (255, 255, 255), -1, cv2.LINE_AA)


def draw_skeleton_overlay(bgr_frame: np.ndarray, obs: PerceptionResult) -> np.ndarray:
    """Draws upper-body pose and bilateral hand skeletons on a copy of the camera frame."""
    canvas = bgr_frame.copy()
    h, w = canvas.shape[:2]

    if obs.pose_detected and obs.pose_2d is not None:
        pts = obs.pose_2d
        vis = obs.pose_visibility if obs.pose_visibility is not None else np.ones(len(pts))
        for a, b in UPPER_BODY_EDGES:
            pa = (int(pts[a, 0] * w), int(pts[a, 1] * h))
            pb = (int(pts[b, 0] * w), int(pts[b, 1] * h))
            low_conf = vis[a] < 0.45 or vis[b] < 0.45
            edge_color = (0, 165, 255) if low_conf else (80, 230, 120)
            cv2.line(canvas, pa, pb, edge_color, 3, cv2.LINE_AA)

        for idx in (
            NOSE,
            LEFT_SHOULDER,
            RIGHT_SHOULDER,
            LEFT_ELBOW,
            RIGHT_ELBOW,
            LEFT_WRIST,
            RIGHT_WRIST,
            LEFT_HIP,
            RIGHT_HIP,
        ):
            p = (int(pts[idx, 0] * w), int(pts[idx, 1] * h))
            dot_color = (0, 120, 255) if vis[idx] < 0.45 else (255, 255, 255)
            cv2.circle(canvas, p, 5, dot_color, -1, cv2.LINE_AA)

    _draw_hand(canvas, obs.left_hand, (255, 200, 60))
    _draw_hand(canvas, obs.right_hand, (255, 110, 200))
    return canvas


def compose_side_by_side(
    human_bgr: np.ndarray,
    robot_bgr: np.ndarray,
    metrics: FrameMetrics,
    *,
    camera_preset: str,
    mirror_robot: bool,
    recording: bool = False,
    stereo_ego_bgr: tuple[np.ndarray, np.ndarray] | None = None,
    autonomous_mode: bool = False,
    recording_feedback_banner: str | None = None,
) -> np.ndarray:
    """Builds the side-by-side frame (human left, Revo humanoid right) with binocular ego PIP and telemetry HUD."""
    target_h = robot_bgr.shape[0]
    if human_bgr.shape[0] != target_h:
        scale = target_h / max(human_bgr.shape[0], 1)
        new_w = max(int(round(human_bgr.shape[1] * scale)), 1)
        human_resized = cv2.resize(human_bgr, (new_w, target_h), interpolation=cv2.INTER_AREA)
    else:
        human_resized = human_bgr

    robot_panel = robot_bgr.copy()

    # Overlay HumanPlus Binocular Egocentric Stereo Vision PIP in top-right of robot panel
    if stereo_ego_bgr is not None:
        l_eye, r_eye = stereo_ego_bgr
        stereo_bar = np.hstack([l_eye, np.full((l_eye.shape[0], 2, 3), 200, dtype=np.uint8), r_eye])
        sh, sw = stereo_bar.shape[:2]
        x1 = robot_panel.shape[1] - 10
        x0 = max(x1 - sw, 0)
        y0 = 40
        y1 = min(y0 + sh, robot_panel.shape[0] - 10)
        if (x1 - x0) == sw and (y1 - y0) == sh:
            cv2.rectangle(robot_panel, (x0 - 2, y0 - 18), (x1 + 2, y1 + 2), (24, 28, 36), -1)
            cv2.putText(
                robot_panel,
                "HIT BINOCULAR EGO CAM (L | R)",
                (x0 + 4, y0 - 4),
                cv2.FONT_HERSHEY_SIMPLEX,
                0.38,
                (120, 230, 255),
                1,
                cv2.LINE_AA,
            )
            robot_panel[y0:y1, x0:x1] = stereo_bar

    divider = np.full((target_h, 4, 3), 38, dtype=np.uint8)
    body = np.hstack([human_resized, divider, robot_panel])

    # Top telemetry bar
    bar_h = 68
    total_w = body.shape[1]
    hud = np.full((bar_h, total_w, 3), (22, 24, 28), dtype=np.uint8)

    latency_color = (90, 230, 120) if metrics.total_ms < 80.0 else (0, 180, 255) if metrics.total_ms < 120.0 else (60, 80, 255)
    mode_str = "AUTONOMOUS HIT" if autonomous_mode else ("HST MIRROR" if mirror_robot else "HST ANATOMICAL")

    line1 = (
        f"FPS: {metrics.fps:5.1f}  |  "
        f"Latency: {metrics.total_ms:5.1f} ms "
        f"(Pose {metrics.perception_ms:4.1f} / IK {metrics.retarget_ms:3.1f} / Sim {metrics.sim_render_ms:4.1f})  |  "
        f"IK Err: {metrics.ik_position_error_m * 100.0:4.1f} cm  |  "
        f"Grip L:{metrics.left_grip_pct:3.0f}% ({metrics.left_force_n:4.1f}N) "
        f"R:{metrics.right_grip_pct:3.0f}% ({metrics.right_force_n:4.1f}N)"
    )
    cv2.putText(hud, line1, (14, 26), cv2.FONT_HERSHEY_SIMPLEX, 0.50, latency_color, 1, cv2.LINE_AA)

    hands_status = (
        f"Hands: L={'ON' if metrics.left_hand_detected else '--'} "
        f"R={'ON' if metrics.right_hand_detected else '--'} "
        f"PoseConf:{metrics.mean_landmark_confidence * 100.0:3.0f}%"
    )
    rec_tag = "  |  [REC]" if recording else ""
    line2 = (
        f"Revo 51-DoF Whole-Body + 5-Finger  |  Mode: {mode_str}  |  "
        f"Cam: {camera_preset}  |  {hands_status}  |  "
        f"Keys: [c]am [m]irror [e]go [r]ec/stop [p]ause [x]reject/retry [q]uit{rec_tag}"
    )
    cv2.putText(hud, line2, (14, 52), cv2.FONT_HERSHEY_SIMPLEX, 0.45, (210, 215, 225), 1, cv2.LINE_AA)

    if recording_feedback_banner:
        is_warn = ("REJECT" in recording_feedback_banner) or ("REVIEW" in recording_feedback_banner) or ("DISCARD" in recording_feedback_banner)
        b_col = (25, 110, 215) if is_warn else (35, 135, 65)
        cv2.rectangle(body, (10, 38), (total_w - 10, 66), b_col, -1)
        cv2.putText(body, recording_feedback_banner, (18, 57), cv2.FONT_HERSHEY_SIMPLEX, 0.46, (255, 255, 255), 1, cv2.LINE_AA)

    # Panel labels
    cv2.putText(body, "HUMAN (Live Camera + MediaPipe)", (14, 28), cv2.FONT_HERSHEY_SIMPLEX, 0.60, (240, 245, 255), 2, cv2.LINE_AA)
    robot_x0 = human_resized.shape[1] + 18
    cv2.putText(body, "HUMANOID (Revo 51-DoF Synchronous Mimic)", (robot_x0, 28), cv2.FONT_HERSHEY_SIMPLEX, 0.60, (240, 245, 255), 2, cv2.LINE_AA)

    # Warning badges (Joint Limits & Occlusion)
    y_warn = target_h - 18
    if metrics.joint_limit_warnings:
        preview = ", ".join(j.replace("_joint", "") for j in metrics.joint_limit_warnings[:3])
        if len(metrics.joint_limit_warnings) > 3:
            preview += f" (+{len(metrics.joint_limit_warnings) - 3})"
        badge = f"JOINT LIMIT CLIP: {preview}"
        cv2.rectangle(body, (robot_x0 - 6, y_warn - 22), (total_w - 10, y_warn + 8), (20, 40, 175), -1)
        cv2.putText(body, badge, (robot_x0, y_warn), cv2.FONT_HERSHEY_SIMPLEX, 0.48, (255, 255, 255), 1, cv2.LINE_AA)

    if metrics.occlusion_warning:
        occ_msg = "OCCLUSION / LOW CONFIDENCE" if metrics.pose_detected else "NO HUMAN DETECTED"
        cv2.rectangle(body, (10, y_warn - 22), (285, y_warn + 8), (0, 110, 210), -1)
        cv2.putText(body, occ_msg, (18, y_warn), cv2.FONT_HERSHEY_SIMPLEX, 0.50, (255, 255, 255), 1, cv2.LINE_AA)

    return np.vstack([hud, body])
