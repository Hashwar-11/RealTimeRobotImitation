"""CLI application for real-time human-to-Unitree-G1 upper-body and hand imitation."""

from __future__ import annotations

import argparse
from datetime import datetime
import math
import os
from pathlib import Path
import threading
import time
import cv2
import numpy as np

from imitation.filters import JointSafetyFilter
from imitation.metrics import MetricsTracker, TrajectoryRecorder
from imitation.perception import (
    HAND_WRIST,
    INDEX_DIP,
    INDEX_MCP,
    INDEX_PIP,
    INDEX_TIP,
    LEFT_ELBOW,
    LEFT_HIP,
    LEFT_INDEX,
    LEFT_PINKY,
    LEFT_SHOULDER,
    LEFT_WRIST,
    MIDDLE_DIP,
    MIDDLE_MCP,
    MIDDLE_PIP,
    MIDDLE_TIP,
    NOSE,
    PINKY_DIP,
    PINKY_MCP,
    PINKY_PIP,
    PINKY_TIP,
    RIGHT_ELBOW,
    RIGHT_HIP,
    RIGHT_INDEX,
    RIGHT_PINKY,
    RIGHT_SHOULDER,
    RIGHT_WRIST,
    RING_DIP,
    RING_MCP,
    RING_PIP,
    RING_TIP,
    THUMB_CMC,
    THUMB_IP,
    THUMB_MCP,
    THUMB_TIP,
    HandObservation,
    PerceptionResult,
    PoseHandTracker,
)
from imitation.retargeting import UnitreeG1Retargeter
from imitation.sim import CAMERA_PRESETS, UnitreeG1Simulator
from imitation.visualization import compose_side_by_side, draw_skeleton_overlay


PROJECT_ROOT = Path(__file__).resolve().parents[2]
DEFAULT_SCENE_XML = PROJECT_ROOT / "assets" / "unitree_g1" / "scene_with_revo_hands.xml"
DEFAULT_POSE_MODEL = PROJECT_ROOT / "assets" / "models" / "pose_landmarker_full.task"
DEFAULT_HAND_MODEL = PROJECT_ROOT / "assets" / "models" / "hand_landmarker.task"


def _make_synthetic_hand(side: str, curl: float) -> HandObservation:
    """Generates a synthetic 21-point 3D hand with finger curl in [0, 1]."""
    pts = np.zeros((21, 3), dtype=np.float64)
    sign = 1.0 if side == "left" else -1.0

    # Base palm frame: +x toward index/pinky lateral, -y along fingers, +z out of palm
    pts[HAND_WRIST] = [0.0, 0.0, 0.0]
    pts[INDEX_MCP] = [0.025 * sign, -0.08, 0.0]
    pts[MIDDLE_MCP] = [0.0, -0.085, 0.0]
    pts[RING_MCP] = [-0.022 * sign, -0.08, 0.0]
    pts[PINKY_MCP] = [-0.042 * sign, -0.072, 0.0]

    def build_finger(mcp: int, pip: int, dip: int, tip: int, curl_amt: float) -> None:
        a1 = curl_amt * 1.3
        a2 = a1 + curl_amt * 1.2
        a3 = a2 + curl_amt * 0.8
        d1 = np.array([0.0, -math.cos(a1), math.sin(a1)]) * 0.038
        d2 = np.array([0.0, -math.cos(a2), math.sin(a2)]) * 0.026
        d3 = np.array([0.0, -math.cos(a3), math.sin(a3)]) * 0.020
        pts[pip] = pts[mcp] + d1
        pts[dip] = pts[pip] + d2
        pts[tip] = pts[dip] + d3

    build_finger(INDEX_MCP, INDEX_PIP, INDEX_DIP, INDEX_TIP, curl)
    build_finger(MIDDLE_MCP, MIDDLE_PIP, MIDDLE_DIP, MIDDLE_TIP, curl)
    build_finger(RING_MCP, RING_PIP, RING_DIP, RING_TIP, curl)
    build_finger(PINKY_MCP, PINKY_PIP, PINKY_DIP, PINKY_TIP, curl)

    # Thumb
    pts[THUMB_CMC] = [0.03 * sign, -0.025, 0.005]
    pts[THUMB_MCP] = [0.055 * sign, -0.05, 0.015]
    t1 = curl * 0.9
    t2 = t1 + curl * 0.9
    pts[THUMB_IP] = pts[THUMB_MCP] + np.array([0.025 * sign * math.cos(t1), -0.025 * math.cos(t1), 0.03 * math.sin(t1)])
    pts[THUMB_TIP] = pts[THUMB_IP] + np.array([-0.02 * sign * math.sin(t2), -0.02 * math.cos(t2), 0.025 * math.sin(t2)])

    pts_2d = np.zeros((21, 3), dtype=np.float64)
    pts_2d[:, 0] = (0.35 if side == "left" else 0.65) + pts[:, 0] * 1.5
    pts_2d[:, 1] = 0.55 + pts[:, 1] * 1.5
    return HandObservation(handedness=side, landmarks_2d=pts_2d, landmarks_3d=pts, score=0.99)


def _make_synthetic_frame(t: float, width: int = 640, height: int = 480) -> tuple[np.ndarray, PerceptionResult]:
    """Generates a smooth waving + grasping synthetic human pose for webcam-free testing."""
    pose_3d = np.zeros((33, 3), dtype=np.float64)
    # MediaPipe world coords: +X right in image, -Y up, -Z toward camera
    pose_3d[LEFT_HIP] = [0.11, 0.0, 0.0]
    pose_3d[RIGHT_HIP] = [-0.11, 0.0, 0.0]

    sway = 0.04 * math.sin(1.2 * t)
    pose_3d[LEFT_SHOULDER] = [0.17 + sway, -0.48, 0.0]
    pose_3d[RIGHT_SHOULDER] = [-0.17 + sway, -0.48, 0.0]
    pose_3d[NOSE] = [sway, -0.66, -0.06]

    # Left arm waves high and opens/closes hand
    wave = 0.35 * math.sin(2.4 * t)
    pose_3d[LEFT_ELBOW] = pose_3d[LEFT_SHOULDER] + np.array([0.24, -0.08 + 0.06 * math.sin(1.2 * t), -0.10])
    pose_3d[LEFT_WRIST] = pose_3d[LEFT_ELBOW] + np.array([0.08 * math.sin(2.4 * t), -0.24, -0.08 + 0.04 * wave])
    pose_3d[LEFT_INDEX] = pose_3d[LEFT_WRIST] + np.array([0.01, -0.08, -0.01])
    pose_3d[LEFT_PINKY] = pose_3d[LEFT_WRIST] + np.array([0.04, -0.07, -0.01])

    # Right arm reaches forward and curls elbow
    reach = 0.5 * (1.0 + math.sin(1.6 * t))
    pose_3d[RIGHT_ELBOW] = pose_3d[RIGHT_SHOULDER] + np.array([-0.14, 0.20 - 0.14 * reach, -0.14 - 0.10 * reach])
    pose_3d[RIGHT_WRIST] = pose_3d[RIGHT_ELBOW] + np.array([0.05, -0.06 - 0.12 * reach, -0.22])
    pose_3d[RIGHT_INDEX] = pose_3d[RIGHT_WRIST] + np.array([-0.01, -0.04, -0.07])
    pose_3d[RIGHT_PINKY] = pose_3d[RIGHT_WRIST] + np.array([-0.04, -0.04, -0.06])

    # Project roughly to 2D image coordinates for overlay visualization
    pose_2d = np.zeros((33, 3), dtype=np.float64)
    pose_2d[:, 0] = 0.5 + pose_3d[:, 0] * 0.85
    pose_2d[:, 1] = 0.78 + pose_3d[:, 1] * 0.85

    curl = 0.5 * (1.0 + math.sin(2.0 * t))
    obs = PerceptionResult(
        pose_detected=True,
        pose_2d=pose_2d,
        pose_3d=pose_3d,
        pose_visibility=np.ones(33, dtype=np.float64),
        left_hand=_make_synthetic_hand("left", curl),
        right_hand=_make_synthetic_hand("right", 1.0 - curl),
        occlusion_warning=False,
    )

    bg = np.full((height, width, 3), (30, 34, 42), dtype=np.uint8)
    cv2.putText(
        bg,
        "SYNTHETIC HUMAN MOTION SOURCE",
        (16, height - 54),
        cv2.FONT_HERSHEY_SIMPLEX,
        0.55,
        (140, 170, 210),
        1,
        cv2.LINE_AA,
    )
    return bg, obs


def build_arg_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(
        description="Real-time human-to-Unitree-G1 upper-body & hand motion imitation."
    )
    source = parser.add_mutually_exclusive_group()
    source.add_argument("--camera", type=int, default=0, help="Webcam device index (default: 0).")
    source.add_argument("--video", type=str, default=None, help="Path to an input video file.")
    source.add_argument(
        "--synthetic",
        action="store_true",
        help="Run with a built-in synthetic waving/grasping motion (no webcam needed).",
    )
    parser.add_argument(
        "--scene-xml",
        type=Path,
        default=DEFAULT_SCENE_XML,
        help="Path to Unitree G1 MuJoCo scene XML.",
    )
    parser.add_argument("--pose-model", type=Path, default=DEFAULT_POSE_MODEL)
    parser.add_argument("--hand-model", type=Path, default=DEFAULT_HAND_MODEL)
    parser.add_argument("--no-hands", action="store_true", help="Disable MediaPipe hand tracking.")
    parser.add_argument(
        "--hand-stride",
        type=int,
        default=3,
        help="Run hand landmark detection every Nth frame to reduce CPU latency (default: 3).",
    )
    parser.add_argument(
        "--no-mirror-robot",
        action="store_true",
        help="Use anatomical left=left mapping instead of mirror mode.",
    )
    parser.add_argument(
        "--camera-preset",
        choices=list(CAMERA_PRESETS.keys()),
        default="front_34",
        help="Initial MuJoCo camera preset.",
    )
    parser.add_argument("--width", type=int, default=640, help="Panel width per view.")
    parser.add_argument("--height", type=int, default=480, help="Panel height.")
    parser.add_argument("--headless", action="store_true", help="Disable OpenCV display window.")
    parser.add_argument(
        "--max-frames",
        type=int,
        default=0,
        help="Stop after N frames (0 = run until quit or video ends).",
    )
    parser.add_argument(
        "--output-video",
        type=Path,
        default=None,
        help="Optional path to save side-by-side output MP4.",
    )
    parser.add_argument(
        "--save-trajectory",
        type=Path,
        default=None,
        help="Optional path to save synchronized `.npz` human/robot trajectory dataset.",
    )
    parser.add_argument(
        "--gl",
        choices=["auto", "egl", "glfw", "osmesa"],
        default="auto",
        help="MuJoCo OpenGL backend (default: auto).",
    )
    return parser


class _LatestCameraReader:
    """Continuously drains a live webcam in a background thread so old buffered frames are dropped."""

    def __init__(self, cap: cv2.VideoCapture) -> None:
        self._cap = cap
        self._lock = threading.Lock()
        self._frame: np.ndarray | None = None
        self._ok = False
        self._stopped = False
        ok, frame = self._cap.read()
        if ok:
            self._ok = True
            self._frame = frame
        self._thread = threading.Thread(target=self._loop, daemon=True)
        self._thread.start()

    def _loop(self) -> None:
        while not self._stopped:
            ok, frame = self._cap.read()
            with self._lock:
                self._ok = ok
                if ok:
                    self._frame = frame
            if not ok:
                break

    def read(self) -> tuple[bool, np.ndarray | None]:
        with self._lock:
            return self._ok, (None if self._frame is None else self._frame.copy())

    def release(self) -> None:
        self._stopped = True
        self._thread.join(timeout=0.5)
        self._cap.release()


def main(argv: list[str] | None = None) -> int:
    args = build_arg_parser().parse_args(argv)

    # Configure MuJoCo GL backend before initializing Renderer
    if args.gl != "auto":
        os.environ["MUJOCO_GL"] = args.gl
    elif "MUJOCO_GL" not in os.environ:
        # EGL works cleanly for offscreen rendering on both Wayland and headless Linux
        os.environ["MUJOCO_GL"] = "egl"

    cap: cv2.VideoCapture | None = None
    live_reader: _LatestCameraReader | None = None
    if not args.synthetic:
        src = args.video if args.video is not None else args.camera
        cap = cv2.VideoCapture(src)
        if not cap.isOpened():
            raise RuntimeError(f"Could not open video source: {src}")
        if args.video is None:
            cap.set(cv2.CAP_PROP_FOURCC, cv2.VideoWriter_fourcc(*"MJPG"))
            cap.set(cv2.CAP_PROP_FRAME_WIDTH, args.width)
            cap.set(cv2.CAP_PROP_FRAME_HEIGHT, args.height)
            cap.set(cv2.CAP_PROP_BUFFERSIZE, 1)
            live_reader = _LatestCameraReader(cap)

    tracker: PoseHandTracker | None = None
    if not args.synthetic:
        tracker = PoseHandTracker(
            args.pose_model,
            args.hand_model,
            enable_hands=not args.no_hands,
            hand_stride=args.hand_stride,
        )

    sim = UnitreeG1Simulator(
        args.scene_xml,
        render_width=args.width,
        render_height=args.height,
        camera_preset=args.camera_preset,
    )
    retargeter = UnitreeG1Retargeter(
        sim.model,
        ik_iterations=10,
        mirror_robot=not args.no_mirror_robot,
    )
    safety = JointSafetyFilter(
        joint_names=retargeter.joint_names,
        lower_limits=retargeter.lower_limits,
        upper_limits=retargeter.upper_limits,
    )
    safety.reset(retargeter.neutral_controlled_q())
    metrics_tracker = MetricsTracker(window_size=60)

    recorder: TrajectoryRecorder | None = (
        TrajectoryRecorder(joint_names=retargeter.joint_names)
        if args.save_trajectory is not None
        else None
    )
    is_recording = recorder is not None
    video_writer: cv2.VideoWriter | None = None

    window_name = "Real-Time Human-to-Humanoid Imitation (Unitree G1)"
    frame_idx = 0
    t_start = time.perf_counter()

    try:
        while True:
            if args.max_frames > 0 and frame_idx >= args.max_frames:
                break

            t0 = time.perf_counter()
            if args.synthetic:
                sim_t = frame_idx / 30.0
                frame_bgr, obs = _make_synthetic_frame(sim_t, width=args.width, height=args.height)
                t_cap = time.perf_counter()
                t_perc = t_cap
                timestamp = sim_t
            else:
                assert cap is not None and tracker is not None
                if live_reader is not None:
                    ok, raw_frame = live_reader.read()
                else:
                    ok, raw_frame = cap.read()
                if not ok or raw_frame is None:
                    break
                mirrored = args.video is None
                frame_bgr = cv2.flip(raw_frame, 1) if mirrored else raw_frame
                t_cap = time.perf_counter()

                timestamp = t_cap - t_start
                obs = tracker.process(frame_bgr, timestamp_ms=int(timestamp * 1000.0), mirrored=mirrored)
                t_perc = time.perf_counter()

            # Retarget + IK + Safety filter
            retarget_res = retargeter.retarget(obs)
            safety_rep = safety.apply(retarget_res.q_controlled, timestamp=timestamp)
            t_ret = time.perf_counter()

            # Apply to Unitree G1 simulation & render
            sim.apply_controlled_joints(retargeter.qpos_indices, safety_rep.q_safe)
            robot_bgr = sim.render_bgr()
            t_sim = time.perf_counter()

            frame_metrics = metrics_tracker.update(
                timestamp=timestamp,
                q_actual=safety_rep.q_safe,
                capture_ms=(t_cap - t0) * 1000.0,
                perception_ms=(t_perc - t_cap) * 1000.0,
                retarget_ms=(t_ret - t_perc) * 1000.0,
                sim_render_ms=(t_sim - t_ret) * 1000.0,
                ik_position_error_m=retarget_res.ik_position_error_m,
                joint_limit_warnings=safety_rep.clipped_joint_names,
                pose_detected=obs.pose_detected,
                left_hand_detected=obs.left_hand is not None,
                right_hand_detected=obs.right_hand is not None,
                occlusion_warning=obs.occlusion_warning,
            )

            if is_recording and recorder is not None:
                recorder.append(
                    timestamp=timestamp,
                    pose_3d=obs.pose_3d,
                    q_target=retarget_res.q_controlled,
                    q_actual=safety_rep.q_safe,
                    ik_error_m=retarget_res.ik_position_error_m,
                    occlusion_flag=obs.occlusion_warning,
                )

            human_vis = draw_skeleton_overlay(frame_bgr, obs)
            composed = compose_side_by_side(
                human_vis,
                robot_bgr,
                frame_metrics,
                camera_preset=sim.camera_preset_name,
                mirror_robot=retargeter.mirror_robot,
                recording=is_recording,
            )

            if args.output_video is not None:
                if video_writer is None:
                    args.output_video.parent.mkdir(parents=True, exist_ok=True)
                    fourcc = cv2.VideoWriter_fourcc(*"mp4v")
                    h_out, w_out = composed.shape[:2]
                    video_writer = cv2.VideoWriter(str(args.output_video), fourcc, 30.0, (w_out, h_out))
                video_writer.write(composed)

            if not args.headless:
                cv2.imshow(window_name, composed)
                key = cv2.waitKey(1) & 0xFF
                if key in (ord("q"), 27):
                    break
                elif key == ord("c"):
                    sim.cycle_camera()
                elif key == ord("m"):
                    retargeter.mirror_robot = not retargeter.mirror_robot
                elif key == ord("r"):
                    if not is_recording:
                        recorder = TrajectoryRecorder(joint_names=retargeter.joint_names)
                        is_recording = True
                    else:
                        is_recording = False
                        if recorder is not None and len(recorder.timestamps) > 0:
                            stamp = datetime.now().strftime("%Y%m%d_%H%M%S")
                            out_path = args.save_trajectory or (PROJECT_ROOT / "outputs" / f"trajectory_{stamp}.npz")
                            saved = recorder.save(out_path)
                            print(f"[Saved trajectory] {saved} ({len(recorder.timestamps)} frames)")

            frame_idx += 1
    finally:
        if video_writer is not None:
            video_writer.release()
        if live_reader is not None:
            live_reader.release()
        elif cap is not None:
            cap.release()
        if tracker is not None:
            tracker.close()
        sim.close()
        if not args.headless:
            cv2.destroyAllWindows()

    if recorder is not None and args.save_trajectory is not None and len(recorder.timestamps) > 0:
        saved = recorder.save(args.save_trajectory)
        print(f"[Saved trajectory] {saved} ({len(recorder.timestamps)} frames)")

    summary = metrics_tracker.summary()
    print("\n=== Session Evaluation Summary ===")
    print(f"Frames processed : {int(summary['total_frames'])}")
    print(f"Avg latency      : {summary['avg_latency_ms']:.2f} ms")
    print(f"Avg IK error     : {summary['avg_ik_error_cm']:.2f} cm")
    print(f"Avg joint jerk   : {summary['avg_jerk']:.2f} rad/s^3")
    print(f"Feasibility rate : {summary['feasibility_pct']:.1f} %")
    print(f"Occlusion rate   : {summary['occlusion_pct']:.1f} %")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
