"""HumanPlus HST (Humanoid Shadowing) & HIT (Humanoid Imitation Transformer) Application.

Default mode: Live Webcam -> HST 51-DoF Whole-Body + Revo 5-Finger Shadowing with Binocular Egocentric Vision.
Press 'a' at any time in the live window to switch to Autonomous HIT Action-Chunking execution!
"""

from __future__ import annotations

import argparse
from datetime import datetime
import os
from pathlib import Path
import threading
import time
import cv2
import numpy as np

from imitation.filters import JointSafetyFilter
from imitation.metrics import MetricsTracker, TrajectoryRecorder
from imitation.perception import PerceptionResult, PoseHandTracker
from imitation.policy import (
    HITActionChunkingPolicy,
    TemporalShadowingPolicy,
    train_hit_autonomous_policy_from_npz,
    train_temporal_policy_from_npz,
)
from imitation.retargeting import UnitreeG1Retargeter
from imitation.sim import CAMERA_PRESETS, UnitreeG1Simulator
from imitation.visualization import compose_side_by_side, draw_skeleton_overlay


PROJECT_ROOT = Path(__file__).resolve().parents[2]
DEFAULT_SCENE_XML = PROJECT_ROOT / "assets" / "unitree_g1" / "scene_with_revo_hands.xml"
DEFAULT_POSE_MODEL = PROJECT_ROOT / "assets" / "models" / "pose_landmarker_full.task"
DEFAULT_HAND_MODEL = PROJECT_ROOT / "assets" / "models" / "hand_landmarker.task"


class _LatestCameraReader:
    """Continuously drains a live webcam or IP stream in a background thread for zero buffer lag."""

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


def build_arg_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(
        description="HumanPlus HST (Live Webcam Shadowing) & HIT (Autonomous Action-Chunking Transformer) Pipeline."
    )
    source = parser.add_mutually_exclusive_group()
    source.add_argument(
        "--camera",
        type=int,
        default=0,
        help="Live webcam device index (default: 0, e.g. laptop or USB phone webcam).",
    )
    source.add_argument(
        "--video",
        type=str,
        default=None,
        help="Path to an input video file or phone IP camera stream URL (e.g. http://192.168.1.5:8080/video).",
    )
    source.add_argument(
        "--autonomous-hit",
        action="store_true",
        help="Start directly in 100%% Autonomous HIT Visuomotor Rollout mode (no webcam required).",
    )
    parser.add_argument(
        "--scene-xml",
        type=Path,
        default=DEFAULT_SCENE_XML,
        help="Path to Revo 5-finger humanoid MuJoCo scene XML.",
    )
    parser.add_argument("--pose-model", type=Path, default=DEFAULT_POSE_MODEL)
    parser.add_argument("--hand-model", type=Path, default=DEFAULT_HAND_MODEL)
    parser.add_argument("--no-hands", action="store_true", help="Disable hand tracking.")
    parser.add_argument(
        "--hand-stride",
        type=int,
        default=3,
        help="Run hand landmark detection every Nth frame with kinematic prediction in between (default: 3).",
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
    parser.add_argument("--headless", action="store_true", help="Disable OpenCV live display window.")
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
        help="Optional path to save synchronized `.npz` human/robot/ego-vision demonstration dataset.",
    )
    parser.add_argument(
        "--hst-policy",
        type=Path,
        default=None,
        help="Optional trained HST TemporalShadowingPolicy `.npz` weights to apply during live shadowing.",
    )
    parser.add_argument(
        "--train-hst",
        type=Path,
        nargs="+",
        default=None,
        help="Train an HST TemporalShadowingPolicy from `.npz` trajectory files.",
    )
    parser.add_argument(
        "--hit-policy",
        type=Path,
        default=None,
        help="Path to a trained HumanPlus HIT Action-Chunking Policy `.npz` file.",
    )
    parser.add_argument(
        "--train-hit",
        type=Path,
        nargs="+",
        default=None,
        help="Train an autonomous HumanPlus HIT Action-Chunking Transformer from `.npz` demonstrations.",
    )
    parser.add_argument(
        "--no-ego-pip",
        action="store_true",
        help="Hide the binocular egocentric head-camera Picture-in-Picture overlay.",
    )
    parser.add_argument(
        "--gl",
        choices=["auto", "egl", "glfw", "osmesa"],
        default="auto",
        help="MuJoCo OpenGL backend (default: auto).",
    )
    return parser


def main(argv: list[str] | None = None) -> int:
    args = build_arg_parser().parse_args(argv)

    if args.train_hst:
        out_hst_path = args.hst_policy or (PROJECT_ROOT / "outputs" / "temporal_policy.npz")
        hst_pol, hst_stats = train_temporal_policy_from_npz(args.train_hst)
        saved_hst = hst_pol.save(out_hst_path)
        print(
            f"[HST Shadowing Policy Trained] {saved_hst} | "
            f"samples={int(hst_stats['num_samples'])} | "
            f"residual_rmse={hst_stats['residual_rmse_rad']:.4f} rad"
        )
        if args.video is None and not args.autonomous_hit and not args.train_hit:
            return 0

    if args.train_hit:
        out_hit_path = args.hit_policy or (PROJECT_ROOT / "outputs" / "hit_policy.npz")
        hit_pol, hit_stats = train_hit_autonomous_policy_from_npz(args.train_hit)
        saved_hit = hit_pol.save(out_hit_path)
        print(
            f"[HIT Action-Chunking Transformer Trained] {saved_hit} | "
            f"samples={int(hit_stats['num_samples'])} | "
            f"chunk_size={int(hit_stats['chunk_size'])} | "
            f"chunk_rmse={hit_stats['chunk_rmse_rad']:.4f} rad"
        )
        if args.video is None and not args.autonomous_hit:
            return 0

    hst_policy_path = args.hst_policy or (PROJECT_ROOT / "outputs" / "temporal_policy.npz")
    active_hst_policy: TemporalShadowingPolicy | None = None
    if hst_policy_path is not None and hst_policy_path.exists():
        try:
            active_hst_policy = TemporalShadowingPolicy.load(hst_policy_path)
        except Exception:
            active_hst_policy = None

    hit_policy_path = args.hit_policy or (PROJECT_ROOT / "outputs" / "hit_policy.npz")
    active_hit_policy: HITActionChunkingPolicy | None = None
    if hit_policy_path is not None and hit_policy_path.exists():
        try:
            active_hit_policy = HITActionChunkingPolicy.load(hit_policy_path)
        except Exception:
            active_hit_policy = None

    autonomous_mode = bool(args.autonomous_hit)
    if autonomous_mode and active_hit_policy is None:
        raise RuntimeError(
            "Autonomous HIT mode requested (--autonomous-hit), but no trained HIT policy found. "
            "Train one first with `--train-hit outputs/input1_traj.npz`."
        )
    show_ego_pip = not args.no_ego_pip

    if args.gl != "auto":
        os.environ["MUJOCO_GL"] = args.gl
    elif "MUJOCO_GL" not in os.environ:
        os.environ["MUJOCO_GL"] = "egl"

    cap: cv2.VideoCapture | None = None
    live_reader: _LatestCameraReader | None = None
    if not autonomous_mode:
        src = args.video if args.video is not None else args.camera
        is_live_stream = args.video is None or str(args.video).startswith(
            ("http://", "https://", "rtsp://", "/dev/video")
        )
        cap = cv2.VideoCapture(src)
        if not cap.isOpened():
            raise RuntimeError(f"Could not open webcam or video source: {src}")
        if is_live_stream:
            if args.video is None:
                cap.set(cv2.CAP_PROP_FOURCC, cv2.VideoWriter_fourcc(*"MJPG"))
                cap.set(cv2.CAP_PROP_FRAME_WIDTH, args.width)
                cap.set(cv2.CAP_PROP_FRAME_HEIGHT, args.height)
            cap.set(cv2.CAP_PROP_BUFFERSIZE, 1)
            live_reader = _LatestCameraReader(cap)

    tracker: PoseHandTracker | None = None
    if not autonomous_mode:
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

    window_name = "HumanPlus HST (Shadowing) & HIT (Autonomous Action-Chunking)"
    frame_idx = 0
    t_start = time.perf_counter()
    current_q_safe = retargeter.neutral_controlled_q()
    cached_stereo_ego: tuple[np.ndarray, np.ndarray] | None = None

    try:
        while True:
            if args.max_frames > 0 and frame_idx >= args.max_frames:
                break

            t0 = time.perf_counter()
            if autonomous_mode and active_hit_policy is not None:
                sim_t = frame_idx / 30.0
                timestamp = sim_t
                frame_bgr = np.full((args.height, args.width, 3), (26, 30, 38), dtype=np.uint8)
                cv2.putText(
                    frame_bgr,
                    "HIT AUTONOMOUS ACTION-CHUNKING POLICY",
                    (18, args.height // 2 - 20),
                    cv2.FONT_HERSHEY_SIMPLEX,
                    0.62,
                    (110, 230, 175),
                    2,
                    cv2.LINE_AA,
                )
                cv2.putText(
                    frame_bgr,
                    f"Temporal Ensemble Chunk K={active_hit_policy.chunk_size} | Step={frame_idx}",
                    (18, args.height // 2 + 16),
                    cv2.FONT_HERSHEY_SIMPLEX,
                    0.50,
                    (190, 210, 230),
                    1,
                    cv2.LINE_AA,
                )
                obs = PerceptionResult(
                    pose_detected=True,
                    pose_2d=None,
                    pose_3d=None,
                    pose_visibility=None,
                    left_hand=None,
                    right_hand=None,
                    occlusion_warning=False,
                )
                t_cap = time.perf_counter()
                t_perc = t_cap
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

            # Compute binocular egocentric visual feature embedding
            if (show_ego_pip or autonomous_mode) and (frame_idx % 3 == 0 or cached_stereo_ego is None):
                cached_stereo_ego = sim.render_binocular_ego_bgr()
            ego_visual_feat = sim.extract_ego_visual_embedding(cached_stereo_ego)

            # HumanPlus HST Teleoperation Shadowing OR Autonomous HIT Action-Chunking Step
            if autonomous_mode and active_hit_policy is not None:
                q_hit = active_hit_policy.step_autonomous(current_q_safe, ego_visual_feat)
                q_target_raw = np.clip(q_hit, retargeter.lower_limits, retargeter.upper_limits)
                ik_err_m = 0.0
                q_lower = retargeter._last_lower_body_q
                pelvis_z = retargeter._last_pelvis_z_offset
                pelvis_xy = retargeter._last_pelvis_xy_offset
            else:
                retarget_res = retargeter.retarget(obs)
                q_target_raw = (
                    np.clip(
                        active_hst_policy.predict(obs.pose_3d, retarget_res.q_controlled),
                        retargeter.lower_limits,
                        retargeter.upper_limits,
                    )
                    if active_hst_policy is not None
                    else retarget_res.q_controlled
                )
                ik_err_m = retarget_res.ik_position_error_m
                q_lower = retarget_res.q_lower_body
                pelvis_z = retarget_res.pelvis_z_offset
                pelvis_xy = retarget_res.pelvis_xy_offset

            safety_rep = safety.apply(q_target_raw, timestamp=timestamp)
            current_q_safe = safety_rep.q_safe.copy()
            t_ret = time.perf_counter()

            # Apply 51-DoF whole-body with PD motor dynamics & render
            sim.apply_controlled_joints(
                retargeter.qpos_indices,
                safety_rep.q_safe,
                lower_body_qpos_indices=retargeter.lower_body_qpos_indices,
                lower_body_q_values=q_lower,
                pelvis_z_offset=pelvis_z,
                pelvis_xy_offset=pelvis_xy,
            )
            robot_bgr = sim.render_bgr()
            t_sim = time.perf_counter()

            frame_metrics = metrics_tracker.update(
                timestamp=timestamp,
                q_actual=safety_rep.q_safe,
                capture_ms=(t_cap - t0) * 1000.0,
                perception_ms=(t_perc - t_cap) * 1000.0,
                retarget_ms=(t_ret - t_perc) * 1000.0,
                sim_render_ms=(t_sim - t_ret) * 1000.0,
                ik_position_error_m=ik_err_m,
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
                    q_target=q_target_raw,
                    q_actual=safety_rep.q_safe,
                    ik_error_m=ik_err_m,
                    occlusion_flag=obs.occlusion_warning,
                    ego_visual_feat=ego_visual_feat,
                )

            human_vis = draw_skeleton_overlay(frame_bgr, obs)
            composed = compose_side_by_side(
                human_vis,
                robot_bgr,
                frame_metrics,
                camera_preset=sim.camera_preset_name,
                mirror_robot=retargeter.mirror_robot,
                recording=is_recording,
                stereo_ego_bgr=cached_stereo_ego if show_ego_pip else None,
                autonomous_mode=autonomous_mode,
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
                elif key == ord("e"):
                    show_ego_pip = not show_ego_pip
                elif key == ord("a"):
                    if active_hit_policy is not None:
                        autonomous_mode = not autonomous_mode
                        active_hit_policy.reset()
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
    print("\n=== HumanPlus Evaluation Summary ===")
    print(f"Frames processed : {int(summary['total_frames'])}")
    print(f"Avg latency      : {summary['avg_latency_ms']:.2f} ms")
    print(f"Avg IK error     : {summary['avg_ik_error_cm']:.2f} cm")
    print(f"Avg joint jerk   : {summary['avg_jerk']:.2f} rad/s^3")
    print(f"Feasibility rate : {summary['feasibility_pct']:.1f} %")
    print(f"Occlusion rate   : {summary['occlusion_pct']:.1f} %")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
