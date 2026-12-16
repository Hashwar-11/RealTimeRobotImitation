"""Comprehensive Live Performance, Hand Reliability, IK Failure Audit, and Phase 5 Validation Benchmark."""

from __future__ import annotations

import argparse
from dataclasses import asdict
import json
import os
from pathlib import Path
import resource
import sys
import time

import cv2
import mujoco
import numpy as np

PROJECT_ROOT = Path(__file__).resolve().parents[1]
if str(PROJECT_ROOT / "src") not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT / "src"))

from imitation.app import _AsyncVideoWriter, _LatestCameraReader
from imitation.controller import JointPDController
from imitation.perception import (
    HAND_WRIST,
    INDEX_DIP,
    INDEX_MCP,
    INDEX_PIP,
    INDEX_TIP,
    LEFT_EAR,
    LEFT_ELBOW,
    LEFT_EYE,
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
    RIGHT_EAR,
    RIGHT_ELBOW,
    RIGHT_EYE,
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
    estimate_head_orientation,
)
from imitation.retargeting import (
    HandContinuityState,
    UnitreeG1Retargeter,
    evaluate_heart_gesture_pose,
)
from imitation.robust_diagnostics import HandTrackingDiagnostics, RobotFeasibilityDiagnostics
from imitation.sim import UnitreeG1Simulator
from imitation.trajectory import AdaptiveTrajectoryGenerator
from imitation.visualization import draw_skeleton_overlay

SCENE_XML = PROJECT_ROOT / "assets" / "unitree_g1" / "scene_with_revo_hands.xml"
POSE_MODEL = PROJECT_ROOT / "assets" / "models" / "pose_landmarker_lite.task"
HAND_MODEL = PROJECT_ROOT / "assets" / "models" / "hand_landmarker.task"
REAL_VIDEO = PROJECT_ROOT / "Videos" / "input1.mp4"
OUTPUTS = PROJECT_ROOT / "outputs"
OUTPUTS.mkdir(parents=True, exist_ok=True)


def _stage_stats(vals: list[float]) -> dict[str, float]:
    if not vals:
        return {"mean": 0.0, "median": 0.0, "p95": 0.0, "max": 0.0}
    arr = np.asarray(vals, dtype=np.float64)
    return {
        "mean": round(float(np.mean(arr)), 3),
        "median": round(float(np.median(arr)), 3),
        "p95": round(float(np.percentile(arr, 95)), 3),
        "max": round(float(np.max(arr)), 3),
    }


def _count_real_self_collisions(sim: UnitreeG1Simulator) -> int:
    cnt = 0
    for ci in range(int(sim.data.ncon)):
        con = sim.data.contact[ci]
        if con.dist >= 0.0:
            continue
        b1 = int(sim.model.geom_bodyid[con.geom1])
        b2 = int(sim.model.geom_bodyid[con.geom2])
        if b1 <= 0 or b2 <= 0:
            continue
        if sim.model.body_parentid[b1] == b2 or sim.model.body_parentid[b2] == b1:
            continue
        n1 = mujoco.mj_id2name(sim.model, mujoco.mjtObj.mjOBJ_BODY, b1) or ""
        n2 = mujoco.mj_id2name(sim.model, mujoco.mjtObj.mjOBJ_BODY, b2) or ""
        pair = f"{n1}--{n2}"
        if any(k in pair for k in ("wrist", "elbow", "shoulder", "hand")):
            cnt += 1
    return cnt


def _run_camera_benchmark(
    *,
    name: str,
    duration_s: float,
    use_webcam: bool = True,
    video_path: Path | None = None,
    render: bool = False,
    render_stride: int = 2,
    async_hands: bool = True,
    hand_stride: int = 2,
    out_mp4: Path | None = None,
) -> dict[str, object]:
    print(f"Running benchmark '{name}' ({duration_s:.0f}s, render={render}, stride={render_stride}, async_hands={async_hands})...")
    cv2.setNumThreads(1)
    sim = UnitreeG1Simulator(SCENE_XML, render_width=640, render_height=480, camera_preset="front_34")
    ret = UnitreeG1Retargeter(sim.model, mirror_robot=True)
    traj = AdaptiveTrajectoryGenerator(ret.joint_names, ret.lower_limits, ret.upper_limits)
    ctrl = JointPDController(ret.joint_names, ret.lower_limits, ret.upper_limits)
    tracker = PoseHandTracker(POSE_MODEL, HAND_MODEL, enable_hands=True, hand_stride=hand_stride, async_hands=async_hands)
    hand_diag = HandTrackingDiagnostics()
    robot_diag = RobotFeasibilityDiagnostics()

    if render:
        sim.warmup_renderer()

    reader: _LatestCameraReader | None = None
    cap: cv2.VideoCapture | None = None
    loop_frames: list[np.ndarray] = []
    if use_webcam:
        cap = cv2.VideoCapture(0)
        cap.set(cv2.CAP_PROP_FOURCC, cv2.VideoWriter_fourcc(*"MJPG"))
        cap.set(cv2.CAP_PROP_FRAME_WIDTH, 640)
        cap.set(cv2.CAP_PROP_FRAME_HEIGHT, 480)
        cap.set(cv2.CAP_PROP_FPS, 30)
        cap.set(cv2.CAP_PROP_BUFFERSIZE, 1)
        if not cap.isOpened():
            raise RuntimeError("Failed to open /dev/video0")
        reader = _LatestCameraReader(cap)
    else:
        assert video_path is not None
        vc = cv2.VideoCapture(str(video_path))
        if not vc.isOpened():
            raise RuntimeError(f"Failed to open {video_path}")
        while True:
            ok, fr = vc.read()
            if not ok:
                break
            loop_frames.append(fr)
        vc.release()
        if not loop_frames:
            raise RuntimeError(f"No frames in {video_path}")

    writer: _AsyncVideoWriter | None = None
    if render and out_mp4 is not None:
        writer = _AsyncVideoWriter(out_mp4, 30.0, (1280, 480))

    st_cap, st_age, st_pose, st_hand, st_stab, st_ret, st_traj_ctrl, st_sim, st_ren, st_out, st_tot = ([] for _ in range(11))
    cpu0 = os.times()
    t0_bench = time.perf_counter()
    cached_robot_bgr: np.ndarray | None = None
    frames = 0
    limit_violations = 0
    self_collisions = 0
    last_ts_ms = -1
    next_sim_t = t0_bench

    try:
        while (time.perf_counter() - t0_bench) < duration_s:
            s_cap0 = time.perf_counter()
            mirrored = video_path is None
            if reader is not None:
                ok, frame, cap_t = reader.read(timeout=0.5)
                if not ok or frame is None:
                    continue
                if mirrored:
                    frame = cv2.flip(frame, 1)
            else:
                # Pace recorded frames at camera cadence (~30 Hz) without disk decode jitter
                now_p = time.perf_counter()
                if now_p < next_sim_t:
                    time.sleep(next_sim_t - now_p)
                cap_t = time.perf_counter()
                if frames > 0 and (frames % len(loop_frames)) == 0:
                    tracker._identity_tracker.reset()
                frame = loop_frames[frames % len(loop_frames)]
                next_sim_t = cap_t + (1.0 / 30.0)
            s_cap1 = time.perf_counter()
            st_cap.append((s_cap1 - s_cap0) * 1000.0)
            st_age.append(max(0.0, (s_cap1 - cap_t) * 1000.0))

            ts_ms = max(last_ts_ms + 1, int((s_cap1 - t0_bench) * 1000.0))
            last_ts_ms = ts_ms
            obs = tracker.process(frame, ts_ms, mirrored=mirrored)
            s_perc = time.perf_counter()
            st_pose.append(float(tracker.last_pose_infer_ms))
            st_hand.append(float(tracker.last_hand_infer_ms))
            st_stab.append(float(tracker.last_preprocess_ms + tracker.last_stabilize_ms))

            res = ret.retarget(obs)
            s_ret = time.perf_counter()
            st_ret.append((s_ret - s_perc) * 1000.0)

            ts_s = obs.timestamp
            if frames == 0:
                traj.reset(res.q_controlled, initial_t=ts_s)
                ctrl.reset(res.q_controlled, initial_t=ts_s)
                sim.apply_controlled_joints(ret.qpos_indices, res.q_controlled)
            qm, qdm = sim.get_controlled_state(ret.qpos_indices)
            tr = traj.step(
                res.q_controlled,
                ts_s,
                confidence=res.joint_confidence,
                q_actual=qm,
                v_actual=qdm,
                ik_error_m=res.ik_position_error_m,
                occlusion_warning=obs.occlusion_warning,
            )
            cr = ctrl.step(
                tr.q_ref,
                timestamp=ts_s,
                v_commanded=tr.v_ref,
                q_measured=qm,
                q_dot_measured=qdm,
                q_raw_ik=res.q_controlled,
            )
            s_ctrl = time.perf_counter()
            st_traj_ctrl.append((s_ctrl - s_ret) * 1000.0)

            sim.apply_controlled_joints(
                ret.qpos_indices,
                cr.q_actual,
                q_dot_values=cr.q_dot_actual,
                ctrl_targets=cr.q_ctrl_target,
                lower_body_qpos_indices=ret.lower_body_qpos_indices,
                lower_body_q_values=res.q_lower_body,
                pelvis_z_offset=res.pelvis_z_offset,
                pelvis_xy_offset=res.pelvis_xy_offset,
                left_grip_ratio=res.left_grip_ratio,
                right_grip_ratio=res.right_grip_ratio,
                enforce_collision_guard=True,
            )
            s_sim = time.perf_counter()
            st_sim.append((s_sim - s_ctrl) * 1000.0)

            q_after, _ = sim.get_controlled_state(ret.qpos_indices)
            if np.any(q_after < ret.lower_limits - 0.03) or np.any(q_after > ret.upper_limits + 0.03):
                limit_violations += 1
            self_collisions += _count_real_self_collisions(sim)

            if render:
                if (frames % max(1, render_stride) == 0) or (cached_robot_bgr is None):
                    cached_robot_bgr = sim.render_bgr()
                s_ren = time.perf_counter()
                st_ren.append((s_ren - s_sim) * 1000.0)
                if writer is not None and cached_robot_bgr is not None:
                    ov = draw_skeleton_overlay(frame, obs)
                    if ov.shape[:2] != (480, 640):
                        ov = cv2.resize(ov, (640, 480))
                    writer.write(np.hstack([ov, cached_robot_bgr]))
                s_out = time.perf_counter()
                st_out.append((s_out - s_ren) * 1000.0)
            else:
                s_out = s_sim
                st_ren.append(0.0)
                st_out.append(0.0)

            hand_diag.update(obs)
            robot_diag.update(res)
            st_tot.append((s_out - s_cap1) * 1000.0)
            frames += 1
    finally:
        elapsed = max(time.perf_counter() - t0_bench, 1e-6)
        cpu1 = os.times()
        cpu_pct = round(((cpu1.user - cpu0.user) + (cpu1.system - cpu0.system)) / elapsed * 100.0, 1)
        peak_rss_mb = round(resource.getrusage(resource.RUSAGE_SELF).ru_maxrss / 1024.0, 1)
        if writer is not None:
            writer.release()
        if reader is not None:
            reader.release()
        elif cap is not None:
            cap.release()
        tracker.close()
        sim.close()

    h_sum = hand_diag.summary()
    r_sum = robot_diag.summary()
    return {
        "name": name,
        "frames": int(frames),
        "elapsed_s": round(elapsed, 2),
        "effective_fps": round(frames / elapsed, 2),
        "dropped_camera_frames": int(reader.dropped_frames) if reader is not None else 0,
        "dropped_video_writes": int(writer.dropped_writes) if writer is not None else 0,
        "cpu_pct": cpu_pct,
        "peak_rss_mb": peak_rss_mb,
        "stages_ms": {
            "1_camera_capture_wait": _stage_stats(st_cap),
            "1b_frame_age": _stage_stats(st_age),
            "2_pose_inference": _stage_stats(st_pose),
            "3_hand_inference": _stage_stats(st_hand),
            "4_preprocess_and_stabilization": _stage_stats(st_stab),
            "5_retargeting_and_ik": _stage_stats(st_ret),
            "5b_trajectory_and_pd_ctrl": _stage_stats(st_traj_ctrl),
            "6_mujoco_step": _stage_stats(st_sim),
            "7_rendering": _stage_stats(st_ren),
            "8_output_and_logging": _stage_stats(st_out),
            "total_e2e_processing": _stage_stats(st_tot),
        },
        "executed_safety": {
            "joint_limit_violations": int(limit_violations),
            "mujoco_self_collision_contacts": int(self_collisions),
            "collision_guard_interventions": int(sim.collision_interventions),
        },
        "hand_tracking": h_sum.to_dict(),
        "robot_feasibility": r_sum.to_dict(),
    }


def _rot_y_mp(yaw: float) -> np.ndarray:
    c, s = float(np.cos(yaw)), float(np.sin(yaw))
    return np.array([[c, 0.0, -s], [0.0, 1.0, 0.0], [s, 0.0, c]], dtype=np.float64)


def _make_hand_2d(wrist_xy: tuple[float, float], scale: float = 0.075) -> np.ndarray:
    pts = np.zeros((21, 3), dtype=np.float64)
    wx, wy = wrist_xy
    pts[HAND_WRIST, :2] = [wx, wy]
    for k in range(1, 21):
        ang = (k / 20.0) * np.pi - 0.5 * np.pi
        rad = scale * (0.35 + 0.65 * ((k % 4) / 3.0))
        pts[k, 0] = wx + rad * np.sin(ang)
        pts[k, 1] = wy - rad * np.cos(ang)
    return pts


def _make_synth_obs(
    t: float,
    *,
    l_wrist_mp: np.ndarray = np.array([0.14, -0.30, -0.40]),
    r_wrist_mp: np.ndarray = np.array([-0.14, -0.30, -0.40]),
    l_elbow_mp: np.ndarray = np.array([0.24, -0.24, -0.18]),
    r_elbow_mp: np.ndarray = np.array([-0.24, -0.24, -0.18]),
    l_curl: float = 0.25,
    r_curl: float = 0.25,
    heart_pose: bool = False,
    torso_yaw: float = 0.0,
    head_yaw: float = 0.0,
    include_l_hand: bool = True,
    include_r_hand: bool = True,
    l_occl: bool = False,
    r_occl: bool = False,
    ambiguous: bool = False,
    overlap_iou: float = 0.0,
    l_wr_vis: float = 0.95,
    r_wr_vis: float = 0.95,
) -> PerceptionResult:
    r_t = _rot_y_mp(torso_yaw)
    r_h = _rot_y_mp(torso_yaw + head_yaw)
    p3 = np.zeros((33, 3), dtype=np.float64)
    p3[LEFT_HIP] = r_t @ np.array([0.11, 0.0, 0.0])
    p3[RIGHT_HIP] = r_t @ np.array([-0.11, 0.0, 0.0])
    p3[LEFT_SHOULDER] = r_t @ np.array([0.18, -0.45, 0.0])
    p3[RIGHT_SHOULDER] = r_t @ np.array([-0.18, -0.45, 0.0])
    p3[LEFT_ELBOW] = np.asarray(l_elbow_mp, dtype=np.float64)
    p3[RIGHT_ELBOW] = np.asarray(r_elbow_mp, dtype=np.float64)
    p3[LEFT_WRIST] = np.asarray(l_wrist_mp, dtype=np.float64)
    p3[RIGHT_WRIST] = np.asarray(r_wrist_mp, dtype=np.float64)
    p3[LEFT_EAR] = r_h @ np.array([0.08, -0.60, 0.0])
    p3[RIGHT_EAR] = r_h @ np.array([-0.08, -0.60, 0.0])
    p3[LEFT_EYE] = r_h @ np.array([0.04, -0.625, -0.08])
    p3[RIGHT_EYE] = r_h @ np.array([-0.04, -0.625, -0.08])
    p3[NOSE] = r_h @ np.array([0.0, -0.568, -0.12])

    p2 = np.full((33, 3), 0.5, dtype=np.float64)
    p2[LEFT_HIP, :2] = [0.5 - 0.08 * np.cos(torso_yaw), 0.58]
    p2[RIGHT_HIP, :2] = [0.5 + 0.08 * np.cos(torso_yaw), 0.58]
    p2[LEFT_SHOULDER, :2] = [0.5 - 0.12 * np.cos(torso_yaw), 0.35]
    p2[RIGHT_SHOULDER, :2] = [0.5 + 0.12 * np.cos(torso_yaw), 0.35]
    p2[LEFT_WRIST, :2] = [0.42 if not (l_occl or overlap_iou > 0.2) else 0.49, 0.45]
    p2[RIGHT_WRIST, :2] = [0.58 if not (r_occl or overlap_iou > 0.2) else 0.51, 0.45]
    p2[LEFT_EAR, :2] = [0.45, 0.22]
    p2[RIGHT_EAR, :2] = [0.55, 0.22]
    p2[NOSE, :2] = [0.50 - 0.05 * np.sin(head_yaw), 0.24]
    vis = np.full(33, 0.95, dtype=np.float64)
    vis[LEFT_WRIST] = l_wr_vis
    vis[RIGHT_WRIST] = r_wr_vis

    chains = [
        ("index", INDEX_MCP, INDEX_PIP, INDEX_DIP, INDEX_TIP, 0.085),
        ("middle", MIDDLE_MCP, MIDDLE_PIP, MIDDLE_DIP, MIDDLE_TIP, 0.090),
        ("ring", RING_MCP, RING_PIP, RING_DIP, RING_TIP, 0.085),
        ("pinky", PINKY_MCP, PINKY_PIP, PINKY_DIP, PINKY_TIP, 0.075),
    ]
    mcp_z = {"index": 0.033, "middle": 0.011, "ring": -0.011, "pinky": -0.033}
    hands = {}
    for side, s, wr_i, idx_i, pnk_i, curl_v in (
        ("Left", 1.0, LEFT_WRIST, LEFT_INDEX, LEFT_PINKY, l_curl),
        ("Right", -1.0, RIGHT_WRIST, RIGHT_INDEX, RIGHT_PINKY, r_curl),
    ):
        if heart_pose:
            x_fwd = np.array([-0.25 * s, -0.95, -0.15], dtype=np.float64)
            z_raw = np.array([-0.15 * s, 0.20, -0.95], dtype=np.float64)
        else:
            x_fwd = np.array([0.0, -0.35, -0.94], dtype=np.float64)
            z_raw = np.array([0.0, -0.94, 0.35], dtype=np.float64)
        x_fwd /= np.linalg.norm(x_fwd)
        z_raw -= np.dot(z_raw, x_fwd) * x_fwd
        z_lat = z_raw / np.linalg.norm(z_raw)
        palmar_in = np.array([-s, 0.0, 0.0], dtype=np.float64)
        palmar_in -= np.dot(palmar_in, x_fwd) * x_fwd + np.dot(palmar_in, z_lat) * z_lat
        palmar_in /= max(float(np.linalg.norm(palmar_in)), 1e-6)
        p3[idx_i] = p3[wr_i] + 0.085 * x_fwd + 0.032 * z_lat
        p3[pnk_i] = p3[wr_i] + 0.085 * x_fwd - 0.032 * z_lat

        pts = np.zeros((21, 3), dtype=np.float64)
        tcurl = 0.25
        a1, a2 = curl_v * 1.15, curl_v * 1.35
        pts[THUMB_CMC] = 0.028 * z_lat + 0.025 * x_fwd + 0.008 * palmar_in
        pts[THUMB_MCP] = 0.044 * z_lat + 0.048 * x_fwd + 0.015 * palmar_in
        pts[THUMB_IP] = (0.048 - 0.01 * tcurl) * z_lat + 0.068 * x_fwd + (0.022 + 0.02 * tcurl) * palmar_in
        pts[THUMB_TIP] = (0.045 - 0.02 * tcurl) * z_lat + (0.084 - 0.015 * tcurl) * x_fwd + (0.030 + 0.03 * tcurl) * palmar_in
        for name, mcp, pip, dip, tip, pl in chains:
            pts[mcp] = mcp_z[name] * z_lat + pl * x_fwd
            pts[pip] = pts[mcp] + 0.035 * (np.cos(a1) * x_fwd + np.sin(a1) * palmar_in)
            pts[dip] = pts[pip] + 0.025 * (np.cos(a2) * x_fwd + np.sin(a2) * palmar_in)
            pts[tip] = pts[dip] + 0.020 * (np.cos(a2 + 0.2) * x_fwd + np.sin(a2 + 0.2) * palmar_in)

        is_o = l_occl if side == "Left" else r_occl
        hands[side] = HandObservation(
            handedness=side.lower(),
            landmarks_2d=_make_hand_2d(tuple(p2[wr_i, :2])),
            landmarks_3d=pts,
            score=0.32 if is_o else 0.92,
            timestamp=t,
            tracking_valid=(not is_o and not ambiguous),
            is_held=False,
            is_fresh=(not is_o),
            is_occluded=is_o,
            overlap_iou=overlap_iou,
            identity_confidence=0.35 if ambiguous else 0.95,
            identity_ambiguous=ambiguous,
        )

    return PerceptionResult(
        pose_detected=True,
        pose_2d=p2,
        pose_3d=p3,
        pose_visibility=vis,
        left_hand=hands["Left"] if include_l_hand else None,
        right_hand=hands["Right"] if include_r_hand else None,
        occlusion_warning=bool(l_occl or r_occl or l_wr_vis < 0.45 or r_wr_vis < 0.45),
        timestamp=t,
        tracking_valid=True,
        hands_overlapping=overlap_iou > 0.2,
        hand_overlap_iou=overlap_iou,
        hand_identity_ambiguous=ambiguous,
        head_orientation=estimate_head_orientation(p3, p2, vis),
        left_hand_in_frame=bool(l_wr_vis >= 0.30),
        right_hand_in_frame=bool(r_wr_vis >= 0.30),
    )


def run_overlap_occlusion_60s() -> dict[str, object]:
    """Phase 5.2: 60s (1800 frames @ 30 Hz) hand overlap & temporary occlusion stability benchmark."""
    print("Running 60s (1800-frame) hand overlap + temporary occlusion benchmark...")
    sim = UnitreeG1Simulator(SCENE_XML)
    ret = UnitreeG1Retargeter(sim.model, mirror_robot=True)
    traj = AdaptiveTrajectoryGenerator(ret.joint_names, ret.lower_limits, ret.upper_limits)
    ctrl = JointPDController(ret.joint_names, ret.lower_limits, ret.upper_limits)
    h_diag = HandTrackingDiagnostics()
    r_diag = RobotFeasibilityDiagnostics()

    resets = 0
    limit_viols = 0
    self_cols = 0
    occ_frames = 0
    t_s = time.perf_counter()
    for i in range(1800):
        t = i / 30.0
        cyc = i % 150  # 5s cycle: track (0..69), approach/overlap (70..94), 0.7s occlusion/drop (95..116), recover (117..149)
        if 70 <= cyc < 95:
            u = (cyc - 70) / 24.0
            sep = 0.14 * (1.0 - u) + 0.055 * u
            obs = _make_synth_obs(t, l_wrist_mp=np.array([sep, -0.30, -0.40]), r_wrist_mp=np.array([-sep, -0.30, -0.40]), l_curl=0.70, r_curl=0.70, overlap_iou=0.45 * u)
        elif 95 <= cyc < 117:
            occ_frames += 1
            obs = _make_synth_obs(
                t,
                l_wrist_mp=np.array([0.055, -0.30, -0.40]),
                r_wrist_mp=np.array([-0.055, -0.30, -0.40]),
                l_curl=0.70,
                r_curl=0.70,
                include_l_hand=(cyc % 3 == 0),
                l_occl=True,
                ambiguous=(cyc % 4 == 0),
                overlap_iou=0.65,
                l_wr_vis=0.25 if cyc > 105 else 0.75,
            )
        else:
            obs = _make_synth_obs(t, l_curl=0.65, r_curl=0.65)

        res = ret.retarget(obs)
        if i == 0:
            traj.reset(res.q_controlled, initial_t=t)
            ctrl.reset(res.q_controlled, initial_t=t)
            sim.apply_controlled_joints(ret.qpos_indices, res.q_controlled)
        qm, qdm = sim.get_controlled_state(ret.qpos_indices)
        tr = traj.step(res.q_controlled, t, confidence=res.joint_confidence, q_actual=qm, v_actual=qdm, ik_error_m=res.ik_position_error_m, occlusion_warning=obs.occlusion_warning)
        cr = ctrl.step(tr.q_ref, timestamp=t, v_commanded=tr.v_ref, q_measured=qm, q_dot_measured=qdm, q_raw_ik=res.q_controlled)
        sim.apply_controlled_joints(
            ret.qpos_indices,
            cr.q_actual,
            q_dot_values=cr.q_dot_actual,
            ctrl_targets=cr.q_ctrl_target,
            enforce_collision_guard=True,
        )
        q_after, _ = sim.get_controlled_state(ret.qpos_indices)
        if np.any(q_after < ret.lower_limits - 0.03) or np.any(q_after > ret.upper_limits + 0.03):
            limit_viols += 1
        self_cols += _count_real_self_collisions(sim)
        if res.left_hand_state:
            resets = max(resets, int(res.left_hand_state.unintended_neutral_resets))
        h_diag.update(obs)
        r_diag.update(res)

    sim.close()
    return {
        "simulated_duration_s": 60.0,
        "frames": 1800,
        "occlusion_overlap_frames": int(occ_frames),
        "wall_compute_s": round(time.perf_counter() - t_s, 2),
        "unintended_neutral_resets": int(resets),
        "executed_joint_limit_violations": int(limit_viols),
        "mujoco_self_collisions": int(self_cols),
        "collision_guard_interventions": int(sim.collision_interventions),
        "robot_feasibility": r_diag.summary().to_dict(),
    }


def run_phase5_scenarios() -> dict[str, object]:
    """Phase 5.3–5.7 verification scenarios."""
    print("Running Phase 5 scenarios 3–7 (independent L/R, heart, head torso-assist, torso yaw compensation, limits/collisions)...")
    sim = UnitreeG1Simulator(SCENE_XML)
    out: dict[str, object] = {}

    # 3. Left/Right independent movement (explicit 5-case verification with mirror_robot=True)
    ret_ind = UnitreeG1Retargeter(sim.model, mirror_robot=True)
    l_base_el = np.array([0.24, -0.24, -0.18])
    r_base_el = np.array([-0.24, -0.24, -0.18])
    l_base_wr = np.array([0.18, -0.26, -0.36])
    r_base_wr = np.array([-0.18, -0.26, -0.36])

    def _run_ind_case(fn):
        ret_ind.reset()
        for w_i in range(12):
            rw0 = ret_ind.retarget(
                _make_synth_obs(
                    w_i / 30.0,
                    l_elbow_mp=l_base_el,
                    r_elbow_mp=r_base_el,
                    l_wrist_mp=l_base_wr,
                    r_wrist_mp=r_base_wr,
                    l_curl=0.10,
                    r_curl=0.10,
                )
            )
        ql0, qr0 = rw0.q_controlled[3:10].copy(), rw0.q_controlled[21:28].copy()
        lh0, rh0 = rw0.q_controlled[10:21].copy(), rw0.q_controlled[28:39].copy()
        res_c = rw0
        for s_i in range(18):
            u = min(1.0, (s_i + 1) / 14.0)
            res_c = ret_ind.retarget(fn((12 + s_i) / 30.0, u))
        return {
            "left_arm_disp_rad": round(float(np.linalg.norm(res_c.q_controlled[3:10] - ql0)), 4),
            "right_arm_disp_rad": round(float(np.linalg.norm(res_c.q_controlled[21:28] - qr0)), 4),
            "left_hand_disp_rad": round(float(np.linalg.norm(res_c.q_controlled[10:21] - lh0)), 4),
            "right_hand_disp_rad": round(float(np.linalg.norm(res_c.q_controlled[28:39] - rh0)), 4),
            "left_shoulder_pitch_delta_rad": round(float(res_c.q_controlled[3] - ql0[0]), 4),
            "right_shoulder_pitch_delta_rad": round(float(res_c.q_controlled[21] - qr0[0]), 4),
        }

    case_left_only = _run_ind_case(
        lambda t, u: _make_synth_obs(
            t,
            l_elbow_mp=np.array([0.24, -0.32 - 0.14 * u, -0.26]),
            r_elbow_mp=r_base_el,
            l_wrist_mp=np.array([0.18, -0.26 - 0.24 * u, -0.44]),
            r_wrist_mp=r_base_wr,
            l_curl=0.10 + 0.70 * u,
            r_curl=0.10,
        )
    )
    case_right_only = _run_ind_case(
        lambda t, u: _make_synth_obs(
            t,
            l_elbow_mp=l_base_el,
            r_elbow_mp=np.array([-0.24, -0.32 - 0.14 * u, -0.26]),
            l_wrist_mp=l_base_wr,
            r_wrist_mp=np.array([-0.18, -0.26 - 0.24 * u, -0.44]),
            l_curl=0.10,
            r_curl=0.10 + 0.70 * u,
        )
    )
    case_opposite = _run_ind_case(
        lambda t, u: _make_synth_obs(
            t,
            l_elbow_mp=np.array([0.24, -0.24 - 0.18 * u, -0.18]),
            r_elbow_mp=np.array([-0.24, -0.24 + 0.16 * u, -0.10]),
            l_wrist_mp=np.array([0.18, -0.26 - 0.24 * u, -0.38]),
            r_wrist_mp=np.array([-0.18, -0.26 + 0.22 * u, -0.16]),
            l_curl=0.10 + 0.65 * u,
            r_curl=0.10,
        )
    )
    case_cross = _run_ind_case(
        lambda t, u: _make_synth_obs(
            t,
            l_elbow_mp=l_base_el,
            r_elbow_mp=r_base_el,
            l_wrist_mp=np.array([0.18 - 0.28 * u, -0.28, -0.38]),
            r_wrist_mp=np.array([-0.18 + 0.28 * u, -0.28, -0.34]),
            l_curl=0.25,
            r_curl=0.25,
        )
    )
    out["left_right_independent"] = {
        "left_arm_moved_rad": case_left_only["left_arm_disp_rad"],
        "right_arm_isolation_drift_rad": case_left_only["right_arm_disp_rad"],
        "left_only": case_left_only,
        "right_only": case_right_only,
        "opposite_directions": case_opposite,
        "crossing_hands": case_cross,
    }

    # 4. Heart gesture formation & release
    ret_h = UnitreeG1Retargeter(sim.model, mirror_robot=True)
    for i in range(25):
        rh = ret_h.retarget(_make_synth_obs(i / 30.0, l_wrist_mp=np.array([0.075, -0.32, -0.44]), r_wrist_mp=np.array([-0.075, -0.32, -0.44]), l_curl=0.80, r_curl=0.80, heart_pose=True))
    m_hold = evaluate_heart_gesture_pose(sim.model, sim.data, ret_h, rh.q_controlled)
    for i in range(25, 45):
        rh_rel = ret_h.retarget(_make_synth_obs(i / 30.0, l_wrist_mp=np.array([0.18, -0.26, -0.35]), r_wrist_mp=np.array([-0.18, -0.26, -0.35]), l_curl=0.15, r_curl=0.15))
    m_rel = evaluate_heart_gesture_pose(sim.model, sim.data, ret_h, rh_rel.q_controlled)
    out["heart_formation_and_release"] = {
        "hold_thumb_dist_m": round(float(m_hold["thumb_tip_distance_m"]), 4),
        "hold_index_dist_m": round(float(m_hold["index_tip_distance_m"]), 4),
        "hold_penetration": bool(m_hold["finger_penetration"]),
        "release_min_finger_dist_m": round(float(m_rel["min_interhand_finger_distance_m"]), 4),
    }

    # 5. Head movement + documented torso-assist
    ret_ha = UnitreeG1Retargeter(sim.model, mirror_robot=True, enable_torso_head_assist=True)
    for i in range(15):
        rhl = ret_ha.retarget(_make_synth_obs(i / 30.0, head_yaw=0.55))
    for i in range(15, 30):
        rhr = ret_ha.retarget(_make_synth_obs(i / 30.0, head_yaw=-0.55))
    out["head_torso_assist"] = {
        "has_actuated_head": ret_ha.has_actuated_head,
        "left_turn_waist_yaw_rad": round(float(rhl.q_controlled[0]), 4),
        "right_turn_waist_yaw_rad": round(float(rhr.q_controlled[0]), 4),
    }

    # 6. Torso yaw + world-frame arm compensation
    ret_ty = UnitreeG1Retargeter(sim.model, mirror_robot=True)
    l_w = np.array([0.16, -0.22, -0.38])
    r_w = np.array([-0.16, -0.22, -0.38])
    for i in range(15):
        r0 = ret_ty.retarget(_make_synth_obs(i / 30.0, torso_yaw=0.0, l_wrist_mp=l_w, r_wrist_mp=r_w))
    d = mujoco.MjData(sim.model)
    d.qpos[:] = ret_ty._base_qpos; d.qpos[ret_ty.qpos_indices] = r0.q_controlled; mujoco.mj_kinematics(sim.model, d)
    lw0 = d.xpos[ret_ty._l_wrist_yaw_body_id].copy(); rw0 = d.xpos[ret_ty._r_wrist_yaw_body_id].copy()
    for i in range(36):
        yaw = 0.45 * min(1.0, (i + 1) / 18.0)
        r1 = ret_ty.retarget(_make_synth_obs((15 + i) / 30.0, torso_yaw=yaw, l_wrist_mp=l_w, r_wrist_mp=r_w))
    d.qpos[:] = ret_ty._base_qpos; d.qpos[ret_ty.qpos_indices] = r1.q_controlled; mujoco.mj_kinematics(sim.model, d)
    lw1 = d.xpos[ret_ty._l_wrist_yaw_body_id].copy(); rw1 = d.xpos[ret_ty._r_wrist_yaw_body_id].copy()
    out["torso_yaw_world_compensation"] = {
        "waist_yaw_rad": round(float(r1.q_controlled[0]), 4),
        "left_wrist_world_drift_m": round(float(np.linalg.norm(lw1 - lw0)), 4),
        "right_wrist_world_drift_m": round(float(np.linalg.norm(rw1 - rw0)), 4),
    }

    # 7. Joint-limit & collision stress test
    ret_st = UnitreeG1Retargeter(sim.model, mirror_robot=True)
    lim_viols = 0
    col_cnt = 0
    logged_failures = 0
    for i in range(30):
        # Crossed & hyper-extended unreachable stress targets
        rs = ret_st.retarget(
            _make_synth_obs(
                i / 30.0,
                l_wrist_mp=np.array([-0.65, -0.30, -1.25]),
                r_wrist_mp=np.array([0.65, -0.30, -1.25]),
                l_elbow_mp=np.array([-0.40, -0.25, -0.70]),
                r_elbow_mp=np.array([0.40, -0.25, -0.70]),
            )
        )
        if np.any(rs.q_controlled < ret_st.lower_limits - 1e-6) or np.any(rs.q_controlled > ret_st.upper_limits + 1e-6):
            lim_viols += 1
        d.qpos[:] = ret_st._base_qpos; d.qpos[ret_st.qpos_indices] = rs.q_controlled; mujoco.mj_kinematics(sim.model, d); mujoco.mj_collision(sim.model, d)
        if ret_st._has_upper_body_self_collision():
            col_cnt += 1
        if rs.feasibility and rs.feasibility.ik_failure_records:
            logged_failures += len(rs.feasibility.ik_failure_records)
    out["joint_limit_collision_stress"] = {
        "frames": 30,
        "joint_limit_violations": int(lim_viols),
        "upper_body_self_collisions": int(col_cnt),
        "explicit_ik_failure_records_logged": int(logged_failures),
    }
    sim.close()
    return out


def main() -> None:
    parser = argparse.ArgumentParser(description="Live Performance & Robustness Benchmark Runner")
    parser.add_argument("--duration", type=float, default=60.0, help="Duration (seconds) for 60s benchmarks (default: 60).")
    parser.add_argument("--skip-webcam", action="store_true", help="Skip /dev/video0 runs.")
    args = parser.parse_args()

    report: dict[str, object] = {}
    if not args.skip_webcam:
        report["live_webcam_headless"] = _run_camera_benchmark(
            name="live_webcam_headless",
            duration_s=args.duration,
            use_webcam=True,
            render=False,
            async_hands=True,
            hand_stride=2,
        )
        report["live_webcam_rendered_stride2"] = _run_camera_benchmark(
            name="live_webcam_rendered_stride2",
            duration_s=args.duration,
            use_webcam=True,
            render=True,
            render_stride=2,
            async_hands=True,
            hand_stride=2,
            out_mp4=OUTPUTS / "live_60s_rendered_demo.mp4",
        )

    report["both_hands_in_frame_60s"] = _run_camera_benchmark(
        name="both_hands_in_frame_60s",
        duration_s=args.duration,
        use_webcam=False,
        video_path=REAL_VIDEO,
        render=True,
        render_stride=2,
        async_hands=False,
        hand_stride=1,
        out_mp4=OUTPUTS / "both_hands_60s_demo.mp4",
    )
    report["overlap_and_occlusion_60s"] = run_overlap_occlusion_60s()
    report["phase5_scenarios_3_to_7"] = run_phase5_scenarios()

    out_path = OUTPUTS / "live_optimization_report.json"
    out_path.write_text(json.dumps(report, indent=2))
    print(f"Saved report -> {out_path}")


if __name__ == "__main__":
    main()
