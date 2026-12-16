"""Genuine Live Two-Hand Webcam Validation Runner (with optional fast probe)."""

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
    INDEX_TIP,
    PerceptionResult,
    PoseHandTracker,
    THUMB_TIP,
    compute_palm_basis_3d,
)
from imitation.retargeting import UnitreeG1Retargeter
from imitation.robust_diagnostics import HandTrackingDiagnostics, RobotFeasibilityDiagnostics
from imitation.sim import UnitreeG1Simulator
from imitation.trajectory import AdaptiveTrajectoryGenerator
from imitation.visualization import draw_skeleton_overlay

SCENE_XML = PROJECT_ROOT / "assets" / "unitree_g1" / "scene_with_revo_hands.xml"
POSE_MODEL = PROJECT_ROOT / "assets" / "models" / "pose_landmarker_lite.task"
HAND_MODEL = PROJECT_ROOT / "assets" / "models" / "hand_landmarker.task"


def _stats(vals: list[float]) -> dict[str, float]:
    if not vals:
        return {"mean": 0.0, "median": 0.0, "p95": 0.0, "max": 0.0}
    arr = np.asarray(vals, dtype=np.float64)
    return {
        "mean": round(float(np.mean(arr)), 3),
        "median": round(float(np.median(arr)), 3),
        "p95": round(float(np.percentile(arr, 95)), 3),
        "max": round(float(np.max(arr)), 3),
    }


def _count_sc(sim: UnitreeG1Simulator) -> int:
    cnt = 0
    for ci in range(int(sim.data.ncon)):
        con = sim.data.contact[ci]
        if con.dist >= 0.0:
            continue
        b1, b2 = int(sim.model.geom_bodyid[con.geom1]), int(sim.model.geom_bodyid[con.geom2])
        if b1 <= 0 or b2 <= 0 or sim.model.body_parentid[b1] == b2 or sim.model.body_parentid[b2] == b1:
            continue
        n1 = mujoco.mj_id2name(sim.model, mujoco.mjtObj.mjOBJ_BODY, b1) or ""
        n2 = mujoco.mj_id2name(sim.model, mujoco.mjtObj.mjOBJ_BODY, b2) or ""
        if any(k in f"{n1}--{n2}" for k in ("wrist", "elbow", "shoulder", "hand")):
            cnt += 1
    return cnt


def build_arg_parser() -> argparse.ArgumentParser:
    """Builds CLI argument parser for live two-hand webcam validation."""
    ap = argparse.ArgumentParser(description="Live two-hand webcam validation runner.")
    ap.add_argument("--camera", type=int, default=0)
    ap.add_argument("--duration", type=float, default=60.0)
    ap.add_argument("--probe-seconds", type=float, default=0.0, help="If >0, run quick probe and return code 2 if hands not in view.")
    ap.add_argument("--render-stride", type=int, default=2)
    ap.add_argument("--show", action="store_true", help="Display live OpenCV webcam preview with landmarks and hand-framing HUD.")
    return ap


def parse_args(argv: list[str] | None = None) -> argparse.Namespace:
    """Parses CLI arguments for live two-hand webcam validation."""
    return build_arg_parser().parse_args(argv)


def _fresh_status_label(hand: object | None) -> str:
    if hand is None:
        return "NONE"
    return "FRESH" if bool(getattr(hand, "is_fresh", True)) else "HELD"


def render_live_preview_frame(
    frame_bgr: np.ndarray,
    obs: PerceptionResult,
    *,
    fps: float,
    elapsed_s: float,
    duration_s: float,
) -> np.ndarray:
    """Draws landmarks, LEFT/RIGHT labels, framing/freshness HUD, FPS/time, and out-of-frame warnings."""
    canvas = draw_skeleton_overlay(frame_bgr, obs)
    h, w = canvas.shape[:2]

    # Top dark HUD strip
    hud_h = min(76, h)
    overlay_top = canvas[:hud_h, :].copy()
    cv2.rectangle(overlay_top, (0, 0), (w, hud_h), (18, 20, 24), -1)
    canvas[:hud_h, :] = cv2.addWeighted(overlay_top, 0.78, canvas[:hud_h, :], 0.22, 0.0)

    cv2.putText(
        canvas,
        f"FPS: {fps:.1f}  |  Time: {elapsed_s:.1f}s / {duration_s:.0f}s  |  Press 'q' to stop",
        (12, 22),
        cv2.FONT_HERSHEY_SIMPLEX,
        0.55,
        (240, 240, 240),
        1,
        cv2.LINE_AA,
    )

    l_in = bool(getattr(obs, "left_hand_in_frame", False))
    r_in = bool(getattr(obs, "right_hand_in_frame", False))
    l_fresh_txt = _fresh_status_label(obs.left_hand)
    r_fresh_txt = _fresh_status_label(obs.right_hand)
    l_color = (60, 220, 120) if l_in else (60, 80, 255)
    r_color = (60, 220, 120) if r_in else (60, 80, 255)

    cv2.putText(
        canvas,
        f"LEFT: {'IN-FRAME' if l_in else 'OUT-OF-FRAME'} ({l_fresh_txt})",
        (12, 45),
        cv2.FONT_HERSHEY_SIMPLEX,
        0.50,
        l_color,
        1,
        cv2.LINE_AA,
    )
    cv2.putText(
        canvas,
        f"RIGHT: {'IN-FRAME' if r_in else 'OUT-OF-FRAME'} ({r_fresh_txt})",
        (12, 66),
        cv2.FONT_HERSHEY_SIMPLEX,
        0.50,
        r_color,
        1,
        cv2.LINE_AA,
    )

    # Clear LEFT / RIGHT labels anchored near each detected hand
    for side_label, hand, color in (
        ("LEFT", obs.left_hand, (255, 200, 60)),
        ("RIGHT", obs.right_hand, (255, 110, 200)),
    ):
        if hand is None or getattr(hand, "landmarks_2d", None) is None:
            continue
        pts = hand.landmarks_2d
        if len(pts) == 0:
            continue
        min_x = float(np.min(pts[:, 0]))
        min_y = float(np.min(pts[:, 1]))
        tx = int(np.clip(min_x * w, 8, max(8, w - 140)))
        ty = int(np.clip(min_y * h - 10, 96, max(96, h - 46)))
        tag = f"{side_label} ({_fresh_status_label(hand)})"
        cv2.rectangle(canvas, (tx - 4, ty - 18), (min(w - 4, tx + 132), ty + 5), (20, 20, 24), -1)
        cv2.putText(canvas, tag, (tx, ty), cv2.FONT_HERSHEY_SIMPLEX, 0.50, color, 2, cv2.LINE_AA)

    # Prominent bottom warning banner if either hand leaves camera FOV
    if not l_in or not r_in:
        if not l_in and not r_in:
            warn_msg = "WARNING: BOTH HANDS OUTSIDE FRAME"
        elif not l_in:
            warn_msg = "WARNING: LEFT HAND OUTSIDE FRAME"
        else:
            warn_msg = "WARNING: RIGHT HAND OUTSIDE FRAME"
        bar_y0 = max(0, h - 38)
        cv2.rectangle(canvas, (0, bar_y0), (w, h), (30, 30, 210), -1)
        cv2.putText(
            canvas,
            warn_msg,
            (16, h - 12),
            cv2.FONT_HERSHEY_SIMPLEX,
            0.62,
            (255, 255, 255),
            2,
            cv2.LINE_AA,
        )

    return canvas


class _PreviewWindow:
    """Manages optional OpenCV preview window lifecycle and safe 'q' / close-button shutdown."""

    WINDOW_NAME = "Live Two-Hand Validation (Press 'q' to stop)"

    def __init__(self, *, enabled: bool) -> None:
        self.enabled = bool(enabled)
        self._opened = False
        self.closed = False
        self.stopped_by_user = False

    def show(self, frame_bgr: np.ndarray) -> bool:
        """Displays `frame_bgr` when enabled; returns True if user requested stop."""
        if not self.enabled:
            return False
        cv2.imshow(self.WINDOW_NAME, frame_bgr)
        self._opened = True
        key = cv2.waitKey(1) & 0xFF
        if key in (ord("q"), ord("Q")):
            self.stopped_by_user = True
            return True
        try:
            if cv2.getWindowProperty(self.WINDOW_NAME, cv2.WND_PROP_VISIBLE) < 1:
                self.stopped_by_user = True
                return True
        except cv2.error:
            pass
        return False

    def close(self) -> None:
        """Idempotently closes the preview window if it was opened."""
        if not self.enabled or not self._opened or self.closed:
            return
        try:
            cv2.destroyWindow(self.WINDOW_NAME)
        except cv2.error:
            try:
                cv2.destroyAllWindows()
            except cv2.error:
                pass
        try:
            cv2.waitKey(1)
        except cv2.error:
            pass
        self.closed = True


def main(argv: list[str] | None = None) -> int:
    args = parse_args(argv)

    cv2.setNumThreads(1)
    run_s = float(args.probe_seconds) if args.probe_seconds > 0 else float(args.duration)
    is_probe = args.probe_seconds > 0

    sim = UnitreeG1Simulator(SCENE_XML, render_width=640, render_height=480)
    sim.warmup_renderer()
    ret = UnitreeG1Retargeter(sim.model, mirror_robot=True)
    traj = AdaptiveTrajectoryGenerator(ret.joint_names, ret.lower_limits, ret.upper_limits)
    ctrl = JointPDController(ret.joint_names, ret.lower_limits, ret.upper_limits)
    tracker = PoseHandTracker(POSE_MODEL, HAND_MODEL, enable_hands=True, hand_stride=2, async_hands=True)
    cap = cv2.VideoCapture(args.camera)
    cap.set(cv2.CAP_PROP_FOURCC, cv2.VideoWriter_fourcc(*"MJPG"))
    cap.set(cv2.CAP_PROP_FRAME_WIDTH, 640)
    cap.set(cv2.CAP_PROP_FRAME_HEIGHT, 480)
    cap.set(cv2.CAP_PROP_FPS, 30)
    cap.set(cv2.CAP_PROP_BUFFERSIZE, 1)
    if not cap.isOpened():
        raise RuntimeError(f"Failed to open camera {args.camera}")
    reader = _LatestCameraReader(cap)
    h_diag = HandTrackingDiagnostics()
    r_diag = RobotFeasibilityDiagnostics()

    mp4_path = PROJECT_ROOT / "outputs" / "live_two_hand_60s.mp4"
    rep_path = PROJECT_ROOT / "outputs" / "live_two_hand_60s_report.json"
    writer = None if is_probe else _AsyncVideoWriter(mp4_path, 30.0, (1280, 480))
    preview = _PreviewWindow(enabled=bool(args.show))

    hand_age_ms, wrist_step_l_m, wrist_step_r_m, thumb_tip_step_m, index_tip_step_m = [], [], [], [], []
    prev_wr = {"left": None, "right": None}
    prev_tips = {"left": None, "right": None}
    frames = 0
    lim_viols = 0
    sc_cnt = 0
    last_ts = -1
    cached_robot = None
    t0 = time.perf_counter()

    try:
        while (time.perf_counter() - t0) < run_s:
            ok, raw_fr, _ = reader.read(timeout=0.5)
            if not ok or raw_fr is None:
                continue
            fr = cv2.flip(raw_fr, 1)
            now = time.perf_counter()
            ts_ms = max(last_ts + 1, int((now - t0) * 1000.0))
            last_ts = ts_ms
            obs = tracker.process(fr, ts_ms, mirrored=True)
            hand_age_ms.append(float(obs.hand_result_age_s) * 1000.0)

            for side, hand, wr_list in (("left", obs.left_hand, wrist_step_l_m), ("right", obs.right_hand, wrist_step_r_m)):
                if hand is not None and hand.landmarks_3d is not None:
                    cur_w = hand.landmarks_3d[HAND_WRIST]
                    cur_tips = np.stack([hand.landmarks_3d[THUMB_TIP], hand.landmarks_3d[INDEX_TIP]], axis=0)
                    if prev_wr[side] is not None:
                        wr_list.append(float(np.linalg.norm(cur_w - prev_wr[side])))
                    if prev_tips[side] is not None:
                        thumb_tip_step_m.append(float(np.linalg.norm(cur_tips[0] - prev_tips[side][0])))
                        index_tip_step_m.append(float(np.linalg.norm(cur_tips[1] - prev_tips[side][1])))
                    prev_wr[side] = cur_w.copy()
                    prev_tips[side] = cur_tips.copy()
                else:
                    prev_wr[side] = None
                    prev_tips[side] = None

            res = ret.retarget(obs)
            ts_s = obs.timestamp
            if frames == 0:
                traj.reset(res.q_controlled, initial_t=ts_s)
                ctrl.reset(res.q_controlled, initial_t=ts_s)
                sim.apply_controlled_joints(ret.qpos_indices, res.q_controlled)
            qm, qdm = sim.get_controlled_state(ret.qpos_indices)
            tr = traj.step(res.q_controlled, ts_s, confidence=res.joint_confidence, q_actual=qm, v_actual=qdm, ik_error_m=res.ik_position_error_m, occlusion_warning=obs.occlusion_warning)
            cr = ctrl.step(tr.q_ref, timestamp=ts_s, v_commanded=tr.v_ref, q_measured=qm, q_dot_measured=qdm, q_raw_ik=res.q_controlled)
            sim.apply_controlled_joints(ret.qpos_indices, cr.q_actual, q_dot_values=cr.q_dot_actual, ctrl_targets=cr.q_ctrl_target, enforce_collision_guard=True)
            q_after, _ = sim.get_controlled_state(ret.qpos_indices)
            if np.any(q_after < ret.lower_limits - 0.03) or np.any(q_after > ret.upper_limits + 0.03):
                lim_viols += 1
            sc_cnt += _count_sc(sim)

            if writer is not None:
                if (frames % max(1, args.render_stride) == 0) or (cached_robot is None):
                    cached_robot = sim.render_bgr()
                ov = draw_skeleton_overlay(fr, obs)
                if ov.shape[:2] != (480, 640):
                    ov = cv2.resize(ov, (640, 480))
                writer.write(np.hstack([ov, cached_robot]))

            h_diag.update(obs)
            r_diag.update(res)
            frames += 1

            if preview.enabled:
                elapsed_now = max(time.perf_counter() - t0, 1e-6)
                cur_fps = frames / elapsed_now
                preview_bgr = render_live_preview_frame(
                    fr,
                    obs,
                    fps=cur_fps,
                    elapsed_s=elapsed_now,
                    duration_s=run_s,
                )
                if preview.show(preview_bgr):
                    break
    finally:
        elapsed = max(time.perf_counter() - t0, 1e-6)
        preview.close()
        if writer is not None:
            writer.release()
        reader.release()
        tracker.close()
        sim.close()

    h_sum = h_diag.summary()
    r_sum = r_diag.summary()
    report = {
        "mode": "probe" if is_probe else "live_60s",
        "stopped_by_user": bool(preview.stopped_by_user),
        "frames": int(frames),
        "elapsed_s": round(elapsed, 2),
        "effective_fps": round(frames / elapsed, 2),
        "dropped_camera_frames": int(reader.dropped_frames),
        "hand_result_age_ms": _stats(hand_age_ms),
        "continuity": {
            "left_wrist_step_m": _stats(wrist_step_l_m),
            "right_wrist_step_m": _stats(wrist_step_r_m),
            "thumb_tip_step_m": _stats(thumb_tip_step_m),
            "index_tip_step_m": _stats(index_tip_step_m),
        },
        "executed_safety": {
            "joint_limit_violations": int(lim_viols),
            "mujoco_self_collision_contacts": int(sc_cnt),
            "collision_guard_interventions": int(sim.collision_interventions),
        },
        "hand_tracking": h_sum.to_dict(),
        "robot_feasibility": r_sum.to_dict(),
    }

    if is_probe:
        l_vis_frac = h_sum.left_in_frame_frames / max(h_sum.total_frames, 1)
        r_vis_frac = h_sum.right_in_frame_frames / max(h_sum.total_frames, 1)
        print(json.dumps({
            "probe_frames": h_sum.total_frames,
            "left_in_frame_frac": round(l_vis_frac, 3),
            "right_in_frame_frac": round(r_vis_frac, 3),
            "left_det_rate": round(h_sum.left_detection_rate, 3),
            "right_det_rate": round(h_sum.right_detection_rate, 3),
        }))
        return 0 if (l_vis_frac >= 0.50 and r_vis_frac >= 0.50) else 2

    rep_path.write_text(json.dumps(report, indent=2), encoding="utf-8")
    print(f"Saved live validation video -> {mp4_path} and report -> {rep_path}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
