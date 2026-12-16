"""Replayable Closed-Loop MuJoCo Demonstrations for Bimanual Control and Gestures."""

from __future__ import annotations

from dataclasses import asdict
import json
from pathlib import Path
import sys

import cv2
import mujoco
import numpy as np

PROJECT_ROOT = Path(__file__).resolve().parents[1]
if str(PROJECT_ROOT / "src") not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT / "src"))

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
)
from imitation.retargeting import HandContinuityState, UnitreeG1Retargeter, evaluate_heart_gesture_pose
from imitation.robust_diagnostics import RobotFeasibilityDiagnostics
from imitation.sim import UnitreeG1Simulator
from imitation.trajectory import AdaptiveTrajectoryGenerator

SCENE_XML = PROJECT_ROOT / "assets" / "unitree_g1" / "scene_with_revo_hands.xml"
DEMO_DIR = PROJECT_ROOT / "outputs" / "gesture_demos"
REPORT_PATH = PROJECT_ROOT / "outputs" / "bimanual_gesture_report.json"


def _make_obs(
    t: float,
    *,
    l_elbow: np.ndarray = np.array([0.24, -0.24, -0.18]),
    r_elbow: np.ndarray = np.array([-0.24, -0.24, -0.18]),
    l_wrist: np.ndarray = np.array([0.18, -0.26, -0.36]),
    r_wrist: np.ndarray = np.array([-0.18, -0.26, -0.36]),
    l_curl: float = 0.15,
    r_curl: float = 0.15,
    heart_pose: bool = False,
    occlude_left: bool = False,
    l_vis: float = 0.95,
) -> PerceptionResult:
    p3 = np.zeros((33, 3), dtype=np.float64)
    p3[LEFT_HIP] = np.array([0.11, 0.0, 0.0])
    p3[RIGHT_HIP] = np.array([-0.11, 0.0, 0.0])
    p3[LEFT_SHOULDER] = np.array([0.18, -0.45, 0.0])
    p3[RIGHT_SHOULDER] = np.array([-0.18, -0.45, 0.0])
    p3[LEFT_ELBOW] = np.asarray(l_elbow, dtype=np.float64)
    p3[RIGHT_ELBOW] = np.asarray(r_elbow, dtype=np.float64)
    p3[LEFT_WRIST] = np.asarray(l_wrist, dtype=np.float64)
    p3[RIGHT_WRIST] = np.asarray(r_wrist, dtype=np.float64)
    p3[LEFT_EAR] = np.array([0.08, -0.60, 0.0])
    p3[RIGHT_EAR] = np.array([-0.08, -0.60, 0.0])
    p3[LEFT_EYE] = np.array([0.04, -0.625, -0.08])
    p3[RIGHT_EYE] = np.array([-0.04, -0.625, -0.08])
    p3[NOSE] = np.array([0.0, -0.568, -0.12])
    p2 = np.full((33, 3), 0.5, dtype=np.float64)
    vis = np.full(33, 0.95, dtype=np.float64)
    vis[LEFT_WRIST] = l_vis

    hands = {}
    for side, s, wr_i, idx_i, pnk_i, curl_v in (
        ("left", 1.0, LEFT_WRIST, LEFT_INDEX, LEFT_PINKY, l_curl),
        ("right", -1.0, RIGHT_WRIST, RIGHT_INDEX, RIGHT_PINKY, r_curl),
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
        palmar_in /= np.linalg.norm(palmar_in)
        p3[idx_i] = p3[wr_i] + 0.08 * x_fwd + 0.03 * z_lat
        p3[pnk_i] = p3[wr_i] + 0.08 * x_fwd - 0.03 * z_lat

        pts3 = np.zeros((21, 3), dtype=np.float64)
        pts3[THUMB_CMC] = 0.025 * x_fwd + 0.030 * z_lat + 0.008 * palmar_in
        pts3[THUMB_MCP] = 0.048 * x_fwd + 0.045 * z_lat + 0.015 * palmar_in
        th1 = 0.35 + 0.55 * curl_v
        pts3[THUMB_IP] = pts3[THUMB_MCP] + 0.024 * (np.cos(th1) * x_fwd + np.sin(th1) * palmar_in)
        pts3[THUMB_TIP] = pts3[THUMB_IP] + 0.022 * (np.cos(th1 * 1.4) * x_fwd + np.sin(th1 * 1.4) * palmar_in)
        mcp_z = {"index": 0.033, "middle": 0.011, "ring": -0.011, "pinky": -0.033}
        for fname, mcp, pip, dip, tip, pl in (
            ("index", INDEX_MCP, INDEX_PIP, INDEX_DIP, INDEX_TIP, 0.085),
            ("middle", MIDDLE_MCP, MIDDLE_PIP, MIDDLE_DIP, MIDDLE_TIP, 0.090),
            ("ring", RING_MCP, RING_PIP, RING_DIP, RING_TIP, 0.085),
            ("pinky", PINKY_MCP, PINKY_PIP, PINKY_DIP, PINKY_TIP, 0.075),
        ):
            pts3[mcp] = pl * x_fwd + mcp_z[fname] * z_lat
            a1, a2, a3 = curl_v * 1.15, curl_v * 1.35, curl_v * 1.0
            pts3[pip] = pts3[mcp] + 0.035 * (np.cos(a1) * x_fwd + np.sin(a1) * palmar_in)
            pts3[dip] = pts3[pip] + 0.025 * (np.cos(a2) * x_fwd + np.sin(a2) * palmar_in)
            pts3[tip] = pts3[dip] + 0.020 * (np.cos(a3) * x_fwd + np.sin(a3) * palmar_in)
        pts2 = np.zeros((21, 3), dtype=np.float64)
        pts2[HAND_WRIST, :2] = [0.40 if side == "left" else 0.60, 0.52]
        hands[side] = HandObservation(
            handedness=side,
            landmarks_2d=pts2,
            landmarks_3d=pts3,
            score=0.25 if (side == "left" and occlude_left) else 0.95,
            timestamp=t,
            landmark_confidence=np.full(21, 0.25 if (side == "left" and occlude_left) else 0.95),
            landmark_valid_mask=np.ones(21, dtype=bool),
            is_fresh=not (side == "left" and occlude_left),
            is_occluded=(side == "left" and occlude_left),
            tracking_valid=not (side == "left" and occlude_left),
        )

    return PerceptionResult(
        pose_detected=True,
        pose_2d=p2,
        pose_3d=p3,
        pose_visibility=vis,
        left_hand=None if occlude_left else hands["left"],
        right_hand=hands["right"],
        occlusion_warning=occlude_left,
        timestamp=t,
        tracking_valid=True,
    )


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


def _run_demo(sim: UnitreeG1Simulator, name: str, video_name: str, steps: list[PerceptionResult], warmup_n: int = 20) -> dict[str, object]:
    ret = UnitreeG1Retargeter(sim.model, mirror_robot=True)
    traj = AdaptiveTrajectoryGenerator(ret.joint_names, ret.lower_limits, ret.upper_limits)
    ctrl = JointPDController(ret.joint_names, ret.lower_limits, ret.upper_limits)
    diag = RobotFeasibilityDiagnostics()
    sim.reset()
    DEMO_DIR.mkdir(parents=True, exist_ok=True)
    mp4_path = DEMO_DIR / video_name
    writer = cv2.VideoWriter(str(mp4_path), cv2.VideoWriter_fourcc(*"mp4v"), 30.0, (640, 480))
    lim_viols = 0
    sc_cnt = 0
    resets = 0
    q_ref0 = None
    q_fin = None
    last_res = None

    for idx, obs in enumerate(steps):
        res = ret.retarget(obs)
        last_res = res
        ts = obs.timestamp
        if idx == 0:
            traj.reset(res.q_controlled, initial_t=ts)
            ctrl.reset(res.q_controlled, initial_t=ts)
            sim.apply_controlled_joints(ret.qpos_indices, res.q_controlled)
        qm, qdm = sim.get_controlled_state(ret.qpos_indices)
        tr = traj.step(res.q_controlled, ts, confidence=res.joint_confidence, q_actual=qm, v_actual=qdm, ik_error_m=res.ik_position_error_m, occlusion_warning=obs.occlusion_warning)
        cr = ctrl.step(tr.q_ref, timestamp=ts, v_commanded=tr.v_ref, q_measured=qm, q_dot_measured=qdm, q_raw_ik=res.q_controlled)
        sim.apply_controlled_joints(ret.qpos_indices, cr.q_actual, q_dot_values=cr.q_dot_actual, ctrl_targets=cr.q_ctrl_target, enforce_collision_guard=True)
        q_after, _ = sim.get_controlled_state(ret.qpos_indices)
        if np.any(q_after < ret.lower_limits - 0.03) or np.any(q_after > ret.upper_limits + 0.03):
            lim_viols += 1
        sc_cnt += _count_sc(sim)
        diag.update(res)
        if res.left_hand_state:
            resets = max(resets, int(res.left_hand_state.unintended_neutral_resets))
        if idx == warmup_n - 1:
            q_ref0 = q_after.copy()
        q_fin = q_after.copy()

        bgr = sim.render_bgr()
        cv2.putText(bgr, f"{name} [{idx+1}/{len(steps)}]", (12, 26), cv2.FONT_HERSHEY_SIMPLEX, 0.6, (255, 255, 255), 2)
        cv2.putText(bgr, f"lim_viol={lim_viols} self_col={sc_cnt} guard={sim.collision_interventions}", (12, 52), cv2.FONT_HERSHEY_SIMPLEX, 0.52, (120, 255, 160), 1)
        writer.write(bgr)

    writer.release()
    assert q_ref0 is not None and q_fin is not None and last_res is not None
    heart_m = evaluate_heart_gesture_pose(sim.model, sim.data, ret, q_fin)
    r_sum = diag.summary()
    return {
        "name": name,
        "video_path": str(mp4_path),
        "frames": len(steps),
        "left_arm_disp_rad": round(float(np.linalg.norm(q_fin[3:10] - q_ref0[3:10])), 4),
        "right_arm_disp_rad": round(float(np.linalg.norm(q_fin[21:28] - q_ref0[21:28])), 4),
        "left_hand_disp_rad": round(float(np.linalg.norm(q_fin[10:21] - q_ref0[10:21])), 4),
        "right_hand_disp_rad": round(float(np.linalg.norm(q_fin[28:39] - q_ref0[28:39])), 4),
        "final_thumb_dist_m": round(float(heart_m["thumb_tip_distance_m"]), 4),
        "final_index_dist_m": round(float(heart_m["index_tip_distance_m"]), 4),
        "final_min_finger_dist_m": round(float(heart_m["min_interhand_finger_distance_m"]), 4),
        "executed_joint_limit_violations": lim_viols,
        "executed_self_collisions": sc_cnt,
        "collision_guard_interventions": int(sim.collision_interventions),
        "unintended_neutral_resets": resets,
        "ik_success_rate": round(r_sum.ik_success_rate, 4),
        "ik_failure_count": int(r_sum.ik_failure_count),
        "ik_failure_cause_counts": dict(r_sum.ik_failure_cause_counts),
    }


def main() -> None:
    sim = UnitreeG1Simulator(SCENE_XML, render_width=640, render_height=480)
    sim.warmup_renderer()
    results = []
    try:
        # 1. Left-hand-only movement
        s1 = [_make_obs(i / 30.0) for i in range(20)] + [
            _make_obs((20 + i) / 30.0, l_elbow=np.array([0.24, -0.32 - 0.14 * min(1.0, (i + 1) / 22.0), -0.26]), l_wrist=np.array([0.18, -0.26 - 0.24 * min(1.0, (i + 1) / 22.0), -0.44]), l_curl=0.15 + 0.65 * min(1.0, (i + 1) / 22.0))
            for i in range(40)
        ]
        results.append(_run_demo(sim, "01_left_hand_only", "01_left_hand_only.mp4", s1))

        # 2. Right-hand-only movement
        s2 = [_make_obs(i / 30.0) for i in range(20)] + [
            _make_obs((20 + i) / 30.0, r_elbow=np.array([-0.24, -0.32 - 0.14 * min(1.0, (i + 1) / 22.0), -0.26]), r_wrist=np.array([-0.18, -0.26 - 0.24 * min(1.0, (i + 1) / 22.0), -0.44]), r_curl=0.15 + 0.65 * min(1.0, (i + 1) / 22.0))
            for i in range(40)
        ]
        results.append(_run_demo(sim, "02_right_hand_only", "02_right_hand_only.mp4", s2))

        # 3. Both hands approaching
        s3 = [_make_obs(i / 30.0) for i in range(20)] + [
            _make_obs((20 + i) / 30.0, l_wrist=np.array([0.18 - 0.11 * min(1.0, (i + 1) / 25.0), -0.30, -0.42]), r_wrist=np.array([-0.18 + 0.11 * min(1.0, (i + 1) / 25.0), -0.30, -0.42]))
            for i in range(40)
        ]
        results.append(_run_demo(sim, "03_both_hands_approaching", "03_both_hands_approaching.mp4", s3))

        # 4. Heart formation (smooth elbow + wrist convergence with settled hold)
        s4 = [_make_obs(i / 30.0) for i in range(20)] + [
            _make_obs(
                (20 + i) / 30.0,
                l_elbow=np.array([0.24 - 0.02 * min(1.0, (i + 1) / 25.0), -0.24 - 0.04 * min(1.0, (i + 1) / 25.0), -0.18 - 0.04 * min(1.0, (i + 1) / 25.0)]),
                r_elbow=np.array([-0.24 + 0.02 * min(1.0, (i + 1) / 25.0), -0.24 - 0.04 * min(1.0, (i + 1) / 25.0), -0.18 - 0.04 * min(1.0, (i + 1) / 25.0)]),
                l_wrist=np.array([0.18 - 0.105 * min(1.0, (i + 1) / 25.0), -0.26 - 0.06 * min(1.0, (i + 1) / 25.0), -0.36 - 0.08 * min(1.0, (i + 1) / 25.0)]),
                r_wrist=np.array([-0.18 + 0.105 * min(1.0, (i + 1) / 25.0), -0.26 - 0.06 * min(1.0, (i + 1) / 25.0), -0.36 - 0.08 * min(1.0, (i + 1) / 25.0)]),
                l_curl=0.15 + 0.65 * min(1.0, (i + 1) / 25.0),
                r_curl=0.15 + 0.65 * min(1.0, (i + 1) / 25.0),
                heart_pose=(min(1.0, (i + 1) / 25.0) > 0.3),
            )
            for i in range(55)
        ]
        results.append(_run_demo(sim, "04_heart_formation", "04_heart_formation.mp4", s4))

        # 5. Heart release
        s5 = [
            _make_obs(
                i / 30.0,
                l_elbow=np.array([0.22, -0.28, -0.22]),
                r_elbow=np.array([-0.22, -0.28, -0.22]),
                l_wrist=np.array([0.075, -0.32, -0.44]),
                r_wrist=np.array([-0.075, -0.32, -0.44]),
                l_curl=0.80,
                r_curl=0.80,
                heart_pose=True,
            )
            for i in range(25)
        ] + [
            _make_obs(
                (25 + i) / 30.0,
                l_elbow=np.array([0.22 + 0.02 * min(1.0, (i + 1) / 22.0), -0.28 + 0.04 * min(1.0, (i + 1) / 22.0), -0.22 + 0.04 * min(1.0, (i + 1) / 22.0)]),
                r_elbow=np.array([-0.22 - 0.02 * min(1.0, (i + 1) / 22.0), -0.28 + 0.04 * min(1.0, (i + 1) / 22.0), -0.22 + 0.04 * min(1.0, (i + 1) / 22.0)]),
                l_wrist=np.array([0.075 + 0.125 * min(1.0, (i + 1) / 22.0), -0.26, -0.36]),
                r_wrist=np.array([-0.075 - 0.125 * min(1.0, (i + 1) / 22.0), -0.26, -0.36]),
                l_curl=0.80 - 0.65 * min(1.0, (i + 1) / 22.0),
                r_curl=0.80 - 0.65 * min(1.0, (i + 1) / 22.0),
            )
            for i in range(50)
        ]
        results.append(_run_demo(sim, "05_heart_release", "05_heart_release.mp4", s5, warmup_n=25))

        # 6. Hand crossing
        s6 = [_make_obs(i / 30.0) for i in range(20)] + [
            _make_obs((20 + i) / 30.0, l_wrist=np.array([0.18 - 0.28 * min(1.0, (i + 1) / 25.0), -0.28, -0.40]), r_wrist=np.array([-0.18 + 0.28 * min(1.0, (i + 1) / 25.0), -0.28, -0.34]))
            for i in range(45)
        ]
        results.append(_run_demo(sim, "06_hand_crossing", "06_hand_crossing.mp4", s6))

        # 7. Temporary hand occlusion + recovery
        s7 = []
        for i in range(70):
            occ = 20 <= i < 35
            s7.append(_make_obs(i / 30.0, l_wrist=np.array([0.10, -0.32, -0.40]), r_wrist=np.array([-0.10, -0.32, -0.40]), l_curl=0.65, r_curl=0.65, occlude_left=occ, l_vis=(0.25 if occ else 0.95)))
        results.append(_run_demo(sim, "07_temporary_hand_occlusion", "07_temporary_hand_occlusion.mp4", s7))
    finally:
        sim.close()

    REPORT_PATH.parent.mkdir(parents=True, exist_ok=True)
    REPORT_PATH.write_text(json.dumps({"demos": results}, indent=2), encoding="utf-8")
    print(f"Saved {len(results)} MuJoCo gesture demos and report -> {REPORT_PATH}")


if __name__ == "__main__":
    main()
