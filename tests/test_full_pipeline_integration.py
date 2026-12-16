"""Full End-to-End Pipeline Integration & Safety Verification Tests.

Verifies:
1. No legacy bypasses (`JointSafetyFilter` unused in `app.py`, `PoseHandTracker.process` uses `_HandIdentityTracker`,
   and `UnitreeG1Retargeter` propagates occlusion/ambiguity confidence to `AdaptiveTrajectoryGenerator`).
2. End-to-end hand tracking stress tests (overlap, complete occlusion, identity recovery, rapid motion)
   running through PoseHandTracker -> UnitreeG1Retargeter -> AdaptiveTrajectoryGenerator -> SafetySupervisor ->
   JointPDController -> UnitreeG1Simulator -> HandTrackingDiagnostics + RobotFeasibilityDiagnostics.
3. End-to-end robot feasibility & self-collision stress tests (unreachable arm, wrist limits, impossible fingers,
   singularities, hand-to-hand & torso collisions) into MuJoCo with zero silent limit or collision suppression.
4. SafetySupervisor intervention verification under NaN/Inf, out-of-limit targets, extreme step jumps, and actuator lag.
"""

from __future__ import annotations

import ast
from pathlib import Path
from types import SimpleNamespace

import numpy as np

from imitation.controller import JointPDController
from imitation.filters import OneEuroFilter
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
    _HandIdentityTracker,
    _SynchronousHandStabilizer,
)
from imitation.retargeting import UnitreeG1Retargeter
from imitation.robust_diagnostics import HandTrackingDiagnostics, RobotFeasibilityDiagnostics
from imitation.sim import UnitreeG1Simulator
from imitation.trajectory import AdaptiveTrajectoryGenerator


def _make_lm_list(coords: np.ndarray, *, vis: float = 0.95) -> list[SimpleNamespace]:
    return [
        SimpleNamespace(x=float(p[0]), y=float(p[1]), z=float(p[2]), visibility=vis, presence=vis)
        for p in coords
    ]


def _make_realistic_hand_3d(
    *,
    side: str = "left",
    curl: float = 0.15,
    palm_flip: bool = False,
    hyper_extend: bool = False,
    extreme_splay: bool = False,
    uncoupled_dip: bool = False,
) -> np.ndarray:
    pts = np.zeros((21, 3), dtype=np.float64)
    s = 1.0 if side == "left" else -1.0
    mcp_x = {"index": 0.035 * s, "middle": 0.012 * s, "ring": -0.012 * s, "pinky": -0.035 * s}
    chains = [
        ("index", INDEX_MCP, INDEX_PIP, INDEX_DIP, INDEX_TIP, 0.085),
        ("middle", MIDDLE_MCP, MIDDLE_PIP, MIDDLE_DIP, MIDDLE_TIP, 0.090),
        ("ring", RING_MCP, RING_PIP, RING_DIP, RING_TIP, 0.085),
        ("pinky", PINKY_MCP, PINKY_PIP, PINKY_DIP, PINKY_TIP, 0.075),
    ]
    splay_angles = {"index": 0.65 * s, "middle": 0.10 * s, "ring": -0.25 * s, "pinky": -0.75 * s}

    pts[THUMB_CMC] = np.array([0.030 * s, 0.025, 0.005])
    pts[THUMB_MCP] = np.array([0.048 * s, 0.048, 0.010])
    pts[THUMB_IP] = np.array([0.055 * s, 0.068, 0.015 + 0.02 * curl])
    pts[THUMB_TIP] = np.array([0.052 * s, 0.082 - 0.02 * curl, 0.022 + 0.03 * curl])

    bend_sign = -1.0 if hyper_extend else 1.0
    for name, mcp, pip, dip, tip, palm_l in chains:
        pts[mcp] = np.array([mcp_x[name], palm_l, 0.0])
        splay = splay_angles[name] if extreme_splay else 0.0
        dir_prox = np.array([np.sin(splay), np.cos(splay), 0.0], dtype=np.float64)
        if hyper_extend:
            a1 = 0.75
            pts[pip] = pts[mcp] + np.array([0.0, np.cos(a1), -s * np.sin(a1)]) * 0.035
            pts[dip] = pts[pip] + np.array([0.0, np.cos(a1 + 0.3), -s * np.sin(a1 + 0.3)]) * 0.025
            pts[tip] = pts[dip] + np.array([0.0, np.cos(a1 + 0.4), -s * np.sin(a1 + 0.4)]) * 0.020
        elif uncoupled_dip:
            pts[pip] = pts[mcp] + dir_prox * 0.035
            pts[dip] = pts[pip] + dir_prox * 0.025
            pts[tip] = pts[dip] + np.array([0.0, 0.020 * np.cos(1.2), 0.020 * s * np.sin(1.2)])
        else:
            a1 = curl * 1.15 * bend_sign
            a2 = curl * 1.35 * bend_sign
            pts[pip] = pts[mcp] + np.array([dir_prox[0] * 0.035, dir_prox[1] * 0.035 * np.cos(a1), 0.035 * s * np.sin(a1)])
            pts[dip] = pts[pip] + np.array([dir_prox[0] * 0.025, dir_prox[1] * 0.025 * np.cos(a2), 0.025 * s * np.sin(a2)])
            pts[tip] = pts[dip] + np.array([dir_prox[0] * 0.020, dir_prox[1] * 0.020 * np.cos(a2 + 0.2), 0.020 * s * np.sin(a2 + 0.2)])

    if palm_flip:
        pts[:, 0] = -pts[:, 0]
        pts[:, 2] = -pts[:, 2]
    return pts


def _make_hand_2d(wrist_xy: tuple[float, float], size: float = 0.08) -> np.ndarray:
    pts = np.zeros((21, 3), dtype=np.float64)
    wx, wy = wrist_xy
    pts[HAND_WRIST, :2] = [wx, wy]
    for k in range(1, 21):
        ang = (k / 20.0) * np.pi - 0.5 * np.pi
        rad = size * (0.35 + 0.65 * ((k % 4) / 3.0))
        pts[k, 0] = wx + rad * np.sin(ang)
        pts[k, 1] = wy - rad * np.cos(ang)
    return pts


def _make_pose_2d_3d(
    l_wrist_xy: tuple[float, float] = (0.30, 0.55),
    r_wrist_xy: tuple[float, float] = (0.70, 0.55),
    *,
    l_el_offset: list[float] | None = None,
    l_wr_offset: list[float] | None = None,
    r_el_offset: list[float] | None = None,
    r_wr_offset: list[float] | None = None,
    wrist_pitch_rad: float = 0.0,
    wrist_roll_rad: float = 0.0,
) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    pose_2d = np.full((33, 3), 0.5, dtype=np.float64)
    pose_2d[LEFT_SHOULDER, :2] = [0.38, 0.35]
    pose_2d[RIGHT_SHOULDER, :2] = [0.62, 0.35]
    pose_2d[LEFT_ELBOW, :2] = [0.34, 0.48]
    pose_2d[RIGHT_ELBOW, :2] = [0.66, 0.48]
    pose_2d[LEFT_WRIST, :2] = list(l_wrist_xy)
    pose_2d[RIGHT_WRIST, :2] = list(r_wrist_xy)

    pose_3d = np.zeros((33, 3), dtype=np.float64)
    pose_3d[LEFT_HIP] = [0.10, 0.0, 0.0]
    pose_3d[RIGHT_HIP] = [-0.10, 0.0, 0.0]
    pose_3d[LEFT_SHOULDER] = [0.18, -0.45, 0.0]
    pose_3d[RIGHT_SHOULDER] = [-0.18, -0.45, 0.0]

    l_el_off = np.array(l_el_offset if l_el_offset is not None else [0.05, 0.14, -0.22], dtype=np.float64)
    l_wr_off = np.array(l_wr_offset if l_wr_offset is not None else [0.0, -0.04, -0.24], dtype=np.float64)
    r_el_off = np.array(r_el_offset if r_el_offset is not None else [-0.05, 0.14, -0.22], dtype=np.float64)
    r_wr_off = np.array(r_wr_offset if r_wr_offset is not None else [0.0, -0.04, -0.24], dtype=np.float64)

    pose_3d[LEFT_ELBOW] = pose_3d[LEFT_SHOULDER] + l_el_off
    pose_3d[LEFT_WRIST] = pose_3d[LEFT_ELBOW] + l_wr_off
    pose_3d[RIGHT_ELBOW] = pose_3d[RIGHT_SHOULDER] + r_el_off
    pose_3d[RIGHT_WRIST] = pose_3d[RIGHT_ELBOW] + r_wr_off

    def _set_pose_hand(wr_i: int, el_i: int, idx_i: int, pnk_i: int, side_sign: float) -> None:
        fa = pose_3d[wr_i] - pose_3d[el_i]
        fa_u = fa / max(float(np.linalg.norm(fa)), 1e-6)
        up = np.array([0.0, -1.0, 0.0], dtype=np.float64)
        lat = np.cross(up, fa_u)
        lat = lat / max(float(np.linalg.norm(lat)), 1e-6)
        up_o = np.cross(fa_u, lat)
        h_fwd = np.cos(wrist_pitch_rad) * fa_u - np.sin(wrist_pitch_rad) * up_o
        h_lat = np.cos(wrist_roll_rad) * (side_sign * lat) + np.sin(wrist_roll_rad) * up_o
        pose_3d[idx_i] = pose_3d[wr_i] + 0.08 * h_fwd + 0.03 * h_lat
        pose_3d[pnk_i] = pose_3d[wr_i] + 0.08 * h_fwd - 0.03 * h_lat

    _set_pose_hand(LEFT_WRIST, LEFT_ELBOW, LEFT_INDEX, LEFT_PINKY, 1.0)
    _set_pose_hand(RIGHT_WRIST, RIGHT_ELBOW, RIGHT_INDEX, RIGHT_PINKY, -1.0)

    vis = np.full(33, 0.95, dtype=np.float64)
    return pose_2d, pose_3d, vis


def _make_stub_tracker(pose_results: list[object], hand_results: list[object], hand_stride: int = 1) -> PoseHandTracker:
    tracker = PoseHandTracker.__new__(PoseHandTracker)
    tracker.visibility_threshold = 0.50
    tracker.enable_hands = True
    tracker.hand_stride = hand_stride
    tracker.inference_width = 256
    tracker.hand_inference_width = 384
    tracker._last_timestamp_ms = -1
    tracker._last_t_sec = None
    tracker._frame_count = 0
    tracker._hand_executor = None
    tracker._async_hand_worker = None
    tracker._left_stabilizer = _SynchronousHandStabilizer("left")
    tracker._right_stabilizer = _SynchronousHandStabilizer("right")
    tracker._identity_tracker = _HandIdentityTracker()
    tracker._pose_3d_filter = OneEuroFilter(min_cutoff=1.0, beta=0.35, d_cutoff=1.2)
    tracker._pose_2d_filter = OneEuroFilter(min_cutoff=1.3, beta=0.35, d_cutoff=1.2)
    tracker._last_valid_3d = None
    tracker._pose_uncertainty_m = np.full(33, 0.02, dtype=np.float64)
    tracker._bone_len_ema = {}

    p_iter = iter(pose_results)
    h_iter = iter(hand_results)

    class _StubPose:
        def detect_for_video(self, img: object, ts_ms: int) -> object:
            return next(p_iter)

        def close(self) -> None:
            pass

    class _StubHand:
        def detect_for_video(self, img: object, ts_ms: int) -> object:
            return next(h_iter)

        def close(self) -> None:
            pass

    tracker._pose_landmarker = _StubPose()
    tracker._hand_landmarker = _StubHand()
    return tracker


def _make_pose_res(pose_2d: np.ndarray, pose_3d: np.ndarray, vis: np.ndarray) -> SimpleNamespace:
    lm2 = [
        SimpleNamespace(x=float(p[0]), y=float(p[1]), z=float(p[2]), visibility=float(v), presence=float(v))
        for p, v in zip(pose_2d, vis)
    ]
    lm3 = [
        SimpleNamespace(x=float(p[0]), y=float(p[1]), z=float(p[2]), visibility=float(v), presence=float(v))
        for p, v in zip(pose_3d, vis)
    ]
    return SimpleNamespace(pose_landmarks=[lm2], pose_world_landmarks=[lm3])


def _make_hand_res(entries: list[tuple[np.ndarray, np.ndarray, str, float]]) -> SimpleNamespace:
    return SimpleNamespace(
        hand_landmarks=[_make_lm_list(p2) for p2, _, _, _ in entries],
        hand_world_landmarks=[_make_lm_list(p3) for _, p3, _, _ in entries],
        handedness=[[SimpleNamespace(category_name=lbl, score=sc)] for _, _, lbl, sc in entries],
    )


PROJECT_ROOT = Path(__file__).resolve().parents[1]
SCENE_XML = PROJECT_ROOT / "assets" / "unitree_g1" / "scene_with_revo_hands.xml"


def _run_closed_loop_step(
    obs: PerceptionResult,
    retargeter: UnitreeG1Retargeter,
    traj_gen: AdaptiveTrajectoryGenerator,
    controller: JointPDController,
    sim: UnitreeG1Simulator,
    frame_idx: int,
):
    retarget_res = retargeter.retarget(obs)
    q_desired = retarget_res.q_controlled
    if frame_idx == 0:
        traj_gen.reset(q_desired, initial_t=obs.timestamp)
        controller.reset(q_desired, initial_t=obs.timestamp)
        sim.apply_controlled_joints(retargeter.qpos_indices, q_desired)

    q_sim, q_dot_sim = sim.get_controlled_state(retargeter.qpos_indices)
    traj_res = traj_gen.step(
        q_desired,
        timestamp=obs.timestamp,
        confidence=retarget_res.joint_confidence,
        q_actual=q_sim,
        v_actual=q_dot_sim,
        ik_error_m=retarget_res.ik_position_error_m,
        occlusion_warning=obs.occlusion_warning,
    )
    ctrl_res = controller.step(
        traj_res.q_ref,
        timestamp=obs.timestamp,
        v_commanded=traj_res.v_ref,
        q_measured=q_sim,
        q_dot_measured=q_dot_sim,
        q_raw_ik=q_desired,
    )
    force_tel = sim.apply_controlled_joints(
        retargeter.qpos_indices,
        ctrl_res.q_actual,
        q_dot_values=ctrl_res.q_dot_actual,
        ctrl_targets=ctrl_res.q_ctrl_target,
        lower_body_qpos_indices=retargeter.lower_body_qpos_indices,
        lower_body_q_values=retarget_res.q_lower_body,
        pelvis_z_offset=retarget_res.pelvis_z_offset,
        pelvis_xy_offset=retarget_res.pelvis_xy_offset,
        left_grip_ratio=retarget_res.left_grip_ratio,
        right_grip_ratio=retarget_res.right_grip_ratio,
    )
    return retarget_res, traj_res, ctrl_res, force_tel


def test_1_no_legacy_bypass_and_confidence_propagation() -> None:
    """Audit that app.py has zero JointSafetyFilter bypasses, PoseHandTracker uses _HandIdentityTracker,
    and UnitreeG1Retargeter degrades hand confidence on occlusion/ambiguity."""
    app_src = (PROJECT_ROOT / "src" / "imitation" / "app.py").read_text(encoding="utf-8")
    tree = ast.parse(app_src)
    imported_names: set[str] = set()
    used_names: set[str] = set()
    for node in ast.walk(tree):
        if isinstance(node, ast.ImportFrom):
            for alias in node.names:
                imported_names.add(alias.name)
        elif isinstance(node, ast.Name):
            used_names.add(node.id)
    assert "JointSafetyFilter" not in imported_names
    assert "JointSafetyFilter" not in used_names
    assert "HandTrackingDiagnostics" in imported_names
    assert "RobotFeasibilityDiagnostics" in imported_names

    # Verify PoseHandTracker uses _HandIdentityTracker rather than stateless _resolve_hand_side
    perc_src = (PROJECT_ROOT / "src" / "imitation" / "perception.py").read_text(encoding="utf-8")
    process_src = perc_src.split("def process(", 1)[1]
    assert "_resolve_hand_side(" not in process_src
    assert "identity_tracker.assign(" in process_src

    # Verify retargeter propagates low confidence during occlusion/ambiguity
    sim = UnitreeG1Simulator(SCENE_XML, render_width=160, render_height=120)
    ret = UnitreeG1Retargeter(sim.model, ik_iterations=10, mirror_robot=True)
    _, p3, vis = _make_pose_2d_3d()
    clean_lh = HandObservation("left", _make_hand_2d((0.35, 0.55)), _make_realistic_hand_3d(side="left"), 0.95, timestamp=0.1)
    occl_lh = HandObservation(
        "left",
        _make_hand_2d((0.48, 0.55)),
        _make_realistic_hand_3d(side="left"),
        0.75,
        timestamp=0.2,
        is_occluded=True,
        landmark_confidence=np.full(21, 0.45),
        identity_confidence=0.60,
    )
    ambig_obs = PerceptionResult(True, np.full((33, 3), 0.5), p3, vis, clean_lh, None, False, timestamp=0.3, tracking_valid=True, hand_identity_ambiguous=True)
    res_clean = ret.retarget(PerceptionResult(True, np.full((33, 3), 0.5), p3, vis, clean_lh, None, False, timestamp=0.1, tracking_valid=True))
    res_occl = ret.retarget(PerceptionResult(True, np.full((33, 3), 0.5), p3, vis, occl_lh, None, False, timestamp=0.2, tracking_valid=True))
    res_ambig = ret.retarget(ambig_obs)
    sim.close()

    # Left hand joints are indices 10:21 in CONTROLLED_JOINTS
    # Temporary occlusion holds safely with degraded confidence (~0.44, above 0.35 neutral_relax trigger);
    # ambiguous identity drops immediately into temporary hold without trusting noisy measurements.
    assert float(np.mean(res_clean.joint_confidence[10:21])) > 0.85
    assert 0.35 < float(np.mean(res_occl.joint_confidence[10:21])) < 0.60
    assert float(np.mean(res_ambig.joint_confidence[10:21])) < 0.50


def test_2_end_to_end_hand_stress_into_mujoco() -> None:
    """Runs overlap, complete occlusion, identity recovery, and rapid hand motion through the full MuJoCo pipeline."""
    lh_open = _make_realistic_hand_3d(side="left", curl=0.10)
    lh_closed = _make_realistic_hand_3d(side="left", curl=0.85)
    lh_flipped = _make_realistic_hand_3d(side="left", curl=0.25, palm_flip=True)
    rh_open = _make_realistic_hand_3d(side="right", curl=0.15)
    rh_closed = _make_realistic_hand_3d(side="right", curl=0.80)

    pose_results = []
    hand_results = []
    # 24 frames: approach (0-4) -> overlap w/ label flip & palm flip (5-8) -> complete occlusion (9-11) ->
    # separation/recovery (12-16) -> rapid hand wave/grasp oscillation (17-23)
    for i in range(24):
        if i < 5:
            lx, rx = 0.28 + 0.04 * i, 0.72 - 0.04 * i
            entries = [(_make_hand_2d((lx, 0.55)), lh_open, "Right", 0.92), (_make_hand_2d((rx, 0.55)), rh_open, "Left", 0.92)]
        elif i < 9:
            lx, rx = 0.47, 0.53
            entries = [(_make_hand_2d((lx, 0.55)), lh_flipped, "Left", 0.72), (_make_hand_2d((rx, 0.55)), rh_open, "Right", 0.72)]
        elif i < 12:
            lx, rx = 0.50, 0.50
            entries = []
        elif i < 17:
            frac = (i - 12) / 4.0
            lx, rx = 0.42 - 0.12 * frac, 0.58 + 0.12 * frac
            entries = [(_make_hand_2d((lx, 0.55)), lh_closed, "Right", 0.93), (_make_hand_2d((rx, 0.55)), rh_closed, "Left", 0.93)]
        else:
            # Rapid hand motion + alternating open/close
            lx = 0.25 + 0.12 * np.sin((i - 17) * 1.1)
            rx = 0.75 - 0.12 * np.sin((i - 17) * 1.1)
            lh_cur = lh_open if (i % 2 == 0) else lh_closed
            rh_cur = rh_closed if (i % 2 == 0) else rh_open
            entries = [(_make_hand_2d((lx, 0.50)), lh_cur, "Right", 0.91), (_make_hand_2d((rx, 0.50)), rh_cur, "Left", 0.91)]
        p2, p3, vis = _make_pose_2d_3d((lx, 0.55), (rx, 0.55))
        pose_results.append(_make_pose_res(p2, p3, vis))
        hand_results.append(_make_hand_res(entries))

    tracker = _make_stub_tracker(pose_results, hand_results, hand_stride=1)
    sim = UnitreeG1Simulator(SCENE_XML, render_width=160, render_height=120)
    ret = UnitreeG1Retargeter(sim.model, ik_iterations=12, mirror_robot=True)
    init_q = ret.neutral_controlled_q()
    traj = AdaptiveTrajectoryGenerator(ret.joint_names, ret.lower_limits, ret.upper_limits, neutral_q=init_q)
    ctrl = JointPDController(ret.joint_names, ret.lower_limits, ret.upper_limits)
    hand_diag = HandTrackingDiagnostics()
    feas_diag = RobotFeasibilityDiagnostics()

    frame = np.zeros((240, 320, 3), dtype=np.uint8)
    actual_swaps = 0
    q_actual_hist = []

    for i in range(24):
        obs = tracker.process(frame, timestamp_ms=100 + i * 33, mirrored=True)
        hand_diag.update(obs)
        if obs.left_hand is not None and obs.right_hand is not None:
            if obs.left_hand.landmarks_2d[HAND_WRIST, 0] > obs.right_hand.landmarks_2d[HAND_WRIST, 0]:
                actual_swaps += 1
        ret_res, traj_res, ctrl_res, force_tel = _run_closed_loop_step(obs, ret, traj, ctrl, sim, i)
        feas_diag.update(ret_res)
        assert np.all(np.isfinite(ctrl_res.q_actual))
        assert np.all(ctrl_res.q_actual >= ret.lower_limits - 1e-6)
        assert np.all(ctrl_res.q_actual <= ret.upper_limits + 1e-6)
        assert force_tel.self_collision_count == 0
        q_actual_hist.append(ctrl_res.q_actual.copy())

    tracker.close()
    sim.close()

    h_sum = hand_diag.summary()
    assert actual_swaps == 0
    assert h_sum.palm_orientation_discontinuities == 0
    assert h_sum.finger_angle_discontinuities == 0
    assert h_sum.occlusion_recovery_events >= 1
    # Bounded step deltas across entire MuJoCo output trajectory
    q_arr = np.stack(q_actual_hist, axis=0)
    assert np.all(np.abs(np.diff(q_arr, axis=0)) <= traj.supervisor.max_velocities * 0.035 + 0.02)


def test_3_end_to_end_feasibility_and_collision_stress_into_mujoco() -> None:
    """Runs unreachable arm, extreme wrist, impossible fingers, singularities, and self-collisions through MuJoCo."""
    sim = UnitreeG1Simulator(SCENE_XML, render_width=160, render_height=120)
    ret = UnitreeG1Retargeter(sim.model, ik_iterations=14, mirror_robot=True)
    init_q = ret.neutral_controlled_q()
    traj = AdaptiveTrajectoryGenerator(ret.joint_names, ret.lower_limits, ret.upper_limits, neutral_q=init_q)
    ctrl = JointPDController(ret.joint_names, ret.lower_limits, ret.upper_limits)
    feas_diag = RobotFeasibilityDiagnostics()

    scenarios = [
        ("reachable", {}, None),
        ("arm_overreach", {"l_el_offset": [-0.15, 0.02, 0.35], "l_wr_offset": [-0.25, 0.02, 0.55]}, None),
        ("hand_to_hand_collision", {"l_el_offset": [-0.05, 0.12, -0.20], "l_wr_offset": [-0.13, -0.02, -0.15],
                                    "r_el_offset": [0.05, 0.12, -0.20], "r_wr_offset": [0.13, -0.02, -0.15]}, None),
        ("torso_collision", {"l_el_offset": [0.0, 0.02, -0.20], "l_wr_offset": [-0.18, -0.05, -0.02]}, None),
        ("extreme_wrist", {"wrist_pitch_rad": 2.35, "wrist_roll_rad": 2.40}, None),
        ("impossible_finger_splay", {}, _make_realistic_hand_3d(side="left", extreme_splay=True)),
        ("impossible_finger_hyperext", {}, _make_realistic_hand_3d(side="left", hyper_extend=True)),
        ("impossible_finger_uncoupled_dip", {}, _make_realistic_hand_3d(side="left", uncoupled_dip=True)),
        ("singularity_straight_arm", {"l_el_offset": [0.0, 0.20, -0.05], "l_wr_offset": [0.0, 0.20, -0.05]}, None),
        ("recovery_reachable", {}, _make_realistic_hand_3d(side="left", curl=0.25)),
    ]

    for i, (name, pose_kw, lh_pts) in enumerate(scenarios):
        t = 0.033 * (i + 1)
        _, p3, vis = _make_pose_2d_3d(**pose_kw)
        lh = HandObservation("left", _make_hand_2d((0.35, 0.55)), lh_pts, 0.95, timestamp=t) if lh_pts is not None else None
        obs = PerceptionResult(True, np.full((33, 3), 0.5), p3, vis, lh, None, False, timestamp=t, tracking_valid=True)
        ret_res, traj_res, ctrl_res, force_tel = _run_closed_loop_step(obs, ret, traj, ctrl, sim, i)
        feas_diag.update(ret_res)

        assert np.all(np.isfinite(ctrl_res.q_actual))
        assert np.all(ctrl_res.q_actual >= ret.lower_limits - 1e-6), f"Limit violation in {name}"
        assert np.all(ctrl_res.q_actual <= ret.upper_limits + 1e-6), f"Limit violation in {name}"
        assert force_tel.self_collision_count == 0, f"Unhandled MuJoCo self-collision in {name}"
        if name != "reachable" and name != "recovery_reachable":
            assert ret_res.feasibility is not None and ret_res.feasibility.pose_achievable is False

    sim.close()
    f_sum = feas_diag.summary()
    assert f_sum.unreachable_target_frames >= 1
    assert f_sum.joint_limit_violation_frames >= 2
    assert f_sum.self_collision_events >= 2
    assert f_sum.hand_to_hand_collision_avoidance_events >= 1
    assert f_sum.torso_collision_avoidance_events >= 1
    assert f_sum.singularity_events >= 1
    assert f_sum.mean_retargeting_adaptation_error_rad > 0.1


def test_4_safety_supervisor_hard_interventions() -> None:
    """Directly tests SafetySupervisor enforcement under NaN/Inf, out-of-limit, step jumps, and actuator lag."""
    sim = UnitreeG1Simulator(SCENE_XML, render_width=160, render_height=120)
    ret = UnitreeG1Retargeter(sim.model, ik_iterations=8, mirror_robot=True)
    init_q = ret.neutral_controlled_q()
    traj = AdaptiveTrajectoryGenerator(ret.joint_names, ret.lower_limits, ret.upper_limits, neutral_q=init_q)
    sim.close()

    # Step 0 init
    r0 = traj.step(init_q, timestamp=0.0)
    assert not r0.rejected_target_event

    # 1. NaN/Inf injection -> rejected & sanitized
    q_nan = init_q.copy()
    q_nan[3] = np.nan
    q_nan[7] = np.inf
    r_nan = traj.step(q_nan, timestamp=0.033)
    assert r_nan.rejected_target_event is True
    assert np.all(np.isfinite(r_nan.q_ref))

    # 2. Out-of-limit target -> explicitly reported in clipped_joint_names and clamped within safe bounds
    q_out = init_q.copy()
    q_out[3] = ret.upper_limits[3] + 1.5
    q_out[4] = ret.lower_limits[4] - 1.5
    r_out = traj.step(q_out, timestamp=0.066)
    assert "left_shoulder_pitch_joint" in r_out.clipped_joint_names
    assert "left_shoulder_roll_joint" in r_out.clipped_joint_names
    assert np.all(r_out.q_ref <= traj.supervisor.safe_upper + 1e-6)
    assert np.all(r_out.q_ref >= traj.supervisor.safe_lower - 1e-6)

    # 3. Extreme instantaneous step jump + low confidence -> rejected & velocity/acceleration/jerk limited
    q_jump = init_q.copy()
    q_jump[3] = ret.lower_limits[3] + 0.05
    r_jump = traj.step(q_jump, timestamp=0.099, confidence=np.full(len(ret.joint_names), 0.25))
    assert r_jump.rejected_target_event is True
    assert np.all(np.abs(r_jump.v_ref) <= traj.supervisor.max_velocities + 1e-6)
    assert np.all(np.abs(r_jump.a_ref) <= traj.supervisor.max_accelerations + 1e-6)
    assert np.all(np.abs(r_jump.j_ref) <= traj.supervisor.max_jerks + 1e-6)

    # 4. Feedback anti-windup leash when actuator lags behind
    r_leash = traj.step(init_q + 0.4, timestamp=0.132, q_actual=init_q.copy())
    assert np.all(np.abs(r_leash.q_ref - init_q) <= traj.supervisor.max_tracking_leash_rad + 1e-6)
