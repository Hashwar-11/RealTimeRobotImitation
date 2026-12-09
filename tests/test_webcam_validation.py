"""Tests for the Real-World Webcam Validation System (`imitation.webcam_validation`)."""

from __future__ import annotations

import json
from pathlib import Path

import numpy as np
import pytest

from imitation.dataset import EpisodeValidator
from imitation.imitation_learning import BehavioralCloningPolicy
from imitation.perception import HandObservation, PerceptionResult
from imitation.retargeting import UnitreeG1Retargeter
from imitation.sim import UnitreeG1Simulator
from imitation.temporal_bc import TemporalConvNetBCPolicy
from imitation.webcam_validation import (
    POLICY_BC_V1,
    POLICY_NON_LEARNING_IK,
    POLICY_TEMPORAL_BC_V2,
    WEBCAM_VALIDATION_SCENARIOS,
    EnvironmentConditions,
    WebcamValidationRecorder,
    collect_hardware_software_info,
    discover_validation_sessions,
    format_webcam_validation_report_markdown,
    load_training_episode_ids,
    run_webcam_validation_suite,
)


PROJECT_ROOT = Path(__file__).resolve().parents[1]
SCENE_XML = PROJECT_ROOT / "assets" / "unitree_g1" / "scene_with_revo_hands.xml"
BC_V1_CKPT = PROJECT_ROOT / "outputs" / "bc_v1_multiep_policy.npz"
BC_V2_CKPT = PROJECT_ROOT / "outputs" / "bc_v2_temporal_policy.npz"
HELDOUT_WEBCAM_NPZ = PROJECT_ROOT / "outputs" / "trajectory_20261128_230756.npz"
HELDOUT_TEST_EP_0 = PROJECT_ROOT / "outputs" / "demo_dataset_curated" / "episodes" / "ep_human_bout_180138_00_f0000_0102.npz"
TRAIN_EP_NPZ = PROJECT_ROOT / "outputs" / "demo_dataset_curated" / "episodes" / "ep_20261128_131346_dfd312.npz"


def _make_dummy_obs(t: float, *, occluded: bool = False) -> PerceptionResult:
    pose_3d = np.zeros((33, 3), dtype=np.float64)
    pose_3d[11] = np.array([-0.18, 0.0, 0.35])
    pose_3d[12] = np.array([0.18, 0.0, 0.35])
    pose_3d[13] = np.array([-0.25, 0.15, 0.15])
    pose_3d[14] = np.array([0.25, 0.15, 0.15])
    pose_3d[15] = np.array([-0.22, 0.35, 0.20])
    pose_3d[16] = np.array([0.22, 0.35, 0.20])
    pose_3d[23] = np.array([-0.10, 0.0, 0.0])
    pose_3d[24] = np.array([0.10, 0.0, 0.0])
    pose_vis = np.full(33, 0.15 if occluded else 0.95, dtype=np.float64)
    lh_pts = np.zeros((21, 3), dtype=np.float64)
    for k in range(1, 21):
        lh_pts[k] = np.array([0.01 * k, 0.02 * (k % 5), 0.005 * k])
    lh = None if occluded else HandObservation(
        handedness="left",
        landmarks_2d=np.zeros((21, 3), dtype=np.float64),
        landmarks_3d=lh_pts,
        score=0.92,
        timestamp=t,
        tracking_valid=True,
    )
    return PerceptionResult(
        pose_detected=not occluded,
        pose_2d=np.zeros((33, 3), dtype=np.float64),
        pose_3d=None if occluded else pose_3d,
        pose_visibility=pose_vis,
        pose_confidence=pose_vis.copy(),
        left_hand=lh,
        right_hand=None,
        occlusion_warning=occluded,
        timestamp=t,
        tracking_valid=not occluded,
    )


def test_scenarios_and_hardware_info_present() -> None:
    assert set(WEBCAM_VALIDATION_SCENARIOS.keys()) == {
        "A_stationary_hand",
        "B_dynamic_movement",
        "C_tracking_loss",
        "D_environmental_robustness",
    }
    assert WEBCAM_VALIDATION_SCENARIOS["A_stationary_hand"].recommended_duration_s == 30.0
    hw = collect_hardware_software_info()
    assert "python_version" in hw
    assert "mujoco_version" in hw
    assert "opencv_version" in hw


def test_recorder_preserves_schema_v2_and_logs_incomplete_trial(tmp_path: Path) -> None:
    sim = UnitreeG1Simulator(SCENE_XML, render_width=160, render_height=120)
    ret = UnitreeG1Retargeter(sim.model, ik_iterations=6, mirror_robot=True)
    joint_names = list(ret.joint_names)
    n_j = len(joint_names)
    q0 = ret.neutral_controlled_q()
    lower = ret.lower_limits.copy()
    upper = ret.upper_limits.copy()
    sim.close()

    rec = WebcamValidationRecorder(
        session_dir=tmp_path / "sess_incomplete",
        session_id="wv_A_stationary_hand_test_01",
        scenario_id="A_stationary_hand",
        sub_scenario="neutral_open_palm_30s",
        joint_names=joint_names,
        environment=EnvironmentConditions(camera_source="test_unit", lighting="indoor"),
        target_duration_s=30.0,
    )

    for i in range(12):
        t = i * 0.033
        obs = _make_dummy_obs(t, occluded=(i == 6))
        zeros_j = np.zeros(n_j, dtype=np.float64)
        rec.append_frame(
            raw_frame_bgr=np.zeros((64, 64, 3), dtype=np.uint8),
            timestamp=t,
            frame_capture_timestamp=t,
            frame_index=i,
            control_timestamp=t + 0.005,
            obs=obs,
            q_ik_target=q0,
            q_bc_v2_pred=q0,
            q_ref=q0,
            v_ref=zeros_j,
            a_ref=zeros_j,
            j_ref=zeros_j,
            q_ctrl_cmd=q0,
            applied_torques_nm=zeros_j,
            q_actual=q0,
            q_dot_actual=zeros_j,
            tracking_error_rad=zeros_j,
            joint_confidence=np.ones(n_j, dtype=np.float64),
            ik_error_m=0.01,
            ik_orientation_error_rad=0.02,
            replan_event=False,
            rejected_target_event=False,
            limit_clipped_count=0,
            velocity_limited=False,
            acceleration_limited=False,
            jerk_limited=False,
            degradation_mode="nominal",
            controller_saturation_ratio=0.0,
            left_grip_ratio=0.2,
            right_grip_ratio=0.2,
            left_finger_forces_n=np.zeros(5, dtype=np.float64),
            right_finger_forces_n=np.zeros(5, dtype=np.float64),
            left_sim_contact_n=0.0,
            right_sim_contact_n=0.0,
            capture_ms=2.0,
            perception_ms=15.0,
            retarget_ms=1.5,
            policy_ms=0.8,
            control_ms=0.4,
            sim_render_ms=1.2,
            end_to_end_ms=20.9,
        )

    meta = rec.finalize(lower_limits=lower, upper_limits=upper)
    # 12 frames (~0.36s) < 80% of 30s -> must be recorded as incomplete, never silently discarded
    assert meta.trial_status == "incomplete"
    assert meta.episode_valid is True
    assert Path(meta.episode_npz_path).exists()
    assert Path(meta.telemetry_npz_path).exists()
    assert (tmp_path / "sess_incomplete" / "session_meta.json").exists()

    val_rep = EpisodeValidator().validate(Path(meta.episode_npz_path))
    assert val_rep.is_valid is True
    assert val_rep.schema_version == "2.0"

    tel = np.load(meta.telemetry_npz_path, allow_pickle=False)
    for required_key in ("q_ik_target", "q_bc_v2_pred", "q_ref", "q_actual", "end_to_end_ms", "left_hand_detected", "occlusion_flag"):
        assert required_key in tel.files
    assert len(tel["end_to_end_ms"]) == 12

    discovered = discover_validation_sessions(sessions_root=tmp_path)
    assert len(discovered) == 1
    assert discovered[0].session_id == meta.session_id


def test_training_leakage_is_detected_and_excluded(tmp_path: Path) -> None:
    if not TRAIN_EP_NPZ.exists():
        pytest.skip("Curated training episode not available.")
    train_ids = load_training_episode_ids(PROJECT_ROOT)
    assert "ep_20261128_131346_dfd312" in train_ids

    paths_to_check = [TRAIN_EP_NPZ]
    if HELDOUT_TEST_EP_0.exists():
        # `ep_human_bout_180138_00_f0000_0102` is a contiguous slice of `trajectory_20261126_180138.npz`,
        # which also provides 7 training episodes -> MUST be caught as same-session leakage!
        paths_to_check.append(HELDOUT_TEST_EP_0)

    rep = run_webcam_validation_suite(
        scene_xml_path=SCENE_XML,
        project_root=PROJECT_ROOT,
        extra_episode_paths=paths_to_check,
        bc_v1_checkpoint_path=BC_V1_CKPT if BC_V1_CKPT.exists() else None,
        bc_v2_checkpoint_path=BC_V2_CKPT if BC_V2_CKPT.exists() else None,
        allow_training_episodes=False,
    )
    assert rep.leakage_detected is True
    assert len(rep.per_session_results) == 0
    assert len(rep.leakage_details) == len(paths_to_check)
    assert all(f["trial_status"] == "excluded_training_leakage" for f in rep.failed_or_incomplete_trials)


def test_heldout_real_webcam_policy_comparison_and_artifacts(tmp_path: Path) -> None:
    if not HELDOUT_WEBCAM_NPZ.exists() or not BC_V1_CKPT.exists() or not BC_V2_CKPT.exists():
        pytest.skip("Held-out real webcam episode or BC checkpoints not available.")

    # Extract a short 60-frame slice of the genuinely unseen real webcam recording (`trajectory_20261128_230756.npz`)
    # into tmp_path so the test verifies genuine unseen 3D-hand replay quickly without touching repo data.
    raw_d = dict(np.load(HELDOUT_WEBCAM_NPZ, allow_pickle=False))
    n_slice = min(60, len(raw_d["timestamps"]))
    sliced_d = {}
    for k, v in raw_d.items():
        if v.ndim >= 1 and len(v) == len(raw_d["timestamps"]):
            sliced_d[k] = v[:n_slice]
        else:
            sliced_d[k] = v
    sliced_d["episode_id"] = np.array("ep_unseen_webcam_slice_test")
    unseen_ep_path = tmp_path / "ep_unseen_webcam_slice_test.npz"
    np.savez_compressed(unseen_ep_path, **sliced_d)

    out_json = tmp_path / "val_report.json"
    out_md = tmp_path / "val_report.md"
    out_png = tmp_path / "val_dashboard.png"

    rep = run_webcam_validation_suite(
        scene_xml_path=SCENE_XML,
        project_root=PROJECT_ROOT,
        extra_episode_paths=[unseen_ep_path],
        bc_v1_checkpoint_path=BC_V1_CKPT,
        bc_v2_checkpoint_path=BC_V2_CKPT,
        output_json=out_json,
        output_md=out_md,
        output_plot_png=out_png,
    )

    assert rep.leakage_detected is False
    assert rep.observation_hash_parity_verified is True
    assert len(rep.per_session_results) == 3
    pols = {m.policy_name for m in rep.per_session_results}
    assert pols == {POLICY_NON_LEARNING_IK, POLICY_BC_V1, POLICY_TEMPORAL_BC_V2}

    hashes = {m.observation_hash_sha256 for m in rep.per_session_results}
    assert len(hashes) == 1

    assert out_json.exists()
    assert out_md.exists()
    assert out_png.exists() and out_png.stat().st_size > 10000

    parsed = json.loads(out_json.read_text(encoding="utf-8"))
    assert parsed["observation_hash_parity_verified"] is True
    md_text = format_webcam_validation_report_markdown(rep)
    assert "Temporal BC v2 vs. BC v1 and Non-Learning IK" in md_text
    assert "Hardware & Software Configuration" in md_text
