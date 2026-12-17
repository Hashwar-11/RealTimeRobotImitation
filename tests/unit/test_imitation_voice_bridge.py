"""Unit tests for the opt-in live voice command bridge inside `imitation.app`."""

from __future__ import annotations

from pathlib import Path
import time

import numpy as np

from imitation.app import build_arg_parser
from imitation.retargeting import UnitreeG1Retargeter
from imitation.sim import UnitreeG1Simulator
from imitation.voice_bridge import BackgroundVoiceListener, VoiceCommandOverrideController
from voice import (
    BufferAudioInput,
    CallableSpeechRecognizer,
    EnergySpectralVAD,
    TranscriptionResult,
    VoiceConfig,
)

PROJECT_ROOT = Path(__file__).resolve().parents[2]


def _make_controller() -> tuple[VoiceCommandOverrideController, dict[str, int]]:
    sim = UnitreeG1Simulator(PROJECT_ROOT / "assets" / "unitree_g1" / "scene_with_revo_hands.xml")
    try:
        ret = UnitreeG1Retargeter(sim.model)
        ctrl = VoiceCommandOverrideController(
            joint_names=ret.joint_names,
            neutral_q=ret.neutral_controlled_q(),
            lower_limits=ret.lower_limits,
            upper_limits=ret.upper_limits,
            min_transcription_confidence=0.60,
            min_parse_confidence=0.60,
        )
        idx_map = {n: i for i, n in enumerate(ret.joint_names)}
        return ctrl, idx_map
    finally:
        sim.close()


def _speech_wave(duration_s: float, *, sr: int = 16000, amp: float = 0.16) -> np.ndarray:
    n = int(round(duration_s * sr))
    t = np.arange(n, dtype=np.float32) / float(sr)
    env = 0.70 + 0.30 * np.sin(2.0 * np.pi * 4.2 * t)
    return (amp * env * (0.60 * np.sin(2.0 * np.pi * 190.0 * t) + 0.40 * np.sin(2.0 * np.pi * 540.0 * t))).astype(
        np.float32
    )


def test_1_wave_right_hand_overrides_and_returns_to_mimic() -> None:
    ctrl, idx = _make_controller()
    q_mimic = ctrl.neutral_q.copy()
    q_curr = ctrl.neutral_q.copy()

    res = ctrl.submit_transcription(TranscriptionResult("Wave your right hand.", 0.92, "en"), now_s=10.0)
    assert res["accepted"] is True
    assert res["outcome"] == "EXECUTING:wave:right"

    # Mid-wave (t=11.5s): right shoulder elevated, right hand open, active=True
    q_mid, active, l_grip, r_grip = ctrl.apply_override(q_mimic, q_curr, now_s=11.5)
    assert active is True
    assert l_grip is None and r_grip == 0.0
    assert q_mid[idx["right_shoulder_pitch_joint"]] < -0.9

    # After wave finishes (t=14.0s): returns cleanly to live q_mimic
    q_mimic_new = ctrl.neutral_q.copy()
    q_mimic_new[idx["left_elbow_joint"]] = 0.42
    q_done, active_done, l2, r2 = ctrl.apply_override(q_mimic_new, q_mid, now_s=14.0)
    assert active_done is False
    assert l2 is None and r2 is None
    assert np.allclose(q_done, q_mimic_new)


def test_2_raise_left_hand_anatomical_mapping() -> None:
    ctrl, idx = _make_controller()
    q_mimic = ctrl.neutral_q.copy()

    res = ctrl.submit_transcription(TranscriptionResult("Raise your left hand.", 0.88, "en"), now_s=5.0)
    assert res["accepted"] is True
    assert res["outcome"] == "EXECUTING:raise_hand:left"

    q_hold, active, l_grip, r_grip = ctrl.apply_override(q_mimic, q_mimic, now_s=6.5)
    assert active is True
    assert l_grip == 0.0 and r_grip is None
    assert q_hold[idx["left_shoulder_pitch_joint"]] < -0.9
    # Right arm stays tracking live mimic pose
    assert np.isclose(q_hold[idx["right_shoulder_pitch_joint"]], q_mimic[idx["right_shoulder_pitch_joint"]])


def test_3_greet_executes_raise_wave_and_returns() -> None:
    ctrl, idx = _make_controller()
    q_mimic = ctrl.neutral_q.copy()

    res = ctrl.submit_transcription(TranscriptionResult("Greet me.", 0.90, "en"), now_s=0.0)
    assert res["accepted"] is True
    assert res["outcome"] == "EXECUTING:greet:right"

    q_wave, active, _, r_grip = ctrl.apply_override(q_mimic, q_mimic, now_s=1.4)
    assert active is True and r_grip == 0.0
    assert q_wave[idx["right_shoulder_pitch_joint"]] < -0.9

    q_end, active_end, _, _ = ctrl.apply_override(q_mimic, q_wave, now_s=5.0)
    assert active_end is False
    assert np.allclose(q_end, q_mimic)


def test_4_estop_freezes_pose_even_at_low_confidence_until_unlocked() -> None:
    ctrl, idx = _make_controller()
    q_frozen = ctrl.neutral_q.copy()
    q_frozen[idx["right_elbow_joint"]] = 0.77

    # Low-confidence STOP must still latch E-stop immediately
    res_stop = ctrl.submit_transcription(TranscriptionResult("Stop!", 0.40, "en"), now_s=1.0)
    assert res_stop["accepted"] is True
    assert res_stop["outcome"] == "EMERGENCY_STOP"

    q_mimic_moved = ctrl.neutral_q.copy()
    q_mimic_moved[idx["right_elbow_joint"]] = 0.10
    q_out, active, _, _ = ctrl.apply_override(q_mimic_moved, q_frozen, now_s=1.1)
    assert active is True
    assert np.allclose(q_out, q_frozen)

    # Blocked while E-stopped
    res_blocked = ctrl.submit_transcription(TranscriptionResult("Wave your right hand.", 0.95, "en"), now_s=2.0)
    assert res_blocked["accepted"] is False
    assert res_blocked["outcome"] == "blocked_by_estop"

    # Unlock returns cleanly to live mimicking
    ctrl.unlock_estop(operator_confirmed=True)
    q_after, active_after, _, _ = ctrl.apply_override(q_mimic_moved, q_frozen, now_s=2.5)
    assert active_after is False
    assert np.allclose(q_after, q_mimic_moved)


def test_5_cancel_aborts_active_gesture_to_mimicking() -> None:
    ctrl, _ = _make_controller()
    q_mimic = ctrl.neutral_q.copy()

    ctrl.submit_transcription(TranscriptionResult("Wave your right hand.", 0.95, "en"), now_s=0.0)
    _, active1, _, _ = ctrl.apply_override(q_mimic, q_mimic, now_s=0.5)
    assert active1 is True

    res_cancel = ctrl.submit_transcription(TranscriptionResult("Cancel", 0.90, "en"), now_s=0.6)
    assert res_cancel["accepted"] is True
    assert res_cancel["outcome"] == "CANCELLED"

    q_out, active2, _, _ = ctrl.apply_override(q_mimic, q_mimic, now_s=0.7)
    assert active2 is False
    assert np.allclose(q_out, q_mimic)


def test_6_invalid_ambiguous_low_conf_and_unsupported_rejected_safely() -> None:
    ctrl, _ = _make_controller()
    q_mimic = ctrl.neutral_q.copy()

    for bad_stt in [
        TranscriptionResult("Wave your right hand.", 0.40, "en"),
        TranscriptionResult("Wave your right", 0.95, "en", is_complete=False),
        TranscriptionResult("Raise your hand.", 0.95, "en"),
        TranscriptionResult("Pick up the red bottle.", 0.95, "en"),
        TranscriptionResult("Fly to the moon.", 0.95, "en"),
    ]:
        res = ctrl.submit_transcription(bad_stt, now_s=1.0)
        assert res["accepted"] is False, f"Should reject {bad_stt!r}"
        q_out, active, _, _ = ctrl.apply_override(q_mimic, q_mimic, now_s=1.1)
        assert active is False
        assert np.allclose(q_out, q_mimic)


def test_7_background_voice_listener_runs_and_toggles_mute() -> None:
    ctrl, _ = _make_controller()
    sr = 16000
    audio = np.concatenate([np.zeros(int(0.2 * sr), dtype=np.float32), _speech_wave(0.8, sr=sr), np.zeros(int(1.1 * sr), dtype=np.float32)])
    src = BufferAudioInput(audio, sample_rate_hz=sr, chunk_duration_ms=30)
    cfg = VoiceConfig.from_file(PROJECT_ROOT / "config" / "voice.yaml")
    vad = EnergySpectralVAD(cfg.to_vad_config())
    rec = CallableSpeechRecognizer(lambda _a, _s: TranscriptionResult("Wave your right hand.", 0.92, "en"))

    listener = BackgroundVoiceListener(ctrl, cfg, audio_source=src, vad=vad, recognizer=rec)
    assert listener.is_muted is False
    assert listener.toggle_mute() is True
    assert "MUTED" in listener.hud_banner()
    assert listener.toggle_mute() is False

    listener.start()
    try:
        deadline = time.monotonic() + 3.0
        activated = False
        while time.monotonic() < deadline:
            _, active, _, _ = ctrl.apply_override(ctrl.neutral_q, ctrl.neutral_q)
            if active:
                activated = True
                break
            time.sleep(0.02)
        assert activated is True
    finally:
        listener.stop()


def test_8_imitation_app_cli_voice_flags_opt_in() -> None:
    ap = build_arg_parser()
    default_args = ap.parse_args([])
    assert default_args.voice is False

    voice_args = ap.parse_args(["--voice", "--voice-device", "20", "--voice-config", "config/voice.yaml"])
    assert voice_args.voice is True
    assert voice_args.voice_device == "20"
    assert voice_args.voice_config == Path("config/voice.yaml")
