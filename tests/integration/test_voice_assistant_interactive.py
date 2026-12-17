"""Automated interactive voice-assistant tests (clearly distinct from live mic+ASR hardware tests)."""

from __future__ import annotations

import importlib.util
import io
import json
from pathlib import Path
import sys
import types

import numpy as np
import pytest

PROJECT_ROOT = Path(__file__).resolve().parents[2]
SRC_DIR = PROJECT_ROOT / "src"
SCRIPTS_DIR = PROJECT_ROOT / "scripts"
for p in (SRC_DIR, SCRIPTS_DIR):
    if str(p) not in sys.path:
        sys.path.insert(0, str(p))

from language import CommandValidator, NaturalLanguageCommandParser
from robot import HardwareSafetyConfig, MuJoCoDynamicRobotBackend, UnitreeG1HardwareBackend
from safety import EmergencyStopController
from skills import ManipulationContext, OpenCVColorShapeDetector, create_default_skill_registry
from task_manager import TaskExecutionManager, VoiceAssistantSession, run_startup_checks
from voice import (
    AudioCaptureError,
    AudioChunk,
    BufferAudioInput,
    CallableSpeechRecognizer,
    EnergySpectralVAD,
    FasterWhisperRecognizer,
    SoundDeviceAudioInput,
    TranscriptionResult,
    VADConfig,
    VoiceConfig,
)


class _DisconnectingAudioSource:
    """Fake chunk source yielding two silent frames then raising AudioCaptureError (unplugged mic)."""

    sample_rate_hz = 16000
    chunk_samples = 480

    def __init__(self) -> None:
        self._calls = 0
        self.active = False

    def start(self) -> None:
        self.active = True

    def stop(self) -> None:
        self.active = False

    def flush_queue(self) -> int:
        return 0

    def read_chunk(self, timeout_s: float = 0.25) -> AudioChunk | None:
        del timeout_s
        self._calls += 1
        if self._calls <= 2:
            return AudioChunk(samples=np.zeros(480, dtype=np.float32), sample_rate_hz=16000, timestamp_s=self._calls * 0.03)
        raise AudioCaptureError("Microphone stream disconnected mid-session.")


def _speech_like_segment(sr: int = 16000, dur_s: float = 0.45) -> np.ndarray:
    t = np.arange(int(round(sr * dur_s)), dtype=np.float32) / float(sr)
    # 220 Hz + 440 Hz voiced carrier inside speech ZCR band, RMS > 0.08
    return (0.14 * np.sin(2.0 * np.pi * 220.0 * t) + 0.06 * np.sin(2.0 * np.pi * 440.0 * t)).astype(np.float32)


def test_microphone_unavailable_and_capture_failure_handled_cleanly(monkeypatch: pytest.MonkeyPatch) -> None:
    import run_robot_assistant

    # 1) Simulate system with zero audio input devices
    fake_sd = types.ModuleType("sounddevice")
    fake_sd.query_hostapis = lambda: [{"name": "ALSA"}]
    fake_sd.query_devices = lambda: []
    fake_sd.default = types.SimpleNamespace(device=[-1, -1])
    monkeypatch.setitem(sys.modules, "sounddevice", fake_sd)

    with pytest.raises(AudioCaptureError, match="No microphone input devices"):
        SoundDeviceAudioInput.resolve_device_info(None)

    report = run_startup_checks(
        mode="diagnostic",
        input_mode="microphone",
        voice_cfg=VoiceConfig(),
        check_microphone=True,
        check_asr=False,
    )
    assert report.ready is False
    mic_chk = [c for c in report.checks if c.name == "Microphone input"][0]
    assert mic_chk.ok is False

    rc = run_robot_assistant.main(["--mode", "diagnostic", "--check-only"])
    assert rc in (3, 4)

    # 2) ALSA 44100 Hz fallback & resampling cleanly produces 16000 Hz AudioChunks
    class _FakeStream:
        def __init__(self, samplerate, blocksize, device, channels, dtype, callback):
            self.samplerate = samplerate
            self.blocksize = blocksize
            self.callback = callback
            self.active = False

        def start(self):
            self.active = True
            # Simulate ALSA delivering one 44100 Hz frame (1323 samples for 30ms)
            self.callback(np.full((self.blocksize, 1), 0.1, dtype=np.float32), self.blocksize, None, None)

        def stop(self):
            self.active = False

        def close(self):
            self.active = False

    fake_sd_44 = types.ModuleType("sounddevice")
    fake_sd_44.query_hostapis = lambda: [{"name": "ALSA"}]
    fake_sd_44.query_devices = lambda: [
        {"name": "Intel PCH hw:0,0", "max_input_channels": 2, "default_samplerate": 44100.0, "hostapi": 0}
    ]
    fake_sd_44.default = types.SimpleNamespace(device=[0, 0])

    def _check_settings(device, samplerate, channels, dtype):
        del device, channels, dtype
        if samplerate == 16000:
            raise ValueError("Invalid sample rate [PaErrorCode -9997]")

    fake_sd_44.check_input_settings = _check_settings
    fake_sd_44.InputStream = _FakeStream
    monkeypatch.setitem(sys.modules, "sounddevice", fake_sd_44)

    mic = SoundDeviceAudioInput(sample_rate_hz=16000, chunk_duration_ms=30, disconnect_timeout_s=0.6)
    mic.start()
    try:
        assert mic.capture_sample_rate_hz == 44100
        ch = mic.read_chunk(timeout_s=0.5)
        assert ch is not None and ch.sample_rate_hz == 16000
        assert len(ch.samples) == 480
        # Stream goes inactive -> clean AudioCaptureError on next read
        mic._stream.active = False  # type: ignore[attr-defined]
        with pytest.raises(AudioCaptureError, match="interrupted or disconnected"):
            mic.read_chunk(timeout_s=0.05)
    finally:
        mic.stop()

    # 3) Mid-session disconnect in VoiceAssistantSession loop exits gracefully without raising
    buf_out = io.StringIO()
    sess = VoiceAssistantSession(mode="diagnostic", out=buf_out)
    vad = EnergySpectralVAD()
    rec = CallableSpeechRecognizer(lambda a, sr: TranscriptionResult("Wave your right hand", 0.9, "en"))
    turns = sess.run_microphone_loop(_DisconnectingAudioSource(), vad, rec)
    assert turns == []
    assert "Microphone audio capture failed" in buf_out.getvalue()


def test_missing_faster_whisper_and_missing_local_model_reported_honestly(monkeypatch: pytest.MonkeyPatch) -> None:
    import run_robot_assistant

    # Case A: faster_whisper package missing -> exact install hint, exit code 3
    monkeypatch.setattr(importlib.util, "find_spec", lambda name: None if name == "faster_whisper" else object())
    rec_missing = FasterWhisperRecognizer(model_size="tiny.en", local_files_only=True)
    av_pkg = rec_missing.check_availability()
    assert av_pkg.available is False
    assert av_pkg.package_installed is False
    assert "pip install faster-whisper" in av_pkg.install_command

    # CLI `--mode simulation` refuses microphone cleanly with exit 3 when faster_whisper absent
    rc_sim = run_robot_assistant.main(["--mode", "simulation", "--input", "microphone"])
    assert rc_sim == 3

    # Case B: package installed, local model cache missing -> model_available=False (no download!)
    monkeypatch.setattr(importlib.util, "find_spec", lambda name: object())
    fake_fw = types.ModuleType("faster_whisper")

    class _MissingModel:
        def __init__(self, *args, **kwargs):
            del args, kwargs
            raise FileNotFoundError("An error happened while trying to locate tiny.en locally")

    fake_fw.WhisperModel = _MissingModel
    monkeypatch.setitem(sys.modules, "faster_whisper", fake_fw)

    av_model = FasterWhisperRecognizer(model_size="tiny.en", local_files_only=True).check_availability()
    assert av_model.available is False
    assert av_model.package_installed is True
    assert av_model.model_available is False
    assert "tiny.en" in av_model.model_instructions


def test_diagnostic_mode_understanding_validation_planning_and_no_robot_motion(monkeypatch: pytest.MonkeyPatch, tmp_path: Path) -> None:
    import run_robot_assistant
    import robot

    # Prove diagnostic mode NEVER instantiates MuJoCoDynamicRobotBackend
    def _fail_if_called(*_a, **_kw):
        raise AssertionError("MuJoCo backend must NOT be instantiated in diagnostic mode")

    monkeypatch.setattr(robot, "MuJoCoDynamicRobotBackend", _fail_if_called)

    out = io.StringIO()
    sess = VoiceAssistantSession(mode="diagnostic", out=out)

    # Empty transcription
    t_empty = sess.process_transcription(TranscriptionResult("", 0.0, "en", is_complete=False, backend="test", error="empty_audio"))
    assert t_empty.speech_recognized is False and t_empty.result_status == "EMPTY_AUDIO"

    # Successful transcription + valid command
    t_wave = sess.process_transcription(TranscriptionResult("Wave your right hand.", 0.96, "en", backend="test"))
    assert t_wave.speech_recognized is True
    assert t_wave.command_understood is True
    assert t_wave.command_accepted is True
    assert t_wave.task_planned is True
    assert t_wave.task_executed is False
    assert t_wave.selected_skill == "WaveSkill"
    assert t_wave.result_status == "DIAGNOSTIC_OK"

    # Low-confidence / ambiguous / unsupported commands
    t_low = sess.process_transcription(TranscriptionResult("wave right", 0.30, "en", backend="test"))
    assert t_low.command_accepted is False and t_low.result_status == "CLARIFICATION_REQUIRED"

    t_ambig = sess.process_transcription(TranscriptionResult("Pick that up.", 0.95, "en", backend="test"))
    assert t_ambig.command_accepted is False and t_ambig.result_status == "CLARIFICATION_REQUIRED"
    assert t_ambig.clarification_prompt

    t_unsup = sess.process_transcription(TranscriptionResult("What objects can you see?", 0.95, "en", backend="test"))
    assert t_unsup.command_accepted is False and t_unsup.result_status == "UNSUPPORTED"

    t_gibb = sess.process_transcription(TranscriptionResult("blargle fizzle", 0.95, "en", backend="test"))
    assert t_gibb.command_accepted is False and t_gibb.result_status == "UNSUPPORTED"

    # CLI diagnostic text smoke test saving structured log
    log_p = tmp_path / "diag.json"
    rc = run_robot_assistant.main(["--mode", "diagnostic", "--input", "text", "--text", "Pick up the red bottle.", "--save-log", str(log_p)])
    assert rc == 0
    payload = json.loads(log_p.read_text(encoding="utf-8"))
    assert payload["mode"] == "diagnostic"
    assert payload["turns"][0]["selected_skill"] == "GraspObjectSkill"
    assert payload["turns"][0]["result_status"] == "DIAGNOSTIC_OK"


def test_simulation_mode_executes_supported_commands_and_fails_honestly(tmp_path: Path) -> None:
    import run_robot_assistant

    # Physical Unitree backend remains permanently disabled
    hw = UnitreeG1HardwareBackend(config=HardwareSafetyConfig())
    assert hw.backend_status().available is False
    assert run_robot_assistant.main(["--mode", "simulation", "--backend", "unitree", "--input", "text", "--text", "Wave your right hand."]) == 2

    # CLI simulation single text command
    rc_wave = run_robot_assistant.main(["--mode", "simulation", "--input", "text", "--text", "Wave your right hand.", "--save-log", str(tmp_path / "wave.json")])
    assert rc_wave == 0

    estop = EmergencyStopController()
    robot = MuJoCoDynamicRobotBackend(estop=estop)
    cam = robot.create_rgbd_camera()
    ctx = ManipulationContext(robot, camera=cam, detector=OpenCVColorShapeDetector(min_area_px=90.0))
    reg = create_default_skill_registry(manipulation_context=ctx)
    mgr = TaskExecutionManager(robot=robot, registry=reg, estop=estop, manipulation_context=ctx)
    sess = VoiceAssistantSession(mode="simulation", manager=mgr, manipulation_context=ctx, out=io.StringIO())
    try:
        assert robot.backend_status().is_dynamic_physics is True

        # 1) Gestures
        for cmd_text, exp_skill in [
            ("Wave your right hand.", "WaveSkill"),
            ("Raise your left hand.", "RaiseHandSkill"),
            ("Greet me.", "GreetSkill"),
        ]:
            res = sess.execute_text_command(cmd_text)
            assert res.selected_skill == exp_skill
            assert res.result_status == "COMPLETED", f"{cmd_text} -> {res.result_status}: {res.failure_reason}"

        # 2) Object recognition (real camera frame + depth localization)
        for cmd_text in ("Find the red bottle.", "Where is the bottle?", "Find the cup."):
            res = sess.execute_text_command(cmd_text)
            assert res.selected_skill == "FindObjectSkill"
            assert res.result_status == "COMPLETED", f"{cmd_text} -> {res.failure_reason}"
            assert "world=" in res.localization_summary and "robot_base=" in res.localization_summary

        # Unsupported vision question is honestly UNSUPPORTED
        res_see = sess.execute_text_command("What objects can you see?")
        assert res_see.result_status == "UNSUPPORTED"

        # 3) Missing object fails honestly (never COMPLETED!)
        res_missing = sess.execute_text_command("Find the yellow bottle.")
        assert res_missing.result_status == "FAILED"

        # 4) Manipulation sequence on dynamic MuJoCo physics
        res_reach = sess.execute_text_command("Reach for the red bottle.")
        assert res_reach.selected_skill == "ReachObjectSkill" and res_reach.result_status == "COMPLETED"

        # Standalone Lift without prior grasp fails honestly instead of returning COMPLETED
        res_lift_nograsp = sess.execute_text_command("Lift the bottle.")
        assert res_lift_nograsp.selected_skill == "LiftObjectSkill" and res_lift_nograsp.result_status == "FAILED"

        # Grasp -> Lift sequence succeeds in MuJoCo
        robot.reset()
        res_grasp = sess.execute_text_command("Pick up the red bottle.")
        assert res_grasp.selected_skill == "GraspObjectSkill" and res_grasp.result_status == "COMPLETED"
        res_lift = sess.execute_text_command("Lift the bottle.")
        assert res_lift.selected_skill == "LiftObjectSkill" and res_lift.result_status == "COMPLETED"

        # Compound PickAndPlace ("table" & "right side")
        robot.reset()
        res_pnp_tbl = sess.execute_text_command("Pick up the bottle and place it on the table.")
        assert res_pnp_tbl.selected_skill == "PickAndPlaceSkill" and res_pnp_tbl.result_status == "COMPLETED"

        robot.reset()
        res_pnp_right = sess.execute_text_command("Move the red bottle to the right side.")
        assert res_pnp_right.selected_skill == "PickAndPlaceSkill" and res_pnp_right.result_status == "COMPLETED"

        # 5) Emergency stop blocks further execution until operator reset
        res_stop = sess.execute_text_command("Stop.")
        assert res_stop.result_status == "EMERGENCY_STOP"
        res_blocked = sess.execute_text_command("Wave your right hand.")
        assert res_blocked.result_status == "EMERGENCY_STOP"
        mgr.reset_emergency_stop(operator_confirmed=True)
        res_after_reset = sess.execute_text_command("Wave your right hand.")
        assert res_after_reset.result_status == "COMPLETED"
    finally:
        ctx.close()
        robot.close()


def test_continuous_loop_returns_to_listening_after_multiple_commands() -> None:
    sr = 16000
    sil = np.zeros(int(0.6 * sr), dtype=np.float32)
    seg = _speech_like_segment(sr, 0.45)
    # 4 utterances separated by clean >450ms silence pauses
    stream_audio = np.concatenate([seg, sil, seg, sil, seg, sil, seg, sil])

    scripted_transcripts = iter(
        [
            TranscriptionResult("Wave your right hand.", 0.96, "en", backend="simulated_callable_asr"),
            TranscriptionResult("What objects can you see?", 0.94, "en", backend="simulated_callable_asr"),
            TranscriptionResult("Find the yellow bottle.", 0.95, "en", backend="simulated_callable_asr"),
            TranscriptionResult("Raise your left hand.", 0.95, "en", backend="simulated_callable_asr"),
        ]
    )
    recognizer = CallableSpeechRecognizer(lambda _a, _sr: next(scripted_transcripts))
    vad = EnergySpectralVAD(VADConfig(sample_rate_hz=sr, min_speech_ms=200, silence_hangover_ms=420))
    audio_src = BufferAudioInput(stream_audio, sample_rate_hz=sr, chunk_duration_ms=30)

    estop = EmergencyStopController()
    robot = MuJoCoDynamicRobotBackend(estop=estop)
    ctx = ManipulationContext(robot, camera=robot.create_rgbd_camera(), detector=OpenCVColorShapeDetector(min_area_px=90.0))
    reg = create_default_skill_registry(manipulation_context=ctx)
    mgr = TaskExecutionManager(robot=robot, registry=reg, estop=estop, manipulation_context=ctx)
    log_buf = io.StringIO()
    sess = VoiceAssistantSession(mode="simulation", manager=mgr, manipulation_context=ctx, out=log_buf)
    try:
        turns = sess.run_microphone_loop(audio_src, vad, recognizer, max_commands=4)
        assert [t.result_status for t in turns] == ["COMPLETED", "UNSUPPORTED", "FAILED", "COMPLETED"]
        out_txt = log_buf.getvalue()
        assert out_txt.count("Status: LISTENING") >= 4
        assert out_txt.count("[VOICE] Audio detected") == 4
        assert sess.current_status == "IDLE"
    finally:
        ctx.close()
        robot.close()
