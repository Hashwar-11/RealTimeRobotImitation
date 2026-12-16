"""Phase 1 unit tests: voice config, audio sources, VAD, STT schema, NL parser, validator, and E-Stop."""

from __future__ import annotations

import json
from pathlib import Path
import subprocess
import sys
import wave

import numpy as np
import pytest

from language import (
    ActionType,
    ArmSide,
    CommandValidator,
    NaturalLanguageCommandParser,
    ObjectSpec,
    ParseStatus,
)
from safety import EmergencyStopController
from voice import (
    BufferAudioInput,
    CallableSpeechRecognizer,
    EnergySpectralVAD,
    FasterWhisperRecognizer,
    SileroOnnxVAD,
    SoundDeviceAudioInput,
    TranscriptionResult,
    VADConfig,
    VoiceConfig,
    WavFileAudioInput,
)

PROJECT_ROOT = Path(__file__).resolve().parents[2]


def _make_speech_like_signal(duration_s: float, sample_rate_hz: int = 16000, amp: float = 0.18) -> np.ndarray:
    """Multi-harmonic modulated waveform whose ZCR and RMS fall inside human speech bounds."""
    n = int(round(duration_s * sample_rate_hz))
    t = np.arange(n, dtype=np.float32) / float(sample_rate_hz)
    env = 0.65 + 0.35 * np.sin(2.0 * np.pi * 4.5 * t)
    sig = amp * env * (0.65 * np.sin(2.0 * np.pi * 190.0 * t) + 0.35 * np.sin(2.0 * np.pi * 620.0 * t))
    return sig.astype(np.float32)


def test_voice_config_loads_yaml_and_validates(tmp_path: Path) -> None:
    cfg = VoiceConfig.from_file(PROJECT_ROOT / "config" / "voice.yaml")
    assert cfg.sample_rate_hz == 16000
    assert cfg.chunk_samples == 480
    assert cfg.listening_mode == "push_to_talk"
    assert cfg.stt_device == "cpu"
    assert cfg.stt_compute_type == "int8"
    assert cfg.stt_local_files_only is True
    assert cfg.has_actuated_head is False

    bad_cfg_path = tmp_path / "bad.yaml"
    bad_cfg_path.write_text("channels: 2\n", encoding="utf-8")
    with pytest.raises(ValueError, match="mono capture"):
        VoiceConfig.from_file(bad_cfg_path)


def test_wav_and_buffer_audio_inputs_and_device_listing(tmp_path: Path) -> None:
    sr = 16000
    tone = _make_speech_like_signal(0.45, sample_rate_hz=sr)
    buf = BufferAudioInput(tone, sample_rate_hz=sr, chunk_duration_ms=30)
    buf.start()
    chunks = []
    while True:
        c = buf.read_chunk()
        if c is None:
            break
        chunks.append(c)
    buf.stop()
    assert len(chunks) == 15
    assert chunks[0].samples.shape == (480,)

    wav_path = tmp_path / "sample.wav"
    pcm = np.clip(tone * 32767.0, -32768, 32767).astype(np.int16)
    with wave.open(str(wav_path), "wb") as wf:
        wf.setnchannels(1)
        wf.setsampwidth(2)
        wf.setframerate(sr)
        wf.writeframes(pcm.tobytes())

    wav_src = WavFileAudioInput(wav_path, chunk_duration_ms=30)
    wav_src.start()
    wav_chunks = []
    while True:
        c = wav_src.read_chunk()
        if c is None:
            break
        wav_chunks.append(c)
    wav_src.stop()
    assert len(wav_chunks) == 15

    # SoundDevice device listing should succeed without error on Linux host
    devices = SoundDeviceAudioInput.list_devices()
    assert isinstance(devices, list)


def test_energy_spectral_vad_segmentation_noise_rejection_and_incomplete_flush() -> None:
    sr = 16000
    vad = EnergySpectralVAD(
        VADConfig(sample_rate_hz=sr, energy_threshold=0.015, min_speech_ms=250, silence_hangover_ms=300)
    )

    # 0.3s silence -> 0.06s short impulse -> 0.3s silence -> 0.6s speech -> 0.5s silence
    rng = np.random.default_rng(7)
    noise = (rng.normal(0.0, 0.002, size=int(0.30 * sr))).astype(np.float32)
    click = _make_speech_like_signal(0.06, sr, amp=0.20)
    speech = _make_speech_like_signal(0.60, sr, amp=0.18)
    tail_silence = np.zeros(int(0.50 * sr), dtype=np.float32)
    stream_audio = np.concatenate([noise, click, noise, speech, tail_silence])

    src = BufferAudioInput(stream_audio, sample_rate_hz=sr, chunk_duration_ms=30)
    src.start()
    segments = []
    while True:
        chunk = src.read_chunk()
        if chunk is None:
            break
        _, seg = vad.process_chunk(chunk)
        if seg is not None:
            segments.append(seg)
    src.stop()

    assert len(segments) == 1
    assert segments[0].is_complete is True
    assert 0.50 <= segments[0].duration_s <= 0.75

    # Active speech cut off before trailing silence -> flush marks is_complete=False
    vad.reset()
    cut_src = BufferAudioInput(_make_speech_like_signal(0.50, sr, amp=0.18), sample_rate_hz=sr, chunk_duration_ms=30)
    cut_src.start()
    while True:
        c = cut_src.read_chunk()
        if c is None:
            break
        vad.process_chunk(c)
    cut_src.stop()
    flushed = vad.flush()
    assert flushed is not None
    assert flushed.is_complete is False

    # SileroOnnxVAD refuses missing model cleanly without network download
    with pytest.raises(FileNotFoundError):
        SileroOnnxVAD("/tmp/does_not_exist_silero_vad.onnx")


def test_stt_structured_output_and_offline_faster_whisper_guard() -> None:
    sr = 16000
    audio = _make_speech_like_signal(0.5, sr)
    rec = CallableSpeechRecognizer(
        lambda a, s: TranscriptionResult(transcription="Wave your right hand", confidence=0.96, language="en")
    )
    out = rec.transcribe(audio, sr, is_complete=True)
    d = out.to_dict()
    assert d["transcription"] == "Wave your right hand"
    assert d["confidence"] == 0.96
    assert d["language"] == "en"
    assert d["is_complete"] is True

    # Offline safety check: FasterWhisperRecognizer raises cleanly rather than auto-downloading weights
    fw = FasterWhisperRecognizer(model_size="tiny.en", device="cpu", compute_type="int8", local_files_only=True)
    with pytest.raises(RuntimeError):
        fw.transcribe(audio, sr)


def test_command_parser_all_prompt_examples_and_14_actions() -> None:
    parser = NaturalLanguageCommandParser(min_transcription_confidence=0.65)

    p_wave = parser.parse("Wave your right hand.")
    assert p_wave.status == ParseStatus.PARSED and p_wave.command is not None
    assert p_wave.command.action == ActionType.WAVE
    assert p_wave.command.arm == ArmSide.RIGHT
    assert p_wave.command.requires_vision is False
    assert p_wave.command.requires_manipulation is False

    p_raise = parser.parse("Raise your left hand.")
    assert p_raise.status == ParseStatus.PARSED and p_raise.command is not None
    assert p_raise.command.action == ActionType.RAISE_HAND
    assert p_raise.command.arm == ArmSide.LEFT

    p_point = parser.parse("Point toward the door.")
    assert p_point.status == ParseStatus.PARSED and p_point.command is not None
    assert p_point.command.action == ActionType.POINT
    assert p_point.command.target_object == ObjectSpec("door")
    assert p_point.command.requires_vision is True

    p_look = parser.parse("Look toward the person.")
    assert p_look.status == ParseStatus.PARSED and p_look.command is not None
    assert p_look.command.action == ActionType.LOOK_TOWARD
    assert p_look.command.target_object == ObjectSpec("person")

    p_find = parser.parse("Find the red bottle.")
    assert p_find.status == ParseStatus.PARSED and p_find.command is not None
    assert p_find.command.action == ActionType.FIND_OBJECT
    assert p_find.command.target_object == ObjectSpec("bottle", {"color": "red"})
    assert p_find.command.requires_vision is True
    assert p_find.command.requires_manipulation is False

    p_grasp = parser.parse("Pick up the red bottle.")
    assert p_grasp.status == ParseStatus.PARSED and p_grasp.command is not None
    assert p_grasp.command.action == ActionType.GRASP
    assert p_grasp.command.target_object == ObjectSpec("bottle", {"color": "red"})
    assert p_grasp.command.arm == ArmSide.AUTO
    assert p_grasp.command.requires_vision is True
    assert p_grasp.command.requires_manipulation is True

    p_lift = parser.parse("Lift the bottle and hold it.")
    assert p_lift.status == ParseStatus.PARSED and p_lift.command is not None
    assert p_lift.command.action == ActionType.LIFT
    assert p_lift.command.constraints.hold_after_completion is True

    p_place = parser.parse("Place the bottle on the table.")
    assert p_place.status == ParseStatus.PARSED and p_place.command is not None
    assert p_place.command.action == ActionType.PLACE
    assert p_place.command.destination is not None
    assert p_place.command.destination.label == "table"

    # Generic "put the object back where you found it" needs active_object context if ambiguous
    p_put_ambig = parser.parse("Put the object back where you found it.")
    assert p_put_ambig.status == ParseStatus.AMBIGUOUS
    p_put_ctx = parser.parse("Put the object back where you found it.", active_object=ObjectSpec("bottle", {"color": "red"}))
    assert p_put_ctx.status == ParseStatus.PARSED and p_put_ctx.command is not None
    assert p_put_ctx.command.action == ActionType.PLACE
    assert p_put_ctx.command.destination is not None and p_put_ctx.command.destination.is_original_location is True

    # Remaining action categories
    assert parser.parse("Greet the user.").command.action == ActionType.GREET  # type: ignore[union-attr]
    assert parser.parse("Reach toward the cup slowly.").command.action == ActionType.REACH  # type: ignore[union-attr]
    assert parser.parse("Hold the bottle.").command.action == ActionType.HOLD  # type: ignore[union-attr]
    assert parser.parse("Release the bottle.").command.action == ActionType.RELEASE  # type: ignore[union-attr]
    assert parser.parse("Stop immediately!").command.action == ActionType.STOP  # type: ignore[union-attr]
    assert parser.parse("Cancel task.").command.action == ActionType.CANCEL  # type: ignore[union-attr]


def test_parser_ambiguity_uncertainty_unsupported_and_llm_safety_guard() -> None:
    parser = NaturalLanguageCommandParser(min_transcription_confidence=0.65)
    validator = CommandValidator(min_confidence=0.70, has_actuated_head=False)

    # Multiple visible objects with deictic phrase -> asks clarification
    p_amb = parser.parse("Pick that up.", visible_object_count=3)
    assert p_amb.status == ParseStatus.AMBIGUOUS
    v_amb = validator.validate(p_amb)
    assert v_amb.valid is False and v_amb.requires_clarification is True

    # Low STT confidence -> rejected cleanly, EXCEPT safety stop!
    low_stt = TranscriptionResult(transcription="Wave your right hand", confidence=0.32, language="en")
    p_low = parser.parse(low_stt)
    assert p_low.status == ParseStatus.LOW_CONFIDENCE
    assert validator.validate(p_low).valid is False

    low_stop = TranscriptionResult(transcription="Stop", confidence=0.40, language="en")
    v_stop = validator.validate(parser.parse(low_stop))
    assert v_stop.valid is True and v_stop.is_emergency_interrupt is True

    # Incomplete speech -> rejected
    inc_stt = TranscriptionResult(transcription="Pick up the", confidence=0.90, language="en", is_complete=False)
    assert parser.parse(inc_stt).status == ParseStatus.INCOMPLETE

    # Unsupported action -> rejected honestly
    p_unsup = parser.parse("Fly to the moon and bake bread.")
    assert p_unsup.status == ParseStatus.UNSUPPORTED
    assert validator.validate(p_unsup).valid is False

    # Look toward emits head-limitation warning when robot lacks neck DOFs
    v_look = validator.validate(parser.parse("Look toward the person."))
    assert v_look.valid is True
    assert any("no_actuated_neck_joints" in w for w in v_look.warnings)

    # Optional LLM backend must NEVER inject raw joint/motor commands
    class _BadMotorLLM:
        def parse_to_structured_dict(self, text: str) -> dict[str, object]:
            del text
            return {"action": "wave", "arm": "right", "joint_angles": [1.5, -0.5]}

    bad_parser = NaturalLanguageCommandParser(llm_backend=_BadMotorLLM())
    p_bad = bad_parser.parse("Wave your right hand")
    assert p_bad.status == ParseStatus.UNSUPPORTED
    assert "rejected_motor_control_fields" in p_bad.reason


def test_emergency_stop_controller_and_cli_script() -> None:
    estop = EmergencyStopController()
    seen = []
    estop.register_callback(lambda st: seen.append((st.active, st.cancel_requested, st.source)))

    assert estop.check_allowed() == (True, None)
    estop.request_cancel("user_cancelled", source="keyboard")
    assert estop.is_cancel_requested is True
    assert estop.is_estopped is False
    assert estop.check_allowed()[0] is False

    estop.clear_cancel()
    assert estop.check_allowed() == (True, None)

    estop.trigger_estop("manual_button", source="hardware_button")
    assert estop.is_estopped is True
    assert estop.check_allowed() == (False, "estop_active:manual_button")
    with pytest.raises(PermissionError):
        estop.reset(operator_confirmed=False)
    estop.reset(operator_confirmed=True)
    assert estop.check_allowed() == (True, None)
    assert any(src == "hardware_button" and act for act, _, src in seen)

    # Verify CLI script runs end-to-end on text mode for both normal and STOP commands
    proc_wave = subprocess.run(
        [sys.executable, "scripts/listen_and_transcribe.py", "--text", "Wave your right hand."],
        cwd=str(PROJECT_ROOT),
        capture_output=True,
        text=True,
        check=True,
    )
    payload_wave = json.loads(proc_wave.stdout)
    assert payload_wave["validation"]["valid"] is True
    assert payload_wave["parse"]["command"]["action"] == "wave"
    assert payload_wave["safety_allowed_to_execute"] is True

    proc_stop = subprocess.run(
        [sys.executable, "scripts/listen_and_transcribe.py", "--text", "Stop!"],
        cwd=str(PROJECT_ROOT),
        capture_output=True,
        text=True,
        check=True,
    )
    payload_stop = json.loads(proc_stop.stdout)
    assert payload_stop["validation"]["is_emergency_interrupt"] is True
    assert payload_stop["estop_state"]["active"] is True
    assert payload_stop["safety_allowed_to_execute"] is False
