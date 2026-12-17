"""Comprehensive deterministic tests for the repaired live voice pipeline."""

from __future__ import annotations

import json
from pathlib import Path
import sys
import types
import wave

import numpy as np
import pytest

PROJECT_ROOT = Path(__file__).resolve().parents[2]
SRC_DIR = PROJECT_ROOT / "src"
SCRIPTS_DIR = PROJECT_ROOT / "scripts"
for p in (SRC_DIR, SCRIPTS_DIR):
    if str(p) not in sys.path:
        sys.path.insert(0, str(p))

from language import ActionType, CommandValidator, NaturalLanguageCommandParser, ParseStatus
from safety import EmergencyStopController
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
    capture_audio_segments,
)
from voice.audio_input import _highpass_filter_mono, _resample_mono


def _speech_wave(
    duration_s: float,
    *,
    sr: int = 16000,
    amp: float = 0.16,
    dc_offset: float = 0.0,
) -> np.ndarray:
    """Voiced multi-harmonic waveform inside human speech RMS, ZCR, and 85-3800 Hz band."""
    n = int(round(duration_s * sr))
    t = np.arange(n, dtype=np.float32) / float(sr)
    env = 0.70 + 0.30 * np.sin(2.0 * np.pi * 4.2 * t)
    sig = amp * env * (
        0.55 * np.sin(2.0 * np.pi * 185.0 * t)
        + 0.30 * np.sin(2.0 * np.pi * 520.0 * t)
        + 0.15 * np.sin(2.0 * np.pi * 1240.0 * t)
    )
    return (sig + dc_offset).astype(np.float32)


def _silence(duration_s: float, *, sr: int = 16000, noise_rms: float = 0.001, seed: int = 0) -> np.ndarray:
    n = int(round(duration_s * sr))
    if noise_rms <= 0.0:
        return np.zeros(n, dtype=np.float32)
    rng = np.random.default_rng(seed)
    return rng.normal(0.0, noise_rms, size=n).astype(np.float32)


def _live_vad_cfg() -> VADConfig:
    return VoiceConfig.from_file(PROJECT_ROOT / "config" / "voice.yaml").to_vad_config()


class _FakeClock:
    def __init__(self, start: float = 0.0) -> None:
        self.t = float(start)

    def __call__(self) -> float:
        return self.t

    def advance(self, dt: float) -> None:
        self.t += float(dt)


class _QueuedStreamingAudioSource:
    """Simulates a live mic yielding chunks (with occasional None polls), clock advancement, and tail drain."""

    def __init__(
        self,
        schedule: list[tuple[float, np.ndarray | None]],
        *,
        queued_on_stop: list[np.ndarray] | None = None,
        clock: _FakeClock,
        sample_rate_hz: int = 16000,
    ) -> None:
        self._schedule = list(schedule)
        self._queued_on_stop = list(queued_on_stop or [])
        self._clock = clock
        self.sample_rate_hz = sample_rate_hz
        self.chunk_samples = int(round(sample_rate_hz * 0.03))
        self.capture_sample_rate_hz = sample_rate_hz
        self.dropped_chunks = 0
        self.active_device = types.SimpleNamespace(name="FakePipeWireDevice20")
        self._idx = 0
        self._ts = 0.0
        self.is_active = False

    def start(self) -> None:
        self.is_active = True

    def stop(self) -> None:
        self.is_active = False

    def read_chunk(self, timeout_s: float = 0.1) -> AudioChunk | None:
        del timeout_s
        if self._idx >= len(self._schedule):
            self._clock.advance(0.1)
            return None
        dt, samples = self._schedule[self._idx]
        self._idx += 1
        self._clock.advance(dt)
        if samples is None:
            return None
        ts = self._ts
        self._ts += len(samples) / float(self.sample_rate_hz)
        return AudioChunk(samples=samples.astype(np.float32), sample_rate_hz=self.sample_rate_hz, timestamp_s=ts)

    def drain_queue(self) -> list[AudioChunk]:
        out: list[AudioChunk] = []
        while self._queued_on_stop:
            samples = self._queued_on_stop.pop(0)
            ts = self._ts
            self._ts += len(samples) / float(self.sample_rate_hz)
            out.append(AudioChunk(samples=samples.astype(np.float32), sample_rate_hz=self.sample_rate_hz, timestamp_s=ts))
        return out


# 1. Single continuous sentence
def test_1_single_continuous_sentence_pipeline() -> None:
    sr = 16000
    audio = np.concatenate([_silence(0.25, sr=sr), _speech_wave(1.4, sr=sr), _silence(0.9, sr=sr)])
    src = BufferAudioInput(audio, sample_rate_hz=sr, chunk_duration_ms=30)
    vad = EnergySpectralVAD(_live_vad_cfg())

    report = capture_audio_segments(src, vad, mode="push_to_talk", duration_s=None)
    assert len(report.segments) == 1
    seg = report.segments[0]
    assert seg.is_complete is True
    assert 1.35 <= seg.duration_s <= 1.85
    assert report.speech_chunks >= 40
    assert report.chunks_received > 0

    rec = CallableSpeechRecognizer(
        lambda a, s: TranscriptionResult("Robot, wave your right hand.", 0.92, "en", duration_s=len(a) / s)
    )
    stt = rec.transcribe(seg.audio, seg.sample_rate_hz, is_complete=seg.is_complete)
    parser = NaturalLanguageCommandParser(min_transcription_confidence=0.65)
    validator = CommandValidator(min_confidence=0.70)
    parsed = parser.parse(stt)
    validated = validator.validate(parsed)
    assert parsed.status == ParseStatus.PARSED
    assert parsed.command is not None and parsed.command.action == ActionType.WAVE
    assert validated.valid is True


# 2. Sentence with pauses between words (does NOT stop after first VAD segment)
def test_2_sentence_with_pauses_between_words_push_to_talk() -> None:
    sr = 16000
    # "Robot," (0.55s) + 0.95s pause (> 750ms hangover -> 2 raw VAD segments) + "wave your right hand." (1.2s) + tail silence
    audio = np.concatenate(
        [
            _silence(0.2, sr=sr),
            _speech_wave(0.55, sr=sr),
            _silence(0.95, sr=sr),
            _speech_wave(1.20, sr=sr),
            _silence(0.90, sr=sr),
        ]
    )
    src = BufferAudioInput(audio, sample_rate_hz=sr, chunk_duration_ms=30)
    vad = EnergySpectralVAD(_live_vad_cfg())
    report = capture_audio_segments(src, vad, mode="push_to_talk", duration_s=None, push_to_talk_merge_gap_s=1.2)

    assert len(report.segments) == 1
    seg = report.segments[0]
    assert seg.is_complete is True
    # Must span across both speech parts and the pause (~2.7s), never truncated after 0.55s
    assert seg.duration_s >= 2.4


# 3. Two separate commands
def test_3_two_separate_commands_preserved() -> None:
    sr = 16000
    # Gap of 2.0s exceeds push_to_talk_merge_gap_s=1.2 -> kept as 2 distinct non-overlapping commands
    audio = np.concatenate(
        [
            _silence(0.2, sr=sr),
            _speech_wave(0.8, sr=sr),
            _silence(2.0, sr=sr),
            _speech_wave(0.9, sr=sr),
            _silence(0.9, sr=sr),
        ]
    )
    src = BufferAudioInput(audio, sample_rate_hz=sr, chunk_duration_ms=30)
    vad = EnergySpectralVAD(_live_vad_cfg())
    report = capture_audio_segments(src, vad, mode="push_to_talk", duration_s=None, push_to_talk_merge_gap_s=1.2)

    assert len(report.segments) == 2
    assert report.segments[0].end_s <= report.segments[1].start_s + 1e-6

    transcripts = iter(
        [
            TranscriptionResult("Wave your right hand.", 0.94, "en"),
            TranscriptionResult("Find the bottle.", 0.91, "en"),
        ]
    )
    rec = CallableSpeechRecognizer(lambda _a, _s: next(transcripts))
    parser = NaturalLanguageCommandParser(min_transcription_confidence=0.65)
    validator = CommandValidator(min_confidence=0.70)
    actions = []
    for seg in report.segments:
        p = parser.parse(rec.transcribe(seg.audio, seg.sample_rate_hz, is_complete=seg.is_complete))
        v = validator.validate(p)
        assert v.valid is True and v.command is not None
        actions.append(v.command.action)
    assert actions == [ActionType.WAVE, ActionType.FIND_OBJECT]


# 4. Quiet speech (low amplitude + DC offset)
def test_4_quiet_speech_with_dc_offset_detected() -> None:
    sr = 16000
    # Quiet speech (~0.011-0.013 RMS) with large +0.04 DC bias (typical analog mic bias)
    quiet = _speech_wave(0.9, sr=sr, amp=0.030, dc_offset=0.04)
    lead_sil = np.full(int(0.3 * sr), 0.04, dtype=np.float32) + _silence(0.3, sr=sr, noise_rms=0.0008)
    tail_sil = np.full(int(0.9 * sr), 0.04, dtype=np.float32) + _silence(0.9, sr=sr, noise_rms=0.0008)
    audio = np.concatenate([lead_sil, quiet, tail_sil]).astype(np.float32)

    src = BufferAudioInput(audio, sample_rate_hz=sr, chunk_duration_ms=30)
    vad = EnergySpectralVAD(_live_vad_cfg())
    report = capture_audio_segments(src, vad, mode="push_to_talk", duration_s=None)

    assert len(report.segments) == 1
    assert report.segments[0].is_complete is True
    assert report.segments[0].duration_s >= 0.8


# 5. Background noise without speech (VAD + ASR hallucination/no-speech rejection)
def test_5_background_noise_without_speech_rejected() -> None:
    sr = 16000
    rng = np.random.default_rng(42)
    white = rng.normal(0.0, 0.014, size=int(1.5 * sr)).astype(np.float32)
    t = np.arange(int(1.5 * sr), dtype=np.float32) / float(sr)
    hum_60hz = (0.04 * np.sin(2.0 * np.pi * 60.0 * t)).astype(np.float32)
    ultrasonic = (0.04 * np.sin(2.0 * np.pi * 6500.0 * t)).astype(np.float32)
    click = _speech_wave(0.06, sr=sr, amp=0.25)

    for label, noise_buf in [
        ("white", white),
        ("hum_60hz", hum_60hz),
        ("ultrasonic", ultrasonic),
        ("short_click", np.concatenate([_silence(0.3, sr=sr), click, _silence(1.0, sr=sr)])),
    ]:
        vad = EnergySpectralVAD(_live_vad_cfg())
        src = BufferAudioInput(noise_buf, sample_rate_hz=sr, chunk_duration_ms=30)
        rep = capture_audio_segments(src, vad, mode="push_to_talk", duration_s=None)
        assert len(rep.segments) == 0, f"Background noise {label!r} produced false VAD segment"

    # Also verify FasterWhisperRecognizer rejects hallucinated / high-no-speech outputs cleanly
    class _FakeHallucinatingModel:
        def transcribe(self, arr, **kwargs):
            del arr, kwargs
            segs = [
                types.SimpleNamespace(
                    text=" I'm going to take a look at how I'm going to take a look at how",
                    avg_logprob=-0.21,
                    no_speech_prob=0.95,
                    compression_ratio=5.2,
                )
            ]
            info = types.SimpleNamespace(language="en")
            return iter(segs), info

    fw = FasterWhisperRecognizer(local_files_only=True)
    fw._model = _FakeHallucinatingModel()
    res = fw.transcribe(white, sr)
    assert res.transcription == ""
    assert res.confidence == 0.0
    assert res.error == "hallucination_filtered"
    assert NaturalLanguageCommandParser().parse(res).status == ParseStatus.INCOMPLETE


# 6. Empty microphone input
def test_6_empty_microphone_input_handled_safely() -> None:
    sr = 16000
    clock = _FakeClock(0.0)
    empty_mic = _QueuedStreamingAudioSource([], clock=clock, sample_rate_hz=sr)
    vad = EnergySpectralVAD(_live_vad_cfg())
    rep = capture_audio_segments(empty_mic, vad, mode="push_to_talk", duration_s=1.0, clock=clock)
    assert len(rep.segments) == 0
    assert rep.chunks_received == 0

    all_zeros = BufferAudioInput(np.zeros(sr, dtype=np.float32), sample_rate_hz=sr, chunk_duration_ms=30)
    rep_zero = capture_audio_segments(all_zeros, vad, mode="push_to_talk", duration_s=None)
    assert len(rep_zero.segments) == 0

    fw = FasterWhisperRecognizer(local_files_only=True)
    res_empty = fw.transcribe(np.zeros(0, dtype=np.float32), sr)
    assert res_empty.error == "empty_audio"
    assert res_empty.confidence == 0.0
    p_res = NaturalLanguageCommandParser().parse(res_empty)
    assert p_res.status == ParseStatus.INCOMPLETE
    assert p_res.reason == "transcription_error:empty_audio"
    assert CommandValidator().validate(p_res).valid is False


# 7. Short utterances
def test_7_short_utterances_vad_asr_and_safety_stop() -> None:
    sr = 16000
    fw = FasterWhisperRecognizer(local_files_only=True)
    too_short = fw.transcribe(_speech_wave(0.05, sr=sr), sr)
    assert too_short.error == "audio_too_short"
    assert too_short.is_complete is False

    # Valid short command "Stop" (~0.35s) passes VAD min_speech_ms=250ms and triggers E-stop
    audio = np.concatenate([_silence(0.2, sr=sr), _speech_wave(0.36, sr=sr), _silence(0.9, sr=sr)])
    vad = EnergySpectralVAD(_live_vad_cfg())
    rep = capture_audio_segments(BufferAudioInput(audio, sample_rate_hz=sr), vad, mode="push_to_talk", duration_s=None)
    assert len(rep.segments) == 1

    rec = CallableSpeechRecognizer(lambda _a, _s: TranscriptionResult("Stop", 0.55, "en"))
    stt = rec.transcribe(rep.segments[0].audio, rep.segments[0].sample_rate_hz, is_complete=rep.segments[0].is_complete)
    p = NaturalLanguageCommandParser(min_transcription_confidence=0.65).parse(stt)
    v = CommandValidator(min_confidence=0.70).validate(p)
    assert v.valid is True and v.is_emergency_interrupt is True
    assert v.command is not None and v.command.action == ActionType.STOP


# 8. End-of-recording flush
def test_8_end_of_recording_flush_complete_and_incomplete_and_no_duplicates() -> None:
    sr = 16000
    vad = EnergySpectralVAD(_live_vad_cfg())

    # Case A: speech followed by brief trailing silence (< hangover) -> flush emits complete=True
    audio_trailing = np.concatenate([_silence(0.2, sr=sr), _speech_wave(0.5, sr=sr), _silence(0.15, sr=sr)])
    rep_a = capture_audio_segments(BufferAudioInput(audio_trailing, sample_rate_hz=sr), vad, mode="push_to_talk", duration_s=None)
    assert len(rep_a.segments) == 1
    assert rep_a.flushed_tail is True
    assert rep_a.segments[0].is_complete is True
    assert vad.flush() is None  # repeated flush must not duplicate

    # Case B: mid-speech cut off with zero trailing silence -> flush emits is_complete=False -> rejected by safety
    audio_cut = np.concatenate([_silence(0.2, sr=sr), _speech_wave(0.5, sr=sr)])
    rep_b = capture_audio_segments(BufferAudioInput(audio_cut, sample_rate_hz=sr), vad, mode="push_to_talk", duration_s=None)
    assert len(rep_b.segments) == 1
    assert rep_b.flushed_tail is True
    assert rep_b.segments[0].is_complete is False

    stt = TranscriptionResult("Pick up the", 0.90, "en", is_complete=rep_b.segments[0].is_complete)
    v = CommandValidator().validate(NaturalLanguageCommandParser().parse(stt))
    assert v.valid is False and v.requires_clarification is True


# 9. Push-to-talk capture-window expiration (full duration, queue drain, no premature stop)
def test_9_push_to_talk_capture_window_expiration_and_queue_drain() -> None:
    sr = 16000
    clock = _FakeClock(0.0)
    chunk_samples = 480  # 30ms

    def _split_chunks(arr: np.ndarray) -> list[np.ndarray]:
        return [arr[i : i + chunk_samples] for i in range(0, len(arr), chunk_samples) if len(arr[i : i + chunk_samples]) > 0]

    # First word completes well before duration_s=3.0s, followed by None poll, pause, and second word + queued tail
    schedule: list[tuple[float, np.ndarray | None]] = []
    for c in _split_chunks(_speech_wave(0.45, sr=sr)):
        schedule.append((0.03, c))
    for c in _split_chunks(_silence(0.90, sr=sr)):
        schedule.append((0.03, c))
    schedule.append((0.05, None))  # simulate temporary portaudio poll timeout
    for c in _split_chunks(_speech_wave(0.60, sr=sr)):
        schedule.append((0.03, c))
    # Remaining time until 3.0s expires
    for c in _split_chunks(_silence(1.05, sr=sr)):
        schedule.append((0.03, c))

    # Extra tail chunks sitting in PortAudio queue when stop() runs
    queued_tail = _split_chunks(_silence(0.20, sr=sr))

    src = _QueuedStreamingAudioSource(schedule, queued_on_stop=queued_tail, clock=clock, sample_rate_hz=sr)
    vad = EnergySpectralVAD(_live_vad_cfg())

    rep = capture_audio_segments(src, vad, mode="push_to_talk", duration_s=3.0, clock=clock)
    assert rep.wall_duration_s >= 3.0
    assert len(rep.segments) == 1
    assert rep.segments[0].duration_s >= 1.8
    assert rep.chunks_received > len(schedule) - 5


# 10. Continuous-listening behavior
def test_10_continuous_listening_emits_independently_and_never_merges() -> None:
    sr = 16000
    # Two utterances with 0.9s silence (> 750ms hangover): continuous mode MUST keep them separate!
    audio = np.concatenate(
        [
            _silence(0.2, sr=sr),
            _speech_wave(0.6, sr=sr),
            _silence(0.95, sr=sr),
            _speech_wave(0.6, sr=sr),
            _silence(0.95, sr=sr),
            _speech_wave(0.6, sr=sr),
            _silence(0.95, sr=sr),
        ]
    )
    src = BufferAudioInput(audio, sample_rate_hz=sr, chunk_duration_ms=30)
    vad = EnergySpectralVAD(_live_vad_cfg())
    streamed: list[float] = []
    rep = capture_audio_segments(
        src,
        vad,
        mode="continuous",
        duration_s=None,
        max_segments=2,
        on_segment=lambda seg: streamed.append(seg.duration_s),
    )
    assert len(rep.segments) == 2
    assert len(streamed) == 2
    assert rep.segments[0].end_s <= rep.segments[1].start_s + 1e-6


# 11. Resampling, sample-rate error guard, ASR error codes & confidence, and CLI WAV integration
def test_11_resampling_asr_diagnostics_and_safety_invariants(monkeypatch: pytest.MonkeyPatch, tmp_path: Path) -> None:
    # Exact 30ms resample 44100 Hz (1323 samples) -> 16000 Hz (480 samples)
    t = np.arange(1323, dtype=np.float32) / 44100.0
    sig44 = (0.2 * np.sin(2.0 * np.pi * 300.0 * t)).astype(np.float32)
    out16 = _resample_mono(sig44, 44100, 16000)
    assert out16.dtype == np.float32
    assert len(out16) == 480

    # Sample-rate failure must raise AudioCaptureError cleanly
    fake_sd = types.ModuleType("sounddevice")
    fake_sd.query_hostapis = lambda: [{"name": "ALSA"}]
    fake_sd.query_devices = lambda: [{"name": "BadMic", "max_input_channels": 1, "default_samplerate": 16000.0, "hostapi": 0}]
    fake_sd.default = types.SimpleNamespace(device=[0, 0])

    def _always_fail(**_kwargs):
        raise ValueError("Unsupported sample rate")

    fake_sd.check_input_settings = _always_fail
    monkeypatch.setitem(sys.modules, "sounddevice", fake_sd)

    mic = SoundDeviceAudioInput(sample_rate_hz=16000, chunk_duration_ms=30)
    with pytest.raises(AudioCaptureError, match="No supported input sample rate"):
        mic.start()

    # ASR input validation & confidence calibration
    fw = FasterWhisperRecognizer(local_files_only=True)
    assert fw.transcribe(_speech_wave(0.4), sample_rate_hz=0).error == "invalid_sample_rate"
    bad_nan = _speech_wave(0.4)
    bad_nan[10] = np.nan
    assert fw.transcribe(bad_nan, sample_rate_hz=16000).error == "invalid_audio_non_finite"
    assert fw.transcribe(np.full(8000, 0.05, dtype=np.float32), sample_rate_hz=16000).error == "silent_audio"

    class _MockWhisperModel:
        def __init__(self, segs):
            self._segs = segs

        def transcribe(self, arr, **kwargs):
            del arr, kwargs
            return iter(self._segs), types.SimpleNamespace(language="en")

    # Punctuation-only output rejected as no_speech_decoded
    fw._model = _MockWhisperModel([types.SimpleNamespace(text=".", avg_logprob=-0.4, no_speech_prob=0.1, compression_ratio=1.0)])
    punct_res = fw.transcribe(_speech_wave(0.5), 16000)
    assert punct_res.transcription == "" and punct_res.error == "no_speech_decoded"

    # Realistic clear tiny.en segment scores >= 0.70 and carries diagnostics
    fw._model = _MockWhisperModel(
        [types.SimpleNamespace(text=" Robot, wave your right hand.", avg_logprob=-0.25, no_speech_prob=0.05, compression_ratio=1.1)]
    )
    good_res = fw.transcribe(_speech_wave(1.0, amp=0.04), 16000)
    assert good_res.error is None
    assert good_res.confidence >= 0.70
    assert good_res.diagnostics["gain_applied"] > 1.0
    assert good_res.diagnostics["kept_segment_count"] == 1

    # Ambiguous and low-confidence commands remain rejected by safety validator
    parser = NaturalLanguageCommandParser(min_transcription_confidence=0.65)
    validator = CommandValidator(min_confidence=0.70)
    assert validator.validate(parser.parse(TranscriptionResult("Pick that up.", 0.95, "en"))).valid is False
    assert validator.validate(parser.parse(TranscriptionResult("Wave your right hand.", 0.40, "en"))).valid is False

    # CLI WAV path emits valid JSON with capture telemetry (even when audio is non-speech -> 0 segments)
    wav_path = tmp_path / "silence.wav"
    with wave.open(str(wav_path), "wb") as wf:
        wf.setnchannels(1)
        wf.setsampwidth(2)
        wf.setframerate(16000)
        wf.writeframes(np.zeros(16000, dtype=np.int16).tobytes())

    import listen_and_transcribe

    rc = listen_and_transcribe.main(["--wav", str(wav_path)])
    assert rc == 0


def test_real_local_whisper_model_rejects_noise_and_silence_if_present() -> None:
    model_dir = PROJECT_ROOT / "models" / "whisper-tiny.en"
    if not model_dir.exists():
        pytest.skip("Local models/whisper-tiny.en not present")

    fw = FasterWhisperRecognizer(model_size=str(model_dir), local_files_only=True)
    rng = np.random.default_rng(123)
    noise = rng.normal(0.0, 0.02, size=16000).astype(np.float32)
    res_noise = fw.transcribe(noise, 16000)
    assert res_noise.transcription == ""
    assert res_noise.confidence == 0.0
    assert res_noise.error in ("no_speech_decoded", "no_speech_detected", "hallucination_filtered")
    assert json.loads(json.dumps(res_noise.to_dict()))["error"] == res_noise.error


def test_12_infrasonic_rumble_rejected_and_speech_on_rumble_cleaned() -> None:
    sr = 16000
    t = np.arange(int(2.0 * sr), dtype=np.float32) / float(sr)
    rumble = (0.40 * np.sin(2.0 * np.pi * 6.0 * t) + 0.25 * np.sin(2.0 * np.pi * 19.0 * t)).astype(np.float32)

    # Pure infrasonic rumble -> 0 VAD segments
    vad = EnergySpectralVAD(_live_vad_cfg())
    rep_rumble = capture_audio_segments(
        BufferAudioInput(rumble, sample_rate_hz=sr, chunk_duration_ms=30),
        vad,
        mode="push_to_talk",
        duration_s=None,
    )
    assert len(rep_rumble.segments) == 0

    # Speech superimposed on heavy 6-19 Hz rumble -> 1 clean segment with rumble attenuated
    t_sp = np.arange(int(2.4 * sr), dtype=np.float32) / float(sr)
    rumble2 = (0.40 * np.sin(2.0 * np.pi * 6.0 * t_sp) + 0.25 * np.sin(2.0 * np.pi * 19.0 * t_sp)).astype(np.float32)
    speech = np.concatenate([_silence(0.3, sr=sr), _speech_wave(0.9, sr=sr, amp=0.18), _silence(1.2, sr=sr)])
    mixed = (rumble2 + speech).astype(np.float32)

    rep_mix = capture_audio_segments(
        BufferAudioInput(mixed, sample_rate_hz=sr, chunk_duration_ms=30),
        vad,
        mode="push_to_talk",
        duration_s=None,
    )
    assert len(rep_mix.segments) == 1
    assert rep_mix.segments[0].is_complete is True
    assert float(np.max(np.abs(rep_mix.segments[0].audio))) < 0.35


def test_13_steady_broadband_fan_noise_adapts_and_unlatches() -> None:
    sr = 16000
    rng = np.random.default_rng(99)
    # 5s of steady broadband noise (~0.07 RMS) mimicking loud laptop fan noise in a quiet room
    fan_noise = rng.normal(0.0, 0.07, size=int(5.0 * sr)).astype(np.float32)
    vad = EnergySpectralVAD(_live_vad_cfg())
    rep = capture_audio_segments(
        BufferAudioInput(fan_noise, sample_rate_hz=sr, chunk_duration_ms=30),
        vad,
        mode="push_to_talk",
        duration_s=None,
    )
    # Noise floor must adapt upward and VAD must NOT stay latched for the whole 5s window
    assert rep.noise_floor_rms >= 0.035
    if rep.segments:
        assert all(seg.duration_s < 2.2 for seg in rep.segments)


def test_14_asr_rejects_low_logprob_hallucination() -> None:
    sr = 16000

    class _LowLogprobHallucinatingModel:
        def transcribe(self, arr, **kwargs):
            del arr, kwargs
            segs = [
                types.SimpleNamespace(
                    text=" Thank you for watching.",
                    avg_logprob=-1.4127,
                    no_speech_prob=0.4956,
                    compression_ratio=0.742,
                )
            ]
            return iter(segs), types.SimpleNamespace(language="en")

    fw = FasterWhisperRecognizer(local_files_only=True)
    fw._model = _LowLogprobHallucinatingModel()
    res = fw.transcribe(_speech_wave(1.0, sr=sr), sr)
    assert res.transcription == ""
    assert res.confidence == 0.0
    assert res.error == "low_logprob_filtered"
    assert NaturalLanguageCommandParser().parse(res).status == ParseStatus.INCOMPLETE


def test_15_asr_attenuates_float32_overdrive_without_hard_clipping() -> None:
    sr = 16000
    clean = _speech_wave(1.0, sr=sr, amp=0.50)
    overdrive = (clean * (3.6 / max(float(np.max(np.abs(clean))), 1e-6))).astype(np.float32)
    captured_inputs: list[np.ndarray] = []

    class _InspectingModel:
        def transcribe(self, arr, **kwargs):
            del kwargs
            captured_inputs.append(arr.copy())
            segs = [
                types.SimpleNamespace(
                    text=" Robot, wave your right hand.",
                    avg_logprob=-0.18,
                    no_speech_prob=0.02,
                    compression_ratio=1.15,
                )
            ]
            return iter(segs), types.SimpleNamespace(language="en")

    fw = FasterWhisperRecognizer(local_files_only=True, edge_pad_s=0.0)
    fw._model = _InspectingModel()
    res = fw.transcribe(overdrive, sr)

    assert len(captured_inputs) == 1
    model_in = captured_inputs[0]
    assert float(res.diagnostics["gain_applied"]) < 0.30
    assert float(np.max(np.abs(model_in))) <= 0.86
    expected_hpf = _highpass_filter_mono(overdrive, sr, fw.highpass_cutoff_hz)
    corr = float(np.corrcoef(expected_hpf, model_in)[0, 1])
    assert corr > 0.9999


def test_16_voice_session_throttles_idle_render_callbacks() -> None:
    import io
    from task_manager import VoiceAssistantSession

    sr = 16000
    # 2.4s stream = 80 chunks at 30ms/chunk
    stream = np.concatenate([_silence(0.6, sr=sr), _speech_wave(0.9, sr=sr), _silence(0.9, sr=sr)])
    src = BufferAudioInput(stream, sample_rate_hz=sr, chunk_duration_ms=30)
    vad = EnergySpectralVAD(_live_vad_cfg())
    rec = CallableSpeechRecognizer(lambda _a, _s: TranscriptionResult("Wave your right hand.", 0.95, "en"))

    seen_ticks: list[str] = []
    sess = VoiceAssistantSession(mode="diagnostic", out=io.StringIO())
    turns = sess.run_microphone_loop(
        src,
        vad,
        rec,
        max_commands=1,
        on_idle_tick=lambda st: seen_ticks.append(st),
    )

    assert len(turns) == 1
    assert turns[0].command_accepted is True
    assert len(seen_ticks) < 15
    assert "HEARING SPEECH" in seen_ticks
    assert "TRANSCRIBING" in seen_ticks


def test_17_confidence_calibration_and_live_poll_does_not_flush() -> None:
    import io
    from task_manager import VoiceAssistantSession

    sr = 16000

    class _MockWhisper:
        def __init__(self, segs):
            self._segs = segs

        def transcribe(self, arr, **kwargs):
            del arr, kwargs
            return iter(self._segs), types.SimpleNamespace(language="en")

    fw = FasterWhisperRecognizer(local_files_only=True)

    # Clear tiny.en speech (-0.42 avg_logprob, 0.07 no_speech_prob) >= 0.70 parse gate
    fw._model = _MockWhisper([types.SimpleNamespace(text=" Wave your right hand.", avg_logprob=-0.42, no_speech_prob=0.07, compression_ratio=1.1)])
    res_good = fw.transcribe(_speech_wave(0.9, sr=sr), sr)
    assert res_good.error is None and res_good.confidence >= 0.70

    # Noisy / garbled speech (-0.80 avg_logprob, 0.18 no_speech_prob) < 0.65 STT gate
    fw._model = _MockWhisper([types.SimpleNamespace(text=" And all", avg_logprob=-0.80, no_speech_prob=0.18, compression_ratio=1.0)])
    res_bad = fw.transcribe(_speech_wave(0.9, sr=sr), sr)
    assert res_bad.confidence < 0.65

    # 3x repetition hallucination (compression_ratio=2.4 > 2.3) rejected
    fw._model = _MockWhisper(
        [types.SimpleNamespace(text=" Thank you very much. Thank you very much. Thank you very much.", avg_logprob=-0.35, no_speech_prob=0.10, compression_ratio=2.4)]
    )
    res_rep = fw.transcribe(_speech_wave(0.9, sr=sr), sr)
    assert res_rep.transcription == "" and res_rep.error == "hallucination_filtered"

    # Live SoundDeviceAudioInput poll timeout (None mid-utterance) must NOT flush is_complete=False
    class _FakeLiveMic(SoundDeviceAudioInput):
        def __init__(self, items):
            super().__init__(sample_rate_hz=sr, chunk_duration_ms=30)
            self._items = list(items)
            self._idx = 0

        def start(self) -> None:
            self._running = True

        def stop(self) -> None:
            self._running = False

        def read_chunk(self, timeout_s: float = 0.25):
            del timeout_s
            if self._idx >= len(self._items):
                return None
            item = self._items[self._idx]
            self._idx += 1
            return item

    ts = 0.0
    items: list[AudioChunk | None] = []
    for arr in [_silence(0.2, sr=sr), _speech_wave(0.45, sr=sr)]:
        for i in range(0, len(arr), 480):
            seg_c = arr[i : i + 480]
            items.append(AudioChunk(samples=seg_c, sample_rate_hz=sr, timestamp_s=ts))
            ts += len(seg_c) / float(sr)
    items.append(None)  # simulated PortAudio poll timeout mid-speech!
    for arr in [_speech_wave(0.45, sr=sr), _silence(1.0, sr=sr)]:
        for i in range(0, len(arr), 480):
            seg_c = arr[i : i + 480]
            items.append(AudioChunk(samples=seg_c, sample_rate_hz=sr, timestamp_s=ts))
            ts += len(seg_c) / float(sr)

    live_mic = _FakeLiveMic(items)
    vad = EnergySpectralVAD(_live_vad_cfg())
    rec = CallableSpeechRecognizer(lambda _a, _s: TranscriptionResult("Wave your right hand.", 0.90, "en"))
    sess = VoiceAssistantSession(mode="diagnostic", out=io.StringIO())
    turns = sess.run_microphone_loop(live_mic, vad, rec, max_commands=1)
    assert len(turns) == 1
    assert turns[0].command_accepted is True
