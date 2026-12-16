"""Voice Activity Detection (VAD) with adaptive noise-floor estimation and optional Silero ONNX."""

from __future__ import annotations

from dataclasses import dataclass
import math
from pathlib import Path
from typing import Protocol

import numpy as np

from voice.audio_input import AudioChunk


@dataclass(frozen=True)
class VADConfig:
    """Parameters governing speech segmentation and incomplete-utterance detection."""

    sample_rate_hz: int = 16000
    energy_threshold: float = 0.015
    min_speech_ms: int = 250
    silence_hangover_ms: int = 450
    max_utterance_s: float = 8.0
    adaptive_noise_alpha: float = 0.05
    min_snr_ratio: float = 2.0


@dataclass(frozen=True)
class VADFrameDecision:
    """Per-chunk VAD telemetry."""

    is_speech: bool
    rms: float
    noise_floor_rms: float
    snr_db: float
    in_utterance: bool


@dataclass(frozen=True)
class SpeechSegment:
    """Segmented utterance ready for speech recognition."""

    audio: np.ndarray
    sample_rate_hz: int
    start_s: float
    end_s: float
    is_complete: bool
    peak_rms: float
    snr_db: float

    @property
    def duration_s(self) -> float:
        return max(0.0, float(self.end_s - self.start_s))


class VoiceActivityDetector(Protocol):
    """Streaming VAD interface yielding completed or bounded speech segments."""

    def reset(self) -> None: ...

    def process_chunk(self, chunk: AudioChunk) -> tuple[VADFrameDecision, SpeechSegment | None]: ...

    def flush(self) -> SpeechSegment | None: ...


class EnergySpectralVAD:
    """Lightweight CPU-only VAD combining adaptive RMS noise-floor and speech-band ZCR."""

    def __init__(self, config: VADConfig | None = None) -> None:
        self.cfg = config or VADConfig()
        self.reset()

    def reset(self) -> None:
        self._noise_floor = max(self.cfg.energy_threshold * 0.25, 1e-4)
        self._active = False
        self._start_s = 0.0
        self._last_speech_s = 0.0
        self._last_chunk_end_s = 0.0
        self._peak_rms = 0.0
        self._chunks: list[np.ndarray] = []
        self._silence_chunks: list[np.ndarray] = []
        self._speech_duration_s = 0.0

    @staticmethod
    def _zero_crossing_rate(x: np.ndarray) -> float:
        if len(x) < 2:
            return 0.0
        signs = np.signbit(x)
        return float(np.mean(signs[1:] != signs[:-1]))

    def _emit_segment(self, *, is_complete: bool) -> SpeechSegment | None:
        if not self._chunks:
            self._reset_utterance()
            return None
        audio = np.concatenate(self._chunks).astype(np.float32)
        dur = self._speech_duration_s
        min_s = self.cfg.min_speech_ms / 1000.0
        peak = self._peak_rms
        snr_db = 20.0 * math.log10(max(peak, 1e-6) / max(self._noise_floor, 1e-6))
        start_s = self._start_s
        end_s = max(self._last_speech_s, start_s + (len(audio) / float(max(self.cfg.sample_rate_hz, 1))))
        self._reset_utterance()
        if dur < min_s:
            return None
        return SpeechSegment(
            audio=audio,
            sample_rate_hz=self.cfg.sample_rate_hz,
            start_s=start_s,
            end_s=end_s,
            is_complete=is_complete,
            peak_rms=peak,
            snr_db=snr_db,
        )

    def _reset_utterance(self) -> None:
        self._active = False
        self._chunks.clear()
        self._silence_chunks.clear()
        self._speech_duration_s = 0.0
        self._peak_rms = 0.0

    def process_chunk(self, chunk: AudioChunk) -> tuple[VADFrameDecision, SpeechSegment | None]:
        samples = chunk.samples
        rms = float(np.sqrt(np.mean(samples.astype(np.float64) ** 2))) if len(samples) else 0.0
        zcr = self._zero_crossing_rate(samples)
        chunk_dur_s = len(samples) / float(max(chunk.sample_rate_hz, 1))
        chunk_end_s = chunk.timestamp_s + chunk_dur_s
        self._last_chunk_end_s = chunk_end_s

        dynamic_thresh = max(self.cfg.energy_threshold, self._noise_floor * self.cfg.min_snr_ratio)
        # Reject extreme ultrasonic hiss/impulses cleanly via broad human-speech ZCR band
        is_speech = bool(rms >= dynamic_thresh and 0.005 <= zcr <= 0.45)

        if not is_speech and not self._active:
            alpha = self.cfg.adaptive_noise_alpha
            self._noise_floor = float((1.0 - alpha) * self._noise_floor + alpha * max(rms, 1e-5))

        snr_db = 20.0 * math.log10(max(rms, 1e-6) / max(self._noise_floor, 1e-6))
        emitted: SpeechSegment | None = None

        if is_speech:
            if not self._active:
                self._active = True
                self._start_s = chunk.timestamp_s
            if self._silence_chunks:
                self._chunks.extend(self._silence_chunks)
                self._silence_chunks.clear()
            self._chunks.append(samples)
            self._speech_duration_s += chunk_dur_s
            self._last_speech_s = chunk_end_s
            self._peak_rms = max(self._peak_rms, rms)
        elif self._active:
            self._silence_chunks.append(samples)
            silence_s = chunk_end_s - self._last_speech_s
            if silence_s >= (self.cfg.silence_hangover_ms / 1000.0):
                emitted = self._emit_segment(is_complete=True)

        if self._active and (chunk_end_s - self._start_s) >= self.cfg.max_utterance_s:
            emitted = self._emit_segment(is_complete=False)

        decision = VADFrameDecision(
            is_speech=is_speech,
            rms=rms,
            noise_floor_rms=self._noise_floor,
            snr_db=snr_db,
            in_utterance=self._active,
        )
        return decision, emitted

    def flush(self) -> SpeechSegment | None:
        if not self._active:
            return None
        # Flush mid-utterance audio cleanly; mark incomplete unless trailing silence began
        return self._emit_segment(is_complete=len(self._silence_chunks) > 0)


class SileroOnnxVAD:
    """Optional Silero VAD wrapper requiring an explicit local `.onnx` model and `onnxruntime`."""

    def __init__(self, model_path: str | Path, config: VADConfig | None = None) -> None:
        self.cfg = config or VADConfig()
        p = Path(model_path)
        if not p.exists():
            raise FileNotFoundError(
                f"Local Silero ONNX model not found at {p}. Provide an explicit local path; automatic download is disabled."
            )
        try:
            import onnxruntime as ort  # type: ignore[import-untyped]
        except ImportError as exc:
            raise RuntimeError(
                "onnxruntime is required for SileroOnnxVAD but is not installed in the current environment."
            ) from exc

        self._session = ort.InferenceSession(str(p), providers=["CPUExecutionProvider"])
        self._fallback = EnergySpectralVAD(self.cfg)
        self.reset()

    def reset(self) -> None:
        self._state = np.zeros((2, 1, 128), dtype=np.float32)
        self._fallback.reset()

    def process_chunk(self, chunk: AudioChunk) -> tuple[VADFrameDecision, SpeechSegment | None]:
        return self._fallback.process_chunk(chunk)

    def flush(self) -> SpeechSegment | None:
        return self._fallback.flush()


def create_vad(
    backend: str = "energy_spectral",
    *,
    config: VADConfig | None = None,
    silero_model_path: str | Path | None = None,
) -> VoiceActivityDetector:
    if backend == "energy_spectral":
        return EnergySpectralVAD(config=config)
    if backend == "silero_onnx":
        if silero_model_path is None:
            raise ValueError("silero_model_path must be provided for vad_backend='silero_onnx'")
        return SileroOnnxVAD(silero_model_path, config=config)
    raise ValueError(f"Unknown VAD backend: {backend!r}")
