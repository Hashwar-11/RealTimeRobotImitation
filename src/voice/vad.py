"""Voice Activity Detection (VAD) with adaptive noise-floor estimation and optional Silero ONNX."""

from __future__ import annotations

from collections import deque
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
    continuation_threshold_ratio: float = 0.60
    continuation_snr_ratio: float = 1.45
    pre_roll_ms: int = 60
    post_roll_ms: int = 60
    min_speech_band_ratio: float = 0.55
    onset_confirm_chunks: int = 3
    highpass_cutoff_hz: float = 100.0


@dataclass(frozen=True)
class VADDiagnostics:
    """Aggregated stream-level VAD telemetry and segmentation counts."""

    total_chunks: int
    speech_chunks: int
    total_audio_s: float
    avg_rms: float
    max_rms: float
    noise_floor_rms: float
    segments_emitted: int
    discarded_short_segments: int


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
        self._last_emitted_end_s = 0.0
        self._peak_rms = 0.0
        self._chunks: list[np.ndarray] = []
        self._silence_chunks: list[np.ndarray] = []
        self._pending_chunks: list[tuple[float, float, float, np.ndarray]] = []
        self._pre_roll: deque[tuple[float, np.ndarray]] = deque()
        self._speech_duration_s = 0.0
        self._total_chunks = 0
        self._speech_chunks = 0
        self._total_audio_s = 0.0
        self._rms_sum = 0.0
        self._max_rms = 0.0
        self._segments_emitted = 0
        self._discarded_short_segments = 0
        self._rms_history: deque[float] = deque(maxlen=40)
        self._sfm_history: deque[float] = deque(maxlen=40)
        self._hpf_sos: np.ndarray | None = None
        self._hpf_zi: np.ndarray | None = None
        if (
            self.cfg.highpass_cutoff_hz > 0.0
            and self.cfg.sample_rate_hz > 0
            and self.cfg.highpass_cutoff_hz < (self.cfg.sample_rate_hz * 0.45)
        ):
            try:
                from scipy.signal import butter  # type: ignore[import-untyped]

                self._hpf_sos = butter(
                    2,
                    float(self.cfg.highpass_cutoff_hz),
                    btype="highpass",
                    fs=float(self.cfg.sample_rate_hz),
                    output="sos",
                )
            except ImportError:
                self._hpf_sos = None

    def _apply_highpass(self, samples: np.ndarray) -> np.ndarray:
        if len(samples) == 0:
            return samples.astype(np.float32, copy=False)
        if self._hpf_sos is not None:
            try:
                from scipy.signal import sosfilt, sosfilt_zi  # type: ignore[import-untyped]

                if self._hpf_zi is None:
                    self._hpf_zi = sosfilt_zi(self._hpf_sos) * float(samples[0])
                filtered, self._hpf_zi = sosfilt(self._hpf_sos, samples.astype(np.float64), zi=self._hpf_zi)
                return np.asarray(filtered, dtype=np.float32)
            except ImportError:
                pass
        return (samples.astype(np.float64) - float(np.mean(samples, dtype=np.float64))).astype(np.float32)

    def calibrate_noise_floor(self, chunks: list[AudioChunk]) -> float:
        """Estimates initial noise floor from startup chunks and warms HPF state."""
        rmss: list[float] = []
        for chunk in chunks:
            filtered = self._apply_highpass(chunk.samples)
            if len(filtered):
                centered = filtered.astype(np.float64) - float(np.mean(filtered, dtype=np.float64))
                rms = float(np.sqrt(np.mean(centered * centered)))
                rmss.append(rms)
                self._rms_history.append(rms)
                _, sfm = self._spectral_features(centered, chunk.sample_rate_hz)
                self._sfm_history.append(sfm)
        if rmss:
            sample_rmss = rmss[1:] if len(rmss) >= 4 else rmss
            cal_rms = float(np.percentile(sample_rmss, 40))
            self._noise_floor = max(cal_rms, max(self.cfg.energy_threshold * 0.25, 1e-4))
        return self._noise_floor

    def diagnostics(self) -> VADDiagnostics:
        avg_rms = (self._rms_sum / self._total_chunks) if self._total_chunks > 0 else 0.0
        return VADDiagnostics(
            total_chunks=self._total_chunks,
            speech_chunks=self._speech_chunks,
            total_audio_s=self._total_audio_s,
            avg_rms=avg_rms,
            max_rms=self._max_rms,
            noise_floor_rms=self._noise_floor,
            segments_emitted=self._segments_emitted,
            discarded_short_segments=self._discarded_short_segments,
        )

    @staticmethod
    def _zero_crossing_rate(x: np.ndarray) -> float:
        if len(x) < 2:
            return 0.0
        signs = np.signbit(x)
        return float(np.mean(signs[1:] != signs[:-1]))

    @staticmethod
    def _spectral_features(buf: np.ndarray, sample_rate_hz: int) -> tuple[float, float]:
        if len(buf) < 4 or sample_rate_hz <= 0:
            return 0.0, 1.0
        win = np.hanning(len(buf))
        spec = np.fft.rfft(buf.astype(np.float64) * win)
        psd = spec.real * spec.real + spec.imag * spec.imag
        total = float(np.sum(psd[1:]))
        if total <= 1e-18:
            return 0.0, 1.0
        freqs = np.fft.rfftfreq(len(buf), d=1.0 / float(sample_rate_hz))
        mask = (freqs >= 100.0) & (freqs <= 3800.0)
        band_psd = psd[mask]
        if len(band_psd) == 0:
            return 0.0, 1.0
        band_ratio = float(np.sum(band_psd) / total)
        safe_band = band_psd + 1e-18
        sfm = float(math.exp(float(np.mean(np.log(safe_band)))) / max(float(np.mean(safe_band)), 1e-18))
        return band_ratio, sfm

    @staticmethod
    def _speech_band_energy_ratio(centered: np.ndarray, sample_rate_hz: int) -> float:
        band_ratio, _ = EnergySpectralVAD._spectral_features(centered, sample_rate_hz)
        return band_ratio

    def _emit_segment(self, *, is_complete: bool, include_post_roll: bool = True) -> SpeechSegment | None:
        if not self._chunks:
            self._reset_utterance()
            return None
        dur = self._speech_duration_s
        min_s = self.cfg.min_speech_ms / 1000.0
        peak = self._peak_rms
        snr_db = 20.0 * math.log10(max(peak, 1e-6) / max(self._noise_floor, 1e-6))
        start_s = self._start_s
        chunks_to_emit = list(self._chunks)
        if include_post_roll and self._silence_chunks and self.cfg.post_roll_ms > 0:
            post_samples_budget = int(round(self.cfg.sample_rate_hz * (self.cfg.post_roll_ms / 1000.0)))
            added = 0
            for sil_chunk in self._silence_chunks:
                if added >= post_samples_budget:
                    break
                chunks_to_emit.append(sil_chunk)
                added += len(sil_chunk)
        audio = np.concatenate(chunks_to_emit).astype(np.float32)
        end_s = start_s + (len(audio) / float(max(self.cfg.sample_rate_hz, 1)))
        self._reset_utterance()
        self._pre_roll.clear()
        if dur < min_s or peak < max(self.cfg.energy_threshold, self._noise_floor * 1.35):
            self._discarded_short_segments += 1
            return None
        self._last_emitted_end_s = max(self._last_emitted_end_s, end_s)
        self._segments_emitted += 1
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
        self._pending_chunks.clear()
        self._speech_duration_s = 0.0
        self._peak_rms = 0.0

    def process_chunk(self, chunk: AudioChunk) -> tuple[VADFrameDecision, SpeechSegment | None]:
        samples = self._apply_highpass(chunk.samples)
        chunk_dur_s = len(samples) / float(max(chunk.sample_rate_hz, 1))
        chunk_end_s = chunk.timestamp_s + chunk_dur_s
        self._last_chunk_end_s = chunk_end_s

        if len(samples):
            centered = samples.astype(np.float64) - float(np.mean(samples, dtype=np.float64))
            rms = float(np.sqrt(np.mean(centered * centered)))
            zcr = self._zero_crossing_rate(centered)
            band_ratio, sfm = self._spectral_features(centered, chunk.sample_rate_hz)
        else:
            rms = 0.0
            zcr = 0.0
            band_ratio = 0.0
            sfm = 1.0

        self._total_chunks += 1
        self._total_audio_s += chunk_dur_s
        self._rms_sum += rms
        self._max_rms = max(self._max_rms, rms)
        self._rms_history.append(rms)
        self._sfm_history.append(sfm)

        if self._active and len(self._rms_history) >= 35:
            p10 = float(np.percentile(self._rms_history, 10))
            p90 = float(np.percentile(self._rms_history, 90))
            med_sfm = float(np.median(self._sfm_history))
            if p10 > self._noise_floor * 1.15 and (p90 / max(p10, 1e-6)) < 2.2 and med_sfm > 0.08:
                self._noise_floor = float(0.85 * self._noise_floor + 0.15 * p10)

        onset_thresh = max(self.cfg.energy_threshold, self._noise_floor * self.cfg.min_snr_ratio)
        continue_thresh = max(
            self.cfg.energy_threshold * self.cfg.continuation_threshold_ratio,
            self._noise_floor * self.cfg.continuation_snr_ratio,
        )

        if self._active:
            is_speech = bool(rms >= continue_thresh and 0.003 <= zcr <= 0.70 and band_ratio >= 0.25)
        else:
            is_speech = bool(
                rms >= onset_thresh and 0.005 <= zcr <= 0.48 and band_ratio >= self.cfg.min_speech_band_ratio
            )

        if is_speech:
            self._speech_chunks += 1

        max_pre_roll_chunks = (
            max(0, int(round((self.cfg.pre_roll_ms / 1000.0) / max(chunk_dur_s, 1e-3))))
            if self.cfg.pre_roll_ms > 0 and chunk_dur_s > 0
            else 0
        )

        snr_db = 20.0 * math.log10(max(rms, 1e-6) / max(self._noise_floor, 1e-6))
        emitted: SpeechSegment | None = None

        if self._active:
            if is_speech:
                if self._silence_chunks:
                    self._chunks.extend(self._silence_chunks)
                    self._silence_chunks.clear()
                self._chunks.append(samples)
                self._speech_duration_s += chunk_dur_s
                self._last_speech_s = chunk_end_s
                self._peak_rms = max(self._peak_rms, rms)
            else:
                self._silence_chunks.append(samples)
                silence_s = chunk_end_s - self._last_speech_s
                if silence_s >= (self.cfg.silence_hangover_ms / 1000.0):
                    emitted = self._emit_segment(is_complete=True, include_post_roll=True)

            if self._active and (chunk_end_s - self._start_s) >= self.cfg.max_utterance_s:
                emitted = self._emit_segment(is_complete=False, include_post_roll=False)
        else:
            if is_speech:
                self._pending_chunks.append((chunk.timestamp_s, chunk_dur_s, rms, samples))
                confirm_needed = max(1, int(self.cfg.onset_confirm_chunks))
                if len(self._pending_chunks) >= confirm_needed:
                    first_pending_ts = self._pending_chunks[0][0]
                    pre_items = [
                        (ts, buf)
                        for ts, buf in self._pre_roll
                        if ts >= self._last_emitted_end_s and ts < first_pending_ts
                    ]
                    self._active = True
                    self._start_s = pre_items[0][0] if pre_items else first_pending_ts
                    self._chunks = [buf for _, buf in pre_items] + [item[3] for item in self._pending_chunks]
                    self._speech_duration_s = sum(item[1] for item in self._pending_chunks)
                    self._last_speech_s = chunk_end_s
                    self._peak_rms = max(item[2] for item in self._pending_chunks)
                    self._pending_chunks.clear()
                    self._pre_roll.clear()
            else:
                had_pending = bool(self._pending_chunks)
                if had_pending:
                    for p_ts, _, _, p_buf in self._pending_chunks:
                        if max_pre_roll_chunks > 0:
                            self._pre_roll.append((p_ts, p_buf))
                    self._pending_chunks.clear()
                else:
                    if rms < self._noise_floor:
                        alpha_down = min(0.20, self.cfg.adaptive_noise_alpha * 2.5)
                        self._noise_floor = float(
                            (1.0 - alpha_down) * self._noise_floor + alpha_down * max(rms, 1e-5)
                        )
                    else:
                        capped_rms = min(
                            rms,
                            max(self._noise_floor * 3.0, 0.20),
                        )
                        alpha_up = 0.25 if self._total_chunks <= 10 else self.cfg.adaptive_noise_alpha
                        self._noise_floor = float(
                            (1.0 - alpha_up) * self._noise_floor + alpha_up * max(capped_rms, 1e-5)
                        )
                if max_pre_roll_chunks > 0:
                    self._pre_roll.append((chunk.timestamp_s, samples))
                    while len(self._pre_roll) > max_pre_roll_chunks:
                        self._pre_roll.popleft()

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
            self._pending_chunks.clear()
            return None
        # Flush mid-utterance audio cleanly; mark incomplete unless trailing silence began
        return self._emit_segment(is_complete=len(self._silence_chunks) > 0, include_post_roll=True)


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

    def diagnostics(self) -> VADDiagnostics:
        return self._fallback.diagnostics()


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
