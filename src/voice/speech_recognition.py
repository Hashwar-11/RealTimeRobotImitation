"""Lightweight CPU-friendly speech recognition returning structured transcription results."""

from __future__ import annotations

from dataclasses import dataclass, field
import importlib.util
import math
import time
from typing import Callable, Protocol

import numpy as np

from voice.audio_input import _highpass_filter_mono, _resample_mono


@dataclass(frozen=True)
class TranscriptionResult:
    """Structured speech-to-text output; never dispatches motor commands directly."""

    transcription: str
    confidence: float
    language: str
    duration_s: float = 0.0
    is_complete: bool = True
    backend: str = ""
    latency_ms: float = 0.0
    error: str | None = None
    diagnostics: dict[str, object] = field(default_factory=dict)

    def to_dict(self) -> dict[str, object]:
        return {
            "transcription": self.transcription,
            "confidence": round(float(self.confidence), 4),
            "language": self.language,
            "duration_s": round(float(self.duration_s), 3),
            "is_complete": bool(self.is_complete),
            "backend": self.backend,
            "latency_ms": round(float(self.latency_ms), 2),
            "error": self.error,
            "diagnostics": dict(self.diagnostics),
        }


@dataclass(frozen=True)
class ASRAvailability:
    """Explicit readiness check for Faster Whisper package and local CTranslate2 model files."""

    available: bool
    package_installed: bool
    model_available: bool
    model_size: str
    device: str
    compute_type: str
    reason: str
    install_command: str = ".venv/bin/pip install faster-whisper"
    model_instructions: str = ""


class SpeechRecognizer(Protocol):
    """Abstract STT backend converting audio segments into `TranscriptionResult`."""

    def transcribe(
        self,
        audio: np.ndarray,
        sample_rate_hz: int = 16000,
        *,
        is_complete: bool = True,
    ) -> TranscriptionResult: ...


class FasterWhisperRecognizer:
    """Lazy-loading `faster-whisper` CPU int8 recognizer with offline cache safety."""

    def __init__(
        self,
        *,
        model_size: str = "tiny.en",
        device: str = "cpu",
        compute_type: str = "int8",
        language: str | None = "en",
        local_files_only: bool = True,
        download_root: str | None = None,
        cpu_threads: int = 2,
        beam_size: int = 2,
        min_audio_duration_s: float = 0.10,
        min_audio_rms: float = 1e-4,
        edge_pad_s: float = 0.15,
        max_no_speech_prob: float = 0.80,
        max_compression_ratio: float = 2.3,
        target_peak: float = 0.60,
        max_gain: float = 4.0,
        highpass_cutoff_hz: float = 100.0,
        min_avg_logprob: float = -1.15,
    ) -> None:
        self.model_size = model_size
        self.device = device
        self.compute_type = compute_type
        self.language = language
        self.local_files_only = bool(local_files_only)
        self.download_root = download_root
        self.cpu_threads = max(1, int(cpu_threads))
        self.beam_size = max(1, int(beam_size))
        self.min_audio_duration_s = max(0.0, float(min_audio_duration_s))
        self.min_audio_rms = max(0.0, float(min_audio_rms))
        self.edge_pad_s = max(0.0, float(edge_pad_s))
        self.max_no_speech_prob = float(max_no_speech_prob)
        self.max_compression_ratio = float(max_compression_ratio)
        self.target_peak = float(target_peak)
        self.max_gain = max(1.0, float(max_gain))
        self.highpass_cutoff_hz = float(highpass_cutoff_hz)
        self.min_avg_logprob = float(min_avg_logprob)
        self._model: object | None = None

    def check_availability(self) -> ASRAvailability:
        """Checks Faster Whisper package and local model availability without auto-downloading."""
        model_hint = (
            f"Place or download the lightweight `{self.model_size}` CTranslate2 Whisper model locally "
            "(for CPU int8 on 8 GB RAM), e.g. using `--model-dir /path/to/whisper-tiny.en` or offline cache:\n"
            "  .venv/bin/python -c \"from faster_whisper import WhisperModel; "
            f"WhisperModel('{self.model_size}', device='{self.device}', compute_type='{self.compute_type}')\""
        )
        if importlib.util.find_spec("faster_whisper") is None:
            return ASRAvailability(
                available=False,
                package_installed=False,
                model_available=False,
                model_size=self.model_size,
                device=self.device,
                compute_type=self.compute_type,
                reason="faster-whisper is not installed in `.venv`.",
                install_command=".venv/bin/pip install faster-whisper",
                model_instructions=model_hint,
            )
        try:
            self._ensure_model()
        except Exception as exc:
            return ASRAvailability(
                available=False,
                package_installed=True,
                model_available=False,
                model_size=self.model_size,
                device=self.device,
                compute_type=self.compute_type,
                reason=f"Local Faster Whisper model {self.model_size!r} is unavailable: {exc}",
                install_command=".venv/bin/pip install faster-whisper",
                model_instructions=model_hint,
            )
        return ASRAvailability(
            available=True,
            package_installed=True,
            model_available=True,
            model_size=self.model_size,
            device=self.device,
            compute_type=self.compute_type,
            reason=f"faster_whisper:{self.model_size} ready (device={self.device}, compute={self.compute_type})",
            install_command=".venv/bin/pip install faster-whisper",
            model_instructions=model_hint,
        )

    def _ensure_model(self) -> object:
        if self._model is not None:
            return self._model
        try:
            from faster_whisper import WhisperModel  # type: ignore[import-untyped]
        except ImportError as exc:
            raise RuntimeError(
                "faster-whisper is not installed in the active environment. "
                "Install it locally or use a local model/text replay test."
            ) from exc

        try:
            self._model = WhisperModel(
                self.model_size,
                device=self.device,
                compute_type=self.compute_type,
                cpu_threads=self.cpu_threads,
                download_root=self.download_root,
                local_files_only=self.local_files_only,
            )
        except Exception as exc:
            raise RuntimeError(
                f"Failed to load faster-whisper model {self.model_size!r} "
                f"(local_files_only={self.local_files_only}): {exc}"
            ) from exc
        return self._model

    def transcribe(
        self,
        audio: np.ndarray,
        sample_rate_hz: int = 16000,
        *,
        is_complete: bool = True,
    ) -> TranscriptionResult:
        t0 = time.perf_counter()
        lang_out = self.language or "en"
        if sample_rate_hz <= 0:
            return TranscriptionResult(
                transcription="",
                confidence=0.0,
                language=lang_out,
                duration_s=0.0,
                is_complete=False,
                backend="faster_whisper",
                latency_ms=0.0,
                error="invalid_sample_rate",
                diagnostics={"sample_rate_in_hz": int(sample_rate_hz)},
            )

        arr = np.asarray(audio, dtype=np.float32).reshape(-1)
        if len(arr) == 0:
            return TranscriptionResult(
                transcription="",
                confidence=0.0,
                language=lang_out,
                duration_s=0.0,
                is_complete=False,
                backend="faster_whisper",
                latency_ms=0.0,
                error="empty_audio",
                diagnostics={"sample_rate_in_hz": int(sample_rate_hz)},
            )

        if not bool(np.all(np.isfinite(arr))):
            return TranscriptionResult(
                transcription="",
                confidence=0.0,
                language=lang_out,
                duration_s=len(arr) / float(sample_rate_hz),
                is_complete=False,
                backend="faster_whisper",
                latency_ms=0.0,
                error="invalid_audio_non_finite",
                diagnostics={"sample_rate_in_hz": int(sample_rate_hz)},
            )

        dur_s = len(arr) / float(sample_rate_hz)
        if dur_s < self.min_audio_duration_s:
            return TranscriptionResult(
                transcription="",
                confidence=0.0,
                language=lang_out,
                duration_s=dur_s,
                is_complete=False,
                backend="faster_whisper",
                latency_ms=(time.perf_counter() - t0) * 1000.0,
                error="audio_too_short",
                diagnostics={"sample_rate_in_hz": int(sample_rate_hz)},
            )

        # Remove DC bias and infrasonic rumble before RMS/normalization/Whisper
        arr = _highpass_filter_mono(arr, sample_rate_hz, self.highpass_cutoff_hz)
        audio_rms = float(np.sqrt(np.mean(arr.astype(np.float64) ** 2)))
        audio_peak = float(np.max(np.abs(arr)))

        if audio_rms < self.min_audio_rms:
            return TranscriptionResult(
                transcription="",
                confidence=0.0,
                language=lang_out,
                duration_s=dur_s,
                is_complete=False,
                backend="faster_whisper",
                latency_ms=(time.perf_counter() - t0) * 1000.0,
                error="silent_audio",
                diagnostics={
                    "audio_rms": round(audio_rms, 6),
                    "audio_peak": round(audio_peak, 6),
                    "sample_rate_in_hz": int(sample_rate_hz),
                },
            )

        if sample_rate_hz != 16000:
            arr = _resample_mono(arr, sample_rate_hz, 16000)

        post_peak = float(np.max(np.abs(arr))) if len(arr) else 0.0
        gain_applied = 1.0
        if post_peak > 0.95:
            # Attenuate float32 overdrive cleanly instead of hard-clipping speech peaks.
            gain_applied = 0.85 / post_peak
            arr = (arr * gain_applied).astype(np.float32, copy=False)
        elif 0.02 <= post_peak < 0.45:
            gain_applied = min(self.target_peak / post_peak, self.max_gain)
            arr = (arr * gain_applied).astype(np.float32, copy=False)
        arr = np.clip(arr, -1.0, 1.0).astype(np.float32, copy=False)

        pad_samples = int(round(self.edge_pad_s * 16000.0))
        if pad_samples > 0:
            pad = np.zeros(pad_samples, dtype=np.float32)
            model_input = np.concatenate([pad, arr, pad]).astype(np.float32, copy=False)
        else:
            model_input = arr
        padded_duration_s = len(model_input) / 16000.0

        model = self._ensure_model()
        lang_arg = self.language if self.language else None
        try:
            segments, info = model.transcribe(  # type: ignore[attr-defined]
                model_input,
                language=lang_arg,
                beam_size=self.beam_size,
                temperature=(0.0, 0.2),
                condition_on_previous_text=False,
                no_speech_threshold=0.6,
                log_prob_threshold=-1.0,
                compression_ratio_threshold=2.4,
                vad_filter=False,
            )
            raw_segs = list(segments)
        except Exception as exc:
            return TranscriptionResult(
                transcription="",
                confidence=0.0,
                language=lang_out,
                duration_s=dur_s,
                is_complete=False,
                backend="faster_whisper",
                latency_ms=(time.perf_counter() - t0) * 1000.0,
                error=f"decode_error:{exc}",
                diagnostics={
                    "audio_rms": round(audio_rms, 6),
                    "audio_peak": round(audio_peak, 6),
                    "gain_applied": round(gain_applied, 3),
                    "sample_rate_in_hz": int(sample_rate_hz),
                    "padded_duration_s": round(padded_duration_s, 3),
                },
            )

        kept_segs: list[object] = []
        kept_texts: list[str] = []
        filtered_hallucination = False
        filtered_no_speech = False
        filtered_low_logprob = False

        for s in raw_segs:
            seg_text = str(getattr(s, "text", "") or "").strip()
            if not seg_text or not any(ch.isalnum() for ch in seg_text):
                continue
            nsp = float(getattr(s, "no_speech_prob", 0.0))
            cr = float(getattr(s, "compression_ratio", 1.0))
            lp = float(getattr(s, "avg_logprob", -2.0))
            if cr > self.max_compression_ratio:
                filtered_hallucination = True
                continue
            if nsp >= self.max_no_speech_prob or (nsp >= 0.60 and lp < -0.75):
                filtered_no_speech = True
                continue
            if lp < self.min_avg_logprob:
                filtered_low_logprob = True
                continue
            kept_segs.append(s)
            kept_texts.append(seg_text)

        text = " ".join(kept_texts).strip()
        det_lang = str(getattr(info, "language", None) or lang_out)
        raw_lps = [float(getattr(s, "avg_logprob", -2.0)) for s in raw_segs]
        raw_nsps = [float(getattr(s, "no_speech_prob", 0.0)) for s in raw_segs]
        raw_crs = [float(getattr(s, "compression_ratio", 1.0)) for s in raw_segs]

        if kept_segs and text:
            weights = [max(1, len(t)) for t in kept_texts]
            total_w = float(sum(weights))
            avg_lp = sum(w * float(getattr(s, "avg_logprob", -2.0)) for w, s in zip(weights, kept_segs)) / total_w
            avg_nsp = sum(w * float(getattr(s, "no_speech_prob", 0.0)) for w, s in zip(weights, kept_segs)) / total_w
            max_cr = max(float(getattr(s, "compression_ratio", 1.0)) for s in kept_segs)
            token_score = float(np.clip(math.exp(avg_lp * 0.50), 0.0, 1.0))
            speech_p = float(np.clip(1.0 - avg_nsp, 0.0, 1.0))
            conf = float(np.clip(token_score * speech_p, 0.0, 1.0))
            error_msg: str | None = None
        else:
            avg_lp = float(np.mean(raw_lps)) if raw_lps else None  # type: ignore[assignment]
            avg_nsp = float(np.mean(raw_nsps)) if raw_nsps else None  # type: ignore[assignment]
            max_cr = max(raw_crs) if raw_crs else None  # type: ignore[assignment]
            conf = 0.0
            if filtered_hallucination:
                error_msg = "hallucination_filtered"
            elif filtered_no_speech:
                error_msg = "no_speech_detected"
            elif filtered_low_logprob:
                error_msg = "low_logprob_filtered"
            else:
                error_msg = "no_speech_decoded"

        latency_ms = (time.perf_counter() - t0) * 1000.0
        diag: dict[str, object] = {
            "audio_rms": round(audio_rms, 6),
            "audio_peak": round(audio_peak, 6),
            "gain_applied": round(gain_applied, 3),
            "sample_rate_in_hz": int(sample_rate_hz),
            "padded_duration_s": round(padded_duration_s, 3),
            "raw_segment_count": len(raw_segs),
            "kept_segment_count": len(kept_segs),
            "avg_logprob": round(avg_lp, 4) if avg_lp is not None else None,
            "no_speech_prob": round(avg_nsp, 4) if avg_nsp is not None else None,
            "compression_ratio": round(max_cr, 3) if max_cr is not None else None,
        }
        return TranscriptionResult(
            transcription=text,
            confidence=conf if text else 0.0,
            language=det_lang,
            duration_s=dur_s,
            is_complete=is_complete and bool(text),
            backend="faster_whisper",
            latency_ms=latency_ms,
            error=error_msg,
            diagnostics=diag,
        )


class CallableSpeechRecognizer:
    """Explicit callable adapter for deterministic offline replay tests (not live ASR)."""

    def __init__(
        self,
        fn: Callable[[np.ndarray, int], TranscriptionResult],
        *,
        backend_name: str = "callable_replay",
    ) -> None:
        self._fn = fn
        self.backend_name = backend_name

    def transcribe(
        self,
        audio: np.ndarray,
        sample_rate_hz: int = 16000,
        *,
        is_complete: bool = True,
    ) -> TranscriptionResult:
        t0 = time.perf_counter()
        res = self._fn(audio, sample_rate_hz)
        return TranscriptionResult(
            transcription=res.transcription,
            confidence=res.confidence,
            language=res.language,
            duration_s=len(audio) / float(max(sample_rate_hz, 1)),
            is_complete=is_complete and res.is_complete,
            backend=self.backend_name,
            latency_ms=(time.perf_counter() - t0) * 1000.0,
            error=res.error,
        )


def create_speech_recognizer(
    backend: str = "faster_whisper",
    *,
    model_size: str = "tiny.en",
    device: str = "cpu",
    compute_type: str = "int8",
    language: str | None = "en",
    local_files_only: bool = True,
    download_root: str | None = None,
    cpu_threads: int = 2,
    beam_size: int = 2,
) -> SpeechRecognizer:
    if backend == "faster_whisper":
        return FasterWhisperRecognizer(
            model_size=model_size,
            device=device,
            compute_type=compute_type,
            language=language,
            local_files_only=local_files_only,
            download_root=download_root,
            cpu_threads=cpu_threads,
            beam_size=beam_size,
        )
    raise ValueError(f"Unknown speech recognizer backend: {backend!r}")
