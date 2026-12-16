"""Lightweight CPU-friendly speech recognition returning structured transcription results."""

from __future__ import annotations

from dataclasses import dataclass
import math
import time
from typing import Callable, Protocol

import numpy as np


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
        }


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
    ) -> None:
        self.model_size = model_size
        self.device = device
        self.compute_type = compute_type
        self.language = language
        self.local_files_only = bool(local_files_only)
        self.download_root = download_root
        self.cpu_threads = max(1, int(cpu_threads))
        self._model: object | None = None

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
        arr = np.asarray(audio, dtype=np.float32).reshape(-1)
        dur_s = len(arr) / float(max(sample_rate_hz, 1))
        if len(arr) == 0:
            return TranscriptionResult(
                transcription="",
                confidence=0.0,
                language=self.language or "en",
                duration_s=0.0,
                is_complete=False,
                backend="faster_whisper",
                latency_ms=0.0,
                error="empty_audio",
            )

        if sample_rate_hz != 16000:
            # Linear resample to 16 kHz expected by Whisper
            new_len = max(1, int(round(len(arr) * (16000.0 / sample_rate_hz))))
            xp = np.linspace(0.0, 1.0, len(arr), endpoint=False)
            x_new = np.linspace(0.0, 1.0, new_len, endpoint=False)
            arr = np.interp(x_new, xp, arr).astype(np.float32)

        model = self._ensure_model()
        segments, info = model.transcribe(  # type: ignore[attr-defined]
            arr,
            language=self.language,
            beam_size=1,
            vad_filter=False,
        )
        segs = list(segments)
        text = " ".join(s.text.strip() for s in segs if getattr(s, "text", "").strip()).strip()
        if segs:
            probs = [math.exp(float(getattr(s, "avg_logprob", -2.0))) for s in segs]
            no_speech = [float(getattr(s, "no_speech_prob", 0.0)) for s in segs]
            mean_p = float(np.clip(np.mean(probs), 0.0, 1.0))
            speech_p = float(np.clip(1.0 - np.mean(no_speech), 0.0, 1.0))
            conf = float(np.clip(mean_p * (0.4 + 0.6 * speech_p), 0.0, 1.0))
        else:
            conf = 0.0

        det_lang = str(getattr(info, "language", None) or self.language or "en")
        latency_ms = (time.perf_counter() - t0) * 1000.0
        return TranscriptionResult(
            transcription=text,
            confidence=conf if text else 0.0,
            language=det_lang,
            duration_s=dur_s,
            is_complete=is_complete and bool(text),
            backend="faster_whisper",
            latency_ms=latency_ms,
            error=None if text else "no_speech_decoded",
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
        )
    raise ValueError(f"Unknown speech recognizer backend: {backend!r}")
