"""Non-blocking audio capture abstractions supporting live microphones, WAV files, and buffers."""

from __future__ import annotations

from dataclasses import dataclass
from pathlib import Path
import queue
import time
from typing import Protocol
import wave

import numpy as np


@dataclass(frozen=True)
class AudioDeviceInfo:
    """Describes an available audio input device."""

    index: int
    name: str
    max_input_channels: int
    default_samplerate_hz: float
    hostapi: str = ""


@dataclass(frozen=True)
class AudioChunk:
    """Single fixed-duration mono audio chunk normalized to float32 in [-1.0, 1.0]."""

    samples: np.ndarray
    sample_rate_hz: int
    timestamp_s: float

    def __post_init__(self) -> None:
        arr = np.asarray(self.samples, dtype=np.float32)
        if arr.ndim != 1:
            raise ValueError(f"AudioChunk samples must be 1D mono, got shape {arr.shape}")
        if self.sample_rate_hz <= 0:
            raise ValueError(f"sample_rate_hz must be > 0, got {self.sample_rate_hz}")


class AudioInputSource(Protocol):
    """Abstract audio chunk producer for streaming or push-to-talk voice capture."""

    sample_rate_hz: int
    chunk_samples: int

    def start(self) -> None: ...

    def stop(self) -> None: ...

    def read_chunk(self, timeout_s: float = 0.25) -> AudioChunk | None: ...


class SoundDeviceAudioInput:
    """Bounded-queue microphone stream backed by PortAudio (`sounddevice`)."""

    def __init__(
        self,
        *,
        sample_rate_hz: int = 16000,
        chunk_duration_ms: int = 30,
        device: int | str | None = None,
        max_queue_chunks: int = 64,
    ) -> None:
        self.sample_rate_hz = int(sample_rate_hz)
        self.chunk_samples = int(round(self.sample_rate_hz * (chunk_duration_ms / 1000.0)))
        self.device = device
        self._queue: queue.Queue[AudioChunk] = queue.Queue(maxsize=max(4, int(max_queue_chunks)))
        self._stream: object | None = None
        self._running = False
        self._t0 = 0.0
        self.dropped_chunks = 0

    @staticmethod
    def list_devices() -> list[AudioDeviceInfo]:
        try:
            import sounddevice as sd
        except ImportError as exc:
            raise RuntimeError("sounddevice is not installed") from exc

        devices: list[AudioDeviceInfo] = []
        hostapis = sd.query_hostapis()
        for idx, dev in enumerate(sd.query_devices()):
            if int(dev.get("max_input_channels", 0)) <= 0:
                continue
            ha_idx = int(dev.get("hostapi", 0))
            ha_name = str(hostapis[ha_idx].get("name", "")) if 0 <= ha_idx < len(hostapis) else ""
            devices.append(
                AudioDeviceInfo(
                    index=idx,
                    name=str(dev.get("name", f"device_{idx}")),
                    max_input_channels=int(dev["max_input_channels"]),
                    default_samplerate_hz=float(dev.get("default_samplerate", 16000.0)),
                    hostapi=ha_name,
                )
            )
        return devices

    def start(self) -> None:
        if self._running:
            return
        try:
            import sounddevice as sd
        except ImportError as exc:
            raise RuntimeError("sounddevice is not installed") from exc

        while not self._queue.empty():
            try:
                self._queue.get_nowait()
            except queue.Empty:
                break

        self._t0 = time.monotonic()

        def _callback(indata: np.ndarray, frames: int, time_info: object, status: object) -> None:
            del frames, time_info
            if status:
                self.dropped_chunks += 1
            mono = np.asarray(indata[:, 0], dtype=np.float32).copy()
            chunk = AudioChunk(
                samples=mono,
                sample_rate_hz=self.sample_rate_hz,
                timestamp_s=time.monotonic() - self._t0,
            )
            if self._queue.full():
                try:
                    self._queue.get_nowait()
                    self.dropped_chunks += 1
                except queue.Empty:
                    pass
            try:
                self._queue.put_nowait(chunk)
            except queue.Full:
                self.dropped_chunks += 1

        try:
            stream = sd.InputStream(
                samplerate=self.sample_rate_hz,
                blocksize=self.chunk_samples,
                device=self.device,
                channels=1,
                dtype="float32",
                callback=_callback,
            )
            stream.start()
        except Exception as exc:
            raise RuntimeError(f"Failed to start microphone input (device={self.device!r}): {exc}") from exc

        self._stream = stream
        self._running = True

    def read_chunk(self, timeout_s: float = 0.25) -> AudioChunk | None:
        if not self._running:
            return None
        try:
            return self._queue.get(timeout=max(0.0, timeout_s))
        except queue.Empty:
            return None

    def record_push_to_talk(self, duration_s: float) -> np.ndarray:
        """Captures a bounded push-to-talk mono utterance cleanly."""
        target_samples = max(1, int(round(float(duration_s) * self.sample_rate_hz)))
        collected: list[np.ndarray] = []
        n_samples = 0
        was_running = self._running
        if not was_running:
            self.start()
        try:
            deadline = time.monotonic() + float(duration_s) + 0.5
            while n_samples < target_samples and time.monotonic() < deadline:
                chunk = self.read_chunk(timeout_s=0.1)
                if chunk is None:
                    continue
                collected.append(chunk.samples)
                n_samples += len(chunk.samples)
        finally:
            if not was_running:
                self.stop()
        if not collected:
            return np.zeros(0, dtype=np.float32)
        return np.concatenate(collected)[:target_samples]

    def stop(self) -> None:
        self._running = False
        if self._stream is not None:
            try:
                self._stream.stop()  # type: ignore[attr-defined]
                self._stream.close()  # type: ignore[attr-defined]
            finally:
                self._stream = None


class BufferAudioInput:
    """Deterministic in-memory NumPy audio stream for offline tests and replays."""

    def __init__(
        self,
        samples: np.ndarray,
        *,
        sample_rate_hz: int = 16000,
        chunk_duration_ms: int = 30,
    ) -> None:
        arr = np.asarray(samples, dtype=np.float32)
        if arr.ndim == 2:
            arr = np.mean(arr, axis=1, dtype=np.float32)
        elif arr.ndim != 1:
            raise ValueError(f"Expected 1D/2D audio array, got shape {arr.shape}")
        self._samples = arr
        self.sample_rate_hz = int(sample_rate_hz)
        self.chunk_samples = max(1, int(round(self.sample_rate_hz * (chunk_duration_ms / 1000.0))))
        self._offset = 0
        self._running = False

    def start(self) -> None:
        self._offset = 0
        self._running = True

    def stop(self) -> None:
        self._running = False

    def read_chunk(self, timeout_s: float = 0.0) -> AudioChunk | None:
        del timeout_s
        if not self._running or self._offset >= len(self._samples):
            return None
        end = min(len(self._samples), self._offset + self.chunk_samples)
        seg = self._samples[self._offset : end]
        ts = self._offset / float(self.sample_rate_hz)
        self._offset = end
        return AudioChunk(samples=seg.copy(), sample_rate_hz=self.sample_rate_hz, timestamp_s=ts)


class WavFileAudioInput(BufferAudioInput):
    """Reads a PCM WAV file via stdlib `wave` and streams fixed-duration mono chunks."""

    def __init__(self, wav_path: str | Path, *, chunk_duration_ms: int = 30) -> None:
        p = Path(wav_path)
        if not p.exists():
            raise FileNotFoundError(f"WAV file not found: {p}")
        with wave.open(str(p), "rb") as wf:
            n_channels = wf.getnchannels()
            sampwidth = wf.getsampwidth()
            sr = wf.getframerate()
            raw = wf.readframes(wf.getnframes())

        if sampwidth == 2:
            pcm = np.frombuffer(raw, dtype=np.int16).astype(np.float32) / 32768.0
        elif sampwidth == 4:
            pcm = np.frombuffer(raw, dtype=np.int32).astype(np.float32) / 2147483648.0
        elif sampwidth == 1:
            pcm = (np.frombuffer(raw, dtype=np.uint8).astype(np.float32) - 128.0) / 128.0
        else:
            raise ValueError(f"Unsupported WAV sample width: {sampwidth} bytes")

        if n_channels > 1:
            pcm = pcm.reshape(-1, n_channels).mean(axis=1)
        super().__init__(pcm, sample_rate_hz=sr, chunk_duration_ms=chunk_duration_ms)
