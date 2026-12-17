"""Non-blocking audio capture abstractions supporting live microphones, WAV files, and buffers."""

from __future__ import annotations

from dataclasses import dataclass
import math
from pathlib import Path
import queue
import time
from typing import Protocol
import wave

import numpy as np


def _resample_mono(samples: np.ndarray, src_sr: int, dst_sr: int) -> np.ndarray:
    """Resamples 1D mono float32 audio with anti-aliased polyphase filtering when available."""
    arr = np.asarray(samples, dtype=np.float32).reshape(-1)
    if src_sr <= 0 or dst_sr <= 0:
        raise ValueError(f"Sample rates must be > 0, got src_sr={src_sr}, dst_sr={dst_sr}")
    if src_sr == dst_sr or len(arr) <= 1:
        return arr.copy()

    target_len = max(1, int(round(len(arr) * (dst_sr / float(src_sr)))))
    g = math.gcd(int(src_sr), int(dst_sr))
    up = int(dst_sr) // g
    down = int(src_sr) // g

    if up <= 1000 and down <= 1000:
        try:
            from scipy.signal import resample_poly  # type: ignore[import-untyped]

            res = np.asarray(resample_poly(arr.astype(np.float64), up, down), dtype=np.float32)
            if len(res) > target_len:
                res = res[:target_len]
            elif len(res) < target_len:
                res = np.pad(res, (0, target_len - len(res)), mode="edge")
            return res.astype(np.float32, copy=False)
        except ImportError:
            pass

    xp = np.linspace(0.0, 1.0, len(arr), endpoint=False)
    x_new = np.linspace(0.0, 1.0, target_len, endpoint=False)
    return np.interp(x_new, xp, arr).astype(np.float32)


def _highpass_filter_mono(samples: np.ndarray, sample_rate_hz: int, cutoff_hz: float = 100.0) -> np.ndarray:
    """Applies a 4th-order Butterworth high-pass filter to remove DC bias and infrasonic rumble."""
    arr = np.asarray(samples, dtype=np.float32).reshape(-1)
    if len(arr) == 0:
        return arr.copy()
    if cutoff_hz <= 0.0 or sample_rate_hz <= 0 or cutoff_hz >= (sample_rate_hz * 0.45) or len(arr) <= 12:
        return (arr - float(np.mean(arr, dtype=np.float64))).astype(np.float32)
    try:
        from scipy.signal import butter, sosfilt, sosfilt_zi  # type: ignore[import-untyped]

        sos = butter(2, float(cutoff_hz), btype="highpass", fs=float(sample_rate_hz), output="sos")
        zi = sosfilt_zi(sos) * float(arr[0])
        filtered, _ = sosfilt(sos, arr.astype(np.float64), zi=zi)
        return np.asarray(filtered, dtype=np.float32)
    except ImportError:
        return (arr - float(np.mean(arr, dtype=np.float64))).astype(np.float32)


@dataclass(frozen=True)
class AudioDeviceInfo:
    """Describes an available audio input device."""

    index: int
    name: str
    max_input_channels: int
    default_samplerate_hz: float
    hostapi: str = ""


class AudioCaptureError(RuntimeError):
    """Raised when microphone device lookup, stream startup, or live audio capture fails."""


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
        disconnect_timeout_s: float = 3.0,
    ) -> None:
        self.sample_rate_hz = int(sample_rate_hz)
        self.chunk_duration_ms = int(chunk_duration_ms)
        self.chunk_samples = int(round(self.sample_rate_hz * (chunk_duration_ms / 1000.0)))
        self.device = device
        self.disconnect_timeout_s = max(0.5, float(disconnect_timeout_s))
        self._queue: queue.Queue[AudioChunk] = queue.Queue(maxsize=max(4, int(max_queue_chunks)))
        self._stream: object | None = None
        self._running = False
        self._t0 = 0.0
        self._last_chunk_monotonic = 0.0
        self._stream_error: str | None = None
        self.active_device: AudioDeviceInfo | None = None
        self.capture_sample_rate_hz: int = self.sample_rate_hz
        self.dropped_chunks = 0
        self.chunks_captured = 0
        self._samples_emitted = 0

    @property
    def is_active(self) -> bool:
        return bool(self._running and self._stream is not None and self._stream_error is None)

    @staticmethod
    def list_devices() -> list[AudioDeviceInfo]:
        try:
            import sounddevice as sd
        except ImportError as exc:
            raise AudioCaptureError("sounddevice is not installed") from exc

        devices: list[AudioDeviceInfo] = []
        try:
            hostapis = sd.query_hostapis()
            raw_devices = sd.query_devices()
        except Exception as exc:
            raise AudioCaptureError(f"Failed to query audio devices: {exc}") from exc

        for idx, dev in enumerate(raw_devices):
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

    @classmethod
    def resolve_device_info(cls, device: int | str | None = None) -> AudioDeviceInfo:
        """Resolves default, numeric-index, or substring-matched input device cleanly."""
        try:
            import sounddevice as sd
        except ImportError as exc:
            raise AudioCaptureError("sounddevice is not installed") from exc

        devices = cls.list_devices()
        if not devices:
            raise AudioCaptureError("No microphone input devices available on this system.")

        if device is None:
            try:
                default_in = int(sd.default.device[0])
            except Exception:
                default_in = -1
            for d in devices:
                if d.index == default_in:
                    return d
            return devices[0]

        if isinstance(device, int) or (isinstance(device, str) and device.strip().isdigit()):
            target_idx = int(device)
            for d in devices:
                if d.index == target_idx:
                    return d
            avail = ", ".join(f"{d.index}:{d.name}" for d in devices)
            raise AudioCaptureError(f"Microphone index {target_idx} not found. Available: [{avail}]")

        query = str(device).strip().lower()
        for d in devices:
            if d.name.lower() == query:
                return d
        for d in devices:
            if query in d.name.lower():
                return d
        avail = ", ".join(f"{d.index}:{d.name}" for d in devices)
        raise AudioCaptureError(f"Microphone matching {device!r} not found. Available: [{avail}]")

    def flush_queue(self) -> int:
        """Discards buffered stale audio chunks (e.g. captured while robot executed)."""
        cleared = 0
        while not self._queue.empty():
            try:
                self._queue.get_nowait()
                cleared += 1
            except queue.Empty:
                break
        return cleared

    def drain_queue(self) -> list[AudioChunk]:
        """Drains and returns all currently buffered audio chunks without blocking."""
        chunks: list[AudioChunk] = []
        while True:
            try:
                chunks.append(self._queue.get_nowait())
            except queue.Empty:
                break
        return chunks

    def start(self) -> None:
        if self._running:
            return
        try:
            import sounddevice as sd
        except ImportError as exc:
            raise AudioCaptureError("sounddevice is not installed") from exc

        dev_info = self.resolve_device_info(self.device)
        self.active_device = dev_info
        self.flush_queue()
        self._stream_error = None
        self.dropped_chunks = 0
        self.chunks_captured = 0
        self._samples_emitted = 0
        self._t0 = time.monotonic()
        self._last_chunk_monotonic = self._t0

        # Many laptop ALSA hw:0,0 codecs only open at 44100/48000 Hz while VAD/ASR require 16000 Hz.
        cand_rates: list[int] = [self.sample_rate_hz]
        if dev_info.default_samplerate_hz > 0:
            cand_rates.append(int(round(dev_info.default_samplerate_hz)))
        cand_rates.extend([44100, 48000])
        unique_rates: list[int] = []
        for sr in cand_rates:
            if sr > 0 and sr not in unique_rates:
                unique_rates.append(sr)

        chosen_sr: int | None = None
        last_sr_err: Exception | None = None
        for sr in unique_rates:
            try:
                sd.check_input_settings(device=dev_info.index, samplerate=sr, channels=1, dtype="float32")
                chosen_sr = sr
                last_sr_err = None
                break
            except Exception as exc:
                last_sr_err = exc
        if chosen_sr is None:
            raise AudioCaptureError(
                f"No supported input sample rate on microphone {dev_info.name!r} (index={dev_info.index}): {last_sr_err}"
            ) from last_sr_err

        self.capture_sample_rate_hz = int(chosen_sr)
        capture_blocksize = max(1, int(round(chosen_sr * (self.chunk_duration_ms / 1000.0))))

        def _callback(indata: np.ndarray, frames: int, time_info: object, status: object) -> None:
            del frames, time_info
            if status:
                self.dropped_chunks += 1
            now = time.monotonic()
            self._last_chunk_monotonic = now
            self.chunks_captured += 1
            mono = np.asarray(indata[:, 0], dtype=np.float32).copy()
            if self.capture_sample_rate_hz != self.sample_rate_hz and len(mono) > 1:
                mono = _resample_mono(mono, self.capture_sample_rate_hz, self.sample_rate_hz)

            ts = self._samples_emitted / float(self.sample_rate_hz)
            self._samples_emitted += len(mono)
            chunk = AudioChunk(
                samples=mono,
                sample_rate_hz=self.sample_rate_hz,
                timestamp_s=ts,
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
                samplerate=self.capture_sample_rate_hz,
                blocksize=capture_blocksize,
                device=dev_info.index,
                channels=1,
                dtype="float32",
                callback=_callback,
            )
            stream.start()
        except Exception as exc:
            raise AudioCaptureError(
                f"Failed to start microphone input {dev_info.name!r} (index={dev_info.index}): {exc}"
            ) from exc

        self._stream = stream
        self._running = True

    def read_chunk(self, timeout_s: float = 0.25) -> AudioChunk | None:
        if self._stream_error is not None:
            raise AudioCaptureError(self._stream_error)
        if not self._running:
            return None
        try:
            return self._queue.get(timeout=max(0.0, timeout_s))
        except queue.Empty:
            stream_active = bool(getattr(self._stream, "active", True)) if self._stream is not None else False
            stalled_s = time.monotonic() - self._last_chunk_monotonic
            if not stream_active or stalled_s > self.disconnect_timeout_s:
                dev_label = self.active_device.name if self.active_device is not None else repr(self.device)
                msg = (
                    f"Microphone stream interrupted or disconnected ({dev_label}; "
                    f"active={stream_active}, idle={stalled_s:.2f}s)."
                )
                self._stream_error = msg
                self.stop()
                raise AudioCaptureError(msg)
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
