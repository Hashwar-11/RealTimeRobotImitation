"""Push-to-talk and continuous audio capture controllers built over VAD streaming."""

from __future__ import annotations

from dataclasses import dataclass
import time
from typing import Callable

import numpy as np

from voice.audio_input import AudioInputSource, BufferAudioInput, SoundDeviceAudioInput
from voice.vad import SpeechSegment, VoiceActivityDetector


@dataclass(frozen=True)
class CaptureReport:
    """Structured capture and VAD summary for push-to-talk and continuous sessions."""

    mode: str
    segments: tuple[SpeechSegment, ...]
    captured_duration_s: float
    wall_duration_s: float
    chunks_received: int
    speech_chunks: int
    dropped_chunks: int
    avg_rms: float
    max_rms: float
    noise_floor_rms: float
    capture_sample_rate_hz: int
    device_name: str | None
    flushed_tail: bool

    def to_dict(self) -> dict[str, object]:
        return {
            "mode": self.mode,
            "segment_count": len(self.segments),
            "segment_durations_s": [round(seg.duration_s, 3) for seg in self.segments],
            "captured_duration_s": round(float(self.captured_duration_s), 3),
            "wall_duration_s": round(float(self.wall_duration_s), 3),
            "chunks_received": int(self.chunks_received),
            "speech_chunks": int(self.speech_chunks),
            "dropped_chunks": int(self.dropped_chunks),
            "avg_rms": round(float(self.avg_rms), 6),
            "max_rms": round(float(self.max_rms), 6),
            "noise_floor_rms": round(float(self.noise_floor_rms), 6),
            "capture_sample_rate_hz": int(self.capture_sample_rate_hz),
            "device_name": self.device_name,
            "flushed_tail": bool(self.flushed_tail),
        }


def _append_unique_segment(segments: list[SpeechSegment], seg: SpeechSegment) -> bool:
    """Appends `seg` while preventing duplicate or overlapping timestamp intervals."""
    if not segments:
        segments.append(seg)
        return True

    prev = segments[-1]
    if seg.end_s <= prev.end_s + 1e-4 and seg.start_s >= prev.start_s - 1e-4:
        return False

    if seg.start_s < prev.end_s - 1e-4:
        overlap_s = prev.end_s - seg.start_s
        trim_samples = int(round(overlap_s * seg.sample_rate_hz))
        if trim_samples >= len(seg.audio):
            return False
        trimmed = seg.audio[trim_samples:].astype(np.float32, copy=False)
        seg = SpeechSegment(
            audio=trimmed,
            sample_rate_hz=seg.sample_rate_hz,
            start_s=prev.end_s,
            end_s=prev.end_s + (len(trimmed) / float(max(seg.sample_rate_hz, 1))),
            is_complete=seg.is_complete,
            peak_rms=seg.peak_rms,
            snr_db=seg.snr_db,
        )

    segments.append(seg)
    return True


def _merge_push_to_talk_segments(
    segments: list[SpeechSegment],
    *,
    max_gap_s: float,
    max_utterance_s: float,
) -> list[SpeechSegment]:
    """Bridges natural mid-utterance pauses inside a single push-to-talk capture window."""
    if len(segments) <= 1 or max_gap_s <= 0.0:
        return list(segments)

    merged: list[SpeechSegment] = [segments[0]]
    for seg in segments[1:]:
        prev = merged[-1]
        gap_s = max(0.0, float(seg.start_s - prev.end_s))
        combined_s = float(seg.end_s - prev.start_s)
        if (
            gap_s <= max_gap_s
            and combined_s <= max_utterance_s
            and prev.sample_rate_hz == seg.sample_rate_hz
        ):
            gap_samples = int(round(gap_s * prev.sample_rate_hz))
            gap_audio = (
                np.zeros(gap_samples, dtype=np.float32)
                if gap_samples > 0
                else np.zeros(0, dtype=np.float32)
            )
            combined_audio = np.concatenate([prev.audio, gap_audio, seg.audio]).astype(np.float32)
            merged[-1] = SpeechSegment(
                audio=combined_audio,
                sample_rate_hz=prev.sample_rate_hz,
                start_s=prev.start_s,
                end_s=prev.start_s + (len(combined_audio) / float(max(prev.sample_rate_hz, 1))),
                is_complete=bool(prev.is_complete and seg.is_complete),
                peak_rms=max(prev.peak_rms, seg.peak_rms),
                snr_db=max(prev.snr_db, seg.snr_db),
            )
        else:
            merged.append(seg)
    return merged


def capture_audio_segments(
    audio_source: AudioInputSource,
    vad: VoiceActivityDetector,
    *,
    mode: str = "push_to_talk",
    duration_s: float | None = 4.0,
    max_segments: int | None = None,
    push_to_talk_merge_gap_s: float = 1.2,
    calibration_s: float | None = None,
    on_ready: Callable[[float], None] | None = None,
    on_segment: Callable[[SpeechSegment], None] | None = None,
    clock: Callable[[], float] = time.monotonic,
) -> CaptureReport:
    """Captures audio chunks and emits segmented utterances without premature push-to-talk cutoff."""
    if mode not in ("push_to_talk", "continuous"):
        raise ValueError(f"Invalid listening mode: {mode!r}")

    vad.reset()
    segments: list[SpeechSegment] = []
    flushed_tail = False
    chunks_seen = 0
    speech_chunks_seen = 0
    audio_duration_seen = 0.0
    rms_sum = 0.0
    max_rms_seen = 0.0
    noise_floor_seen = 0.0

    def _consume_chunk(chunk) -> None:
        nonlocal chunks_seen, speech_chunks_seen, audio_duration_seen, rms_sum, max_rms_seen, noise_floor_seen
        decision, seg = vad.process_chunk(chunk)
        chunks_seen += 1
        audio_duration_seen += len(chunk.samples) / float(max(chunk.sample_rate_hz, 1))
        if decision.is_speech:
            speech_chunks_seen += 1
        rms_sum += float(decision.rms)
        max_rms_seen = max(max_rms_seen, float(decision.rms))
        noise_floor_seen = float(decision.noise_floor_rms)
        if seg is not None and _append_unique_segment(segments, seg):
            if mode == "continuous" and on_segment is not None:
                on_segment(segments[-1])

    audio_source.start()
    cal_s = (
        (0.25 if isinstance(audio_source, SoundDeviceAudioInput) else 0.0)
        if calibration_s is None
        else max(0.0, float(calibration_s))
    )
    if cal_s > 0.0 and hasattr(vad, "calibrate_noise_floor"):
        cal_deadline = clock() + cal_s
        max_cal_chunks = max(1, int(round(cal_s / 0.03)))
        cal_chunks = []
        while len(cal_chunks) < max_cal_chunks and clock() < cal_deadline:
            cal_chunk = audio_source.read_chunk(timeout_s=0.1)
            if cal_chunk is None:
                if isinstance(audio_source, BufferAudioInput):
                    break
                if getattr(audio_source, "is_active", None) is False:
                    break
                continue
            cal_chunks.append(cal_chunk)
        calibrated_nf = float(vad.calibrate_noise_floor(cal_chunks))  # type: ignore[attr-defined]
    else:
        calibrated_nf = float(getattr(vad, "_noise_floor", 0.0))
    if on_ready is not None:
        on_ready(calibrated_nf)

    t0 = clock()
    try:
        while True:
            if duration_s is not None and (clock() - t0) >= float(duration_s):
                break
            if mode == "continuous" and max_segments is not None and len(segments) >= max_segments:
                break

            chunk = audio_source.read_chunk(timeout_s=0.1)
            if chunk is None:
                if isinstance(audio_source, BufferAudioInput):
                    break
                if getattr(audio_source, "is_active", None) is False:
                    break
                continue

            _consume_chunk(chunk)
            if mode == "continuous" and max_segments is not None and len(segments) >= max_segments:
                break
    finally:
        audio_source.stop()
        if hasattr(audio_source, "drain_queue"):
            for queued_chunk in audio_source.drain_queue():  # type: ignore[attr-defined]
                _consume_chunk(queued_chunk)
        tail = vad.flush()
        if tail is not None and _append_unique_segment(segments, tail):
            flushed_tail = True
            if mode == "continuous" and on_segment is not None:
                on_segment(segments[-1])

    wall_duration_s = max(0.0, clock() - t0)

    if mode == "push_to_talk":
        vad_cfg = getattr(vad, "cfg", None)
        max_utt_s = float(getattr(vad_cfg, "max_utterance_s", 8.0))
        segments = _merge_push_to_talk_segments(
            segments,
            max_gap_s=float(push_to_talk_merge_gap_s),
            max_utterance_s=max_utt_s,
        )

    if hasattr(vad, "diagnostics"):
        diag = vad.diagnostics()  # type: ignore[attr-defined]
        chunks_received = int(diag.total_chunks)
        speech_chunks = int(diag.speech_chunks)
        captured_duration_s = float(diag.total_audio_s)
        avg_rms = float(diag.avg_rms)
        max_rms = float(diag.max_rms)
        noise_floor_rms = float(diag.noise_floor_rms)
    else:
        chunks_received = chunks_seen
        speech_chunks = speech_chunks_seen
        captured_duration_s = audio_duration_seen
        avg_rms = (rms_sum / chunks_seen) if chunks_seen > 0 else 0.0
        max_rms = max_rms_seen
        noise_floor_rms = noise_floor_seen

    active_dev = getattr(audio_source, "active_device", None)
    device_name = getattr(active_dev, "name", None) if active_dev is not None else None
    capture_sr = int(getattr(audio_source, "capture_sample_rate_hz", getattr(audio_source, "sample_rate_hz", 16000)))
    dropped_chunks = int(getattr(audio_source, "dropped_chunks", 0))

    return CaptureReport(
        mode=mode,
        segments=tuple(segments),
        captured_duration_s=captured_duration_s,
        wall_duration_s=wall_duration_s,
        chunks_received=chunks_received,
        speech_chunks=speech_chunks,
        dropped_chunks=dropped_chunks,
        avg_rms=avg_rms,
        max_rms=max_rms,
        noise_floor_rms=noise_floor_rms,
        capture_sample_rate_hz=capture_sr,
        device_name=device_name,
        flushed_tail=flushed_tail,
    )
