"""CLI entrypoint for Phase 1 voice input, VAD, transcription, parsing, and E-Stop routing."""

from __future__ import annotations

import argparse
from dataclasses import asdict
import json
from pathlib import Path
import sys
import time

PROJECT_ROOT = Path(__file__).resolve().parents[1]
SRC_DIR = PROJECT_ROOT / "src"
if str(SRC_DIR) not in sys.path:
    sys.path.insert(0, str(SRC_DIR))

from language import ActionType, CommandValidator, NaturalLanguageCommandParser
from safety import EmergencyStopController
from voice import (
    SoundDeviceAudioInput,
    TranscriptionResult,
    VoiceConfig,
    WavFileAudioInput,
    capture_audio_segments,
    create_speech_recognizer,
    create_vad,
)


def build_arg_parser() -> argparse.ArgumentParser:
    ap = argparse.ArgumentParser(description="Listen/transcribe voice instructions into validated robot commands.")
    ap.add_argument("--config", type=str, default="config/voice.yaml")
    ap.add_argument("--list-devices", action="store_true", help="List available audio capture devices and exit.")
    ap.add_argument("--text", type=str, default=None, help="Bypass microphone/STT and parse an explicit utterance string.")
    ap.add_argument("--wav", type=str, default=None, help="Run VAD + STT + parser on a WAV audio file.")
    ap.add_argument("--mode", choices=("push_to_talk", "continuous"), default=None)
    ap.add_argument("--duration-s", type=float, default=4.0, help="Capture window seconds in push_to_talk or continuous mode.")
    ap.add_argument("--model-size", type=str, default=None)
    ap.add_argument("--device", type=str, default=None, help="Audio device index or name substring.")
    return ap


def run_text_pipeline(
    text: str,
    *,
    cfg: VoiceConfig,
    estop: EmergencyStopController,
) -> dict[str, object]:
    parser = NaturalLanguageCommandParser(min_transcription_confidence=cfg.min_transcription_confidence)
    validator = CommandValidator(min_confidence=cfg.min_parse_confidence, has_actuated_head=cfg.has_actuated_head)
    stt = TranscriptionResult(
        transcription=text,
        confidence=1.0,
        language=cfg.stt_language or "en",
        is_complete=True,
        backend="cli_text",
    )
    parse_res = parser.parse(stt)
    val_res = validator.validate(parse_res)

    if val_res.valid and val_res.command is not None:
        if val_res.command.action == ActionType.STOP:
            estop.trigger_estop(val_res.command.raw_text or "voice_stop", source="voice")
        elif val_res.command.action == ActionType.CANCEL:
            estop.request_cancel(val_res.command.raw_text or "voice_cancel", source="voice")

    allowed, block_reason = estop.check_allowed()
    return {
        "transcription": stt.to_dict(),
        "parse": parse_res.to_dict(),
        "validation": val_res.to_dict(),
        "safety_allowed_to_execute": allowed,
        "safety_block_reason": block_reason,
        "estop_state": asdict(estop.state()),
    }


def main(argv: list[str] | None = None) -> int:
    args = build_arg_parser().parse_args(argv)
    cfg_path = PROJECT_ROOT / args.config if not Path(args.config).is_absolute() else Path(args.config)
    cfg = VoiceConfig.from_file(cfg_path) if cfg_path.exists() else VoiceConfig()

    if args.list_devices:
        devs = SoundDeviceAudioInput.list_devices()
        print(json.dumps([asdict(d) for d in devs], indent=2))
        return 0

    estop = EmergencyStopController()

    if args.text is not None:
        out = run_text_pipeline(args.text, cfg=cfg, estop=estop)
        print(json.dumps(out, indent=2))
        return 0

    vad_cfg = cfg.to_vad_config()
    vad = create_vad(cfg.vad_backend, config=vad_cfg, silero_model_path=cfg.silero_model_path)
    recognizer = create_speech_recognizer(
        cfg.stt_backend,
        model_size=args.model_size or cfg.stt_model_size,
        device=cfg.stt_device,
        compute_type=cfg.stt_compute_type,
        language=cfg.stt_language,
        local_files_only=cfg.stt_local_files_only,
        download_root=cfg.stt_download_root,
        cpu_threads=cfg.stt_cpu_threads,
        beam_size=cfg.stt_beam_size,
    )
    parser = NaturalLanguageCommandParser(min_transcription_confidence=cfg.min_transcription_confidence)
    validator = CommandValidator(min_confidence=cfg.min_parse_confidence, has_actuated_head=cfg.has_actuated_head)

    t_pipeline0 = time.perf_counter()
    if args.wav is not None:
        src = WavFileAudioInput(args.wav, chunk_duration_ms=cfg.chunk_duration_ms)
        report = capture_audio_segments(
            src,
            vad,
            mode="push_to_talk",
            duration_s=None,
        )
    else:
        mode = args.mode or cfg.listening_mode
        raw_dev = args.device.strip() if args.device is not None else None
        dev_sel: int | str | None = int(raw_dev) if (raw_dev and raw_dev.isdigit()) else raw_dev
        selected_device = dev_sel if dev_sel is not None else cfg.device
        mic = SoundDeviceAudioInput(
            sample_rate_hz=cfg.sample_rate_hz,
            chunk_duration_ms=cfg.chunk_duration_ms,
            device=selected_device,
            max_queue_chunks=cfg.max_queue_chunks,
        )
        print(
            f"[voice] Calibrating microphone device={selected_device!r}...",
            file=sys.stderr,
            flush=True,
        )
        report = capture_audio_segments(
            mic,
            vad,
            mode=mode,
            duration_s=float(args.duration_s),
            on_ready=lambda nf: print(
                f"[voice] Listening on device={selected_device!r} mode={mode} "
                f"duration={float(args.duration_s):.1f}s (noise_floor={nf:.4f}) — SPEAK NOW.",
                file=sys.stderr,
                flush=True,
            ),
        )
        print(
            f"[voice] Capture finished ({report.captured_duration_s:.2f}s, "
            f"{len(report.segments)} segment(s)). Transcribing...",
            file=sys.stderr,
            flush=True,
        )

    results = []
    for seg in report.segments:
        stt = recognizer.transcribe(seg.audio, seg.sample_rate_hz, is_complete=seg.is_complete)
        p_res = parser.parse(stt)
        v_res = validator.validate(p_res)
        if v_res.valid and v_res.command is not None:
            if v_res.command.action == ActionType.STOP:
                estop.trigger_estop(v_res.command.raw_text, source="voice")
            elif v_res.command.action == ActionType.CANCEL:
                estop.request_cancel(v_res.command.raw_text, source="voice")
        results.append(
            {
                "segment_duration_s": round(seg.duration_s, 3),
                "segment_start_s": round(seg.start_s, 3),
                "segment_end_s": round(seg.end_s, 3),
                "segment_complete": seg.is_complete,
                "segment_peak_rms": round(seg.peak_rms, 6),
                "segment_snr_db": round(seg.snr_db, 2),
                "transcription": stt.to_dict(),
                "parse": p_res.to_dict(),
                "validation": v_res.to_dict(),
            }
        )

    processing_latency_ms = round((time.perf_counter() - t_pipeline0) * 1000.0, 2)
    print(
        json.dumps(
            {
                "capture": report.to_dict(),
                "processing_latency_ms": processing_latency_ms,
                "segments": results,
                "estop_state": asdict(estop.state()),
            },
            indent=2,
        )
    )
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
