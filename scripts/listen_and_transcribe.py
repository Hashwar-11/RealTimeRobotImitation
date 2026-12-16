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
    VADConfig,
    VoiceConfig,
    WavFileAudioInput,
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

    vad_cfg = VADConfig(
        sample_rate_hz=cfg.sample_rate_hz,
        energy_threshold=cfg.vad_energy_threshold,
        min_speech_ms=cfg.vad_min_speech_ms,
        silence_hangover_ms=cfg.vad_silence_hangover_ms,
        max_utterance_s=cfg.vad_max_utterance_s,
    )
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
    )
    parser = NaturalLanguageCommandParser(min_transcription_confidence=cfg.min_transcription_confidence)
    validator = CommandValidator(min_confidence=cfg.min_parse_confidence, has_actuated_head=cfg.has_actuated_head)

    if args.wav is not None:
        src = WavFileAudioInput(args.wav, chunk_duration_ms=cfg.chunk_duration_ms)
        src.start()
        segments = []
        while True:
            chunk = src.read_chunk()
            if chunk is None:
                break
            _, seg = vad.process_chunk(chunk)
            if seg is not None:
                segments.append(seg)
        tail = vad.flush()
        if tail is not None:
            segments.append(tail)
        src.stop()
    else:
        mode = args.mode or cfg.listening_mode
        dev_sel: int | str | None = int(args.device) if (args.device and args.device.isdigit()) else args.device
        mic = SoundDeviceAudioInput(
            sample_rate_hz=cfg.sample_rate_hz,
            chunk_duration_ms=cfg.chunk_duration_ms,
            device=dev_sel if dev_sel is not None else cfg.device,
            max_queue_chunks=cfg.max_queue_chunks,
        )
        segments = []
        mic.start()
        t0 = time.monotonic()
        try:
            while (time.monotonic() - t0) < float(args.duration_s):
                chunk = mic.read_chunk(timeout_s=0.1)
                if chunk is None:
                    continue
                _, seg = vad.process_chunk(chunk)
                if seg is not None:
                    segments.append(seg)
                    if mode == "push_to_talk":
                        break
            tail = vad.flush()
            if tail is not None:
                segments.append(tail)
        finally:
            mic.stop()

    results = []
    for seg in segments:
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
                "segment_complete": seg.is_complete,
                "transcription": stt.to_dict(),
                "parse": p_res.to_dict(),
                "validation": v_res.to_dict(),
            }
        )

    print(json.dumps({"segments": results, "estop_state": asdict(estop.state())}, indent=2))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
