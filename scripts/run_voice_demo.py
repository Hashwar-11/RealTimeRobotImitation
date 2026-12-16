"""Phase 2 end-to-end voice/WAV/text -> TaskExecutionManager -> Skill -> MuJoCo demonstration script."""

from __future__ import annotations

import argparse
from dataclasses import asdict
import importlib.util
import json
from pathlib import Path
import sys
import time
from typing import Any

PROJECT_ROOT = Path(__file__).resolve().parents[1]
SRC_DIR = PROJECT_ROOT / "src"
if str(SRC_DIR) not in sys.path:
    sys.path.insert(0, str(SRC_DIR))

from language import CommandValidator, NaturalLanguageCommandParser
from robot import MuJoCoKinematicRobotBackend, RobotInterface, UnitreeG1HardwareBackend
from safety import EmergencyStopController
from skills import create_default_skill_registry
from task_manager import TaskExecutionManager, TaskRecord
from voice import (
    CallableSpeechRecognizer,
    FasterWhisperRecognizer,
    SoundDeviceAudioInput,
    SpeechSegment,
    TranscriptionResult,
    VADConfig,
    VoiceConfig,
    WavFileAudioInput,
    create_speech_recognizer,
    create_vad,
)


def build_arg_parser() -> argparse.ArgumentParser:
    ap = argparse.ArgumentParser(
        description="Run voice/WAV/text commands through Phase 1 NLU + Phase 2 FSM/Skills in MuJoCo."
    )
    ap.add_argument(
        "--backend",
        choices=("mujoco", "unitree"),
        default="mujoco",
        help="Robot backend (`unitree` is safety-disabled in Phase 2).",
    )
    ap.add_argument(
        "--input",
        dest="input_mode",
        choices=("microphone", "wav", "text"),
        default=None,
        help="Input source mode (`microphone`, `wav`, or `text`).",
    )
    ap.add_argument("--file", type=str, default=None, help="Path to WAV audio file (`--input wav`).")
    ap.add_argument("--text", type=str, default=None, help="Utterance string (`--input text`).")
    ap.add_argument(
        "--mock-transcript",
        type=str,
        default=None,
        help=(
            "Explicit simulated CallableSpeechRecognizer output for `--input wav` testing "
            "when faster-whisper is not installed (never used in `--input microphone`)."
        ),
    )
    ap.add_argument("--config", type=str, default="config/voice.yaml")
    ap.add_argument("--duration-s", type=float, default=4.0, help="Microphone capture window (s).")
    ap.add_argument("--device", type=str, default=None, help="Audio device index or name substring.")
    ap.add_argument("--model-size", type=str, default=None, help="STT model size override.")
    ap.add_argument("--save-log", type=str, default=None, help="Write structured JSON execution log.")
    ap.add_argument("--save-video", type=str, default=None, help="Render MuJoCo MP4 video (mujoco only).")
    return ap


def _make_backend(name: str, estop: EmergencyStopController) -> RobotInterface:
    if name == "mujoco":
        return MuJoCoKinematicRobotBackend(estop=estop)
    return UnitreeG1HardwareBackend()


def _format_record_summary(rec: TaskRecord) -> dict[str, Any]:
    return {
        "task_id": rec.task_id,
        "source_type": rec.source_type,
        "transcription": rec.transcription,
        "parsed": rec.parsed,
        "validation": rec.validation,
        "selected_skill": rec.selected_skill,
        "skill_params": rec.skill_params,
        "feasibility_ok": rec.feasibility_ok,
        "feasibility_reason": rec.feasibility_reason,
        "fsm_transitions": [
            f"{t['from_state']}->{t['to_state']}({t['reason']})"
            for t in rec.state_history
        ],
        "final_state": rec.final_state,
        "verification_result": rec.verification_result,
        "failure_reason": rec.failure_reason,
        "duration_s": round(rec.duration_s, 4),
    }


def _check_real_asr_availability(cfg: VoiceConfig, model_size_override: str | None) -> tuple[bool, str]:
    if importlib.util.find_spec("faster_whisper") is None:
        return False, (
            "Real ASR (`faster-whisper`) is NOT installed in this Python environment. "
            "Use `--input wav --file <path.wav> --mock-transcript \"Wave your right hand.\"` "
            "or `--input text --text \"Wave your right hand.\"` for deterministic testing, "
            "or install faster-whisper and a local Whisper model."
        )
    rec = FasterWhisperRecognizer(
        model_size=model_size_override or cfg.stt_model_size,
        device=cfg.stt_device,
        compute_type=cfg.stt_compute_type,
        language=cfg.stt_language,
        local_files_only=cfg.stt_local_files_only,
        download_root=cfg.stt_download_root,
        cpu_threads=cfg.stt_cpu_threads,
    )
    try:
        rec._ensure_model()
        return True, f"faster_whisper:{rec.model_size}"
    except Exception as exc:
        return False, str(exc)


def main(argv: list[str] | None = None) -> int:
    args = build_arg_parser().parse_args(argv)
    input_mode = args.input_mode
    if input_mode is None:
        if args.text is not None:
            input_mode = "text"
        elif args.file is not None:
            input_mode = "wav"
        else:
            input_mode = "microphone"

    cfg_path = PROJECT_ROOT / args.config if not Path(args.config).is_absolute() else Path(args.config)
    cfg = VoiceConfig.from_file(cfg_path) if cfg_path.exists() else VoiceConfig()

    estop = EmergencyStopController()
    robot = _make_backend(args.backend, estop)
    status = robot.backend_status()
    print("=== Phase 2 Robot Backend Status ===")
    print(json.dumps(status.to_dict(), indent=2))

    if not status.available or not status.ready:
        print(f"Backend unavailable: {status.reason}", file=sys.stderr)
        robot.close()
        return 2

    registry = create_default_skill_registry()
    parser = NaturalLanguageCommandParser(min_transcription_confidence=cfg.min_transcription_confidence)
    validator = CommandValidator(
        min_confidence=cfg.min_parse_confidence,
        has_actuated_head=status.has_actuated_head,
        allowed_actions=set(registry.list_actions()),
    )
    manager = TaskExecutionManager(
        robot=robot,
        registry=registry,
        estop=estop,
        parser=parser,
        validator=validator,
    )

    video_frames: list[Any] = []

    def _on_step(step_idx: int, state: Any) -> None:
        if args.save_video and isinstance(robot, MuJoCoKinematicRobotBackend) and (step_idx % 2 == 0):
            video_frames.append(robot.render_bgr())
        if step_idx % 25 == 0:
            print(
                f"  [step {step_idx:03d}] sim_t={state.timestamp_s:.2f}s fsm={manager.state.value}",
                flush=True,
            )

    records: list[TaskRecord] = []
    exit_code = 0
    try:
        if input_mode == "text":
            if not args.text:
                print("--text is required when --input text", file=sys.stderr)
                return 2
            print(f"\nExecuting text command: {args.text!r}")
            records.append(manager.execute_text(args.text, on_step=_on_step))

        elif input_mode == "wav":
            if not args.file:
                print("--file is required when --input wav", file=sys.stderr)
                return 2
            wav_path = Path(args.file)
            if not wav_path.exists():
                print(f"WAV file not found: {wav_path}", file=sys.stderr)
                return 2

            vad = create_vad(
                cfg.vad_backend,
                config=VADConfig(
                    sample_rate_hz=cfg.sample_rate_hz,
                    energy_threshold=cfg.vad_energy_threshold,
                    min_speech_ms=cfg.vad_min_speech_ms,
                    silence_hangover_ms=cfg.vad_silence_hangover_ms,
                    max_utterance_s=cfg.vad_max_utterance_s,
                ),
                silero_model_path=cfg.silero_model_path,
            )

            if args.mock_transcript is not None:
                # Explicitly tagged non-live callable ASR for offline WAV testing.
                def _sim_fn(audio: Any, sample_rate_hz: int) -> TranscriptionResult:
                    return TranscriptionResult(
                        transcription=str(args.mock_transcript),
                        confidence=0.95,
                        language=cfg.stt_language or "en",
                        is_complete=True,
                        duration_s=len(audio) / float(max(sample_rate_hz, 1)),
                        backend="simulated_callable_asr",
                    )

                recognizer = CallableSpeechRecognizer(_sim_fn, backend_name="simulated_callable_asr")
            else:
                asr_ok, asr_msg = _check_real_asr_availability(cfg, args.model_size)
                if not asr_ok:
                    print(f"ASR unavailable for WAV transcription: {asr_msg}", file=sys.stderr)
                    return 3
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

            audio_src = WavFileAudioInput(wav_path, chunk_duration_ms=cfg.chunk_duration_ms)
            records = manager.execute_audio_stream(
                audio_src,
                vad,
                recognizer,
                source_type="wav",
                on_step=_on_step,
            )

        elif input_mode == "microphone":
            asr_ok, asr_msg = _check_real_asr_availability(cfg, args.model_size)
            print(f"\nLive ASR availability: {asr_ok} ({asr_msg})")
            if not asr_ok:
                print(
                    "Live microphone mode stopped safely: real ASR is unavailable (no fabricated transcription).",
                    file=sys.stderr,
                )
                return 3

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
            vad = create_vad(
                cfg.vad_backend,
                config=VADConfig(
                    sample_rate_hz=cfg.sample_rate_hz,
                    energy_threshold=cfg.vad_energy_threshold,
                    min_speech_ms=cfg.vad_min_speech_ms,
                    silence_hangover_ms=cfg.vad_silence_hangover_ms,
                    max_utterance_s=cfg.vad_max_utterance_s,
                ),
                silero_model_path=cfg.silero_model_path,
            )
            device: int | str | None = args.device if args.device is not None else cfg.device
            if isinstance(device, str) and device.isdigit():
                device = int(device)
            mic = SoundDeviceAudioInput(
                sample_rate_hz=cfg.sample_rate_hz,
                channels=cfg.channels,
                chunk_duration_ms=cfg.chunk_duration_ms,
                device=device,
            )
            # Capture for fixed `--duration-s` window, then process through VAD -> STT -> FSM.
            from voice.audio_input import BufferAudioInput
            import numpy as np

            captured_arrays: list[np.ndarray] = []
            mic.start()
            t_end = time.monotonic() + float(args.duration_s)
            try:
                while time.monotonic() < t_end:
                    c = mic.read_chunk()
                    if c is not None:
                        captured_arrays.append(c.samples)
            finally:
                mic.stop()
            mono = np.concatenate(captured_arrays) if captured_arrays else np.zeros(0, dtype=np.float32)
            buf = BufferAudioInput(
                mono,
                sample_rate_hz=cfg.sample_rate_hz,
                chunk_duration_ms=cfg.chunk_duration_ms,
            )
            records = manager.execute_audio_stream(
                buf,
                vad,
                recognizer,
                source_type="microphone",
                on_step=_on_step,
            )

        print("\n=== Execution Records ===")
        print(json.dumps([_format_record_summary(r) for r in records], indent=2))
        if not records:
            exit_code = 1
        elif any(r.final_state == "FAILED" for r in records):
            exit_code = 1

        if args.save_log:
            saved = manager.save_log(args.save_log)
            print(f"\nSaved execution log: {saved}")

        if args.save_video and video_frames:
            import cv2

            vpath = Path(args.save_video)
            vpath.parent.mkdir(parents=True, exist_ok=True)
            h, w = video_frames[0].shape[:2]
            writer = cv2.VideoWriter(
                str(vpath),
                cv2.VideoWriter_fourcc(*"mp4v"),
                25.0,
                (w, h),
            )
            for frame in video_frames:
                writer.write(frame)
            writer.release()
            print(f"Saved MuJoCo kinematic simulation video: {vpath} ({len(video_frames)} frames)")
    finally:
        robot.close()

    return exit_code


if __name__ == "__main__":
    raise SystemExit(main())
