"""Unified Voice-Controlled, Vision-Guided Humanoid Robot Assistant CLI."""

from __future__ import annotations

import argparse
from dataclasses import asdict
import json
import os
from pathlib import Path
import sys
import time
from typing import Any

import cv2

PROJECT_ROOT = Path(__file__).resolve().parents[1]
SRC_DIR = PROJECT_ROOT / "src"
if str(SRC_DIR) not in sys.path:
    sys.path.insert(0, str(SRC_DIR))

from language import CommandValidator, NaturalLanguageCommandParser
from perception import (
    CameraInterface,
    OpenCVColorShapeDetector,
    VideoFileCamera,
    WebcamCamera,
    draw_perception_overlay,
)
from robot import (
    MuJoCoDynamicRobotBackend,
    MuJoCoKinematicRobotBackend,
    RobotInterface,
    UnitreeG1HardwareBackend,
)
from safety import EmergencyStopController
from skills import ManipulationContext, create_default_skill_registry
from task_manager import (
    TaskExecutionManager,
    TaskRecord,
    VoiceAssistantSession,
    run_startup_checks,
)
from voice import (
    AudioCaptureError,
    CallableSpeechRecognizer,
    FasterWhisperRecognizer,
    SoundDeviceAudioInput,
    TranscriptionResult,
    VADConfig,
    VoiceConfig,
    WavFileAudioInput,
    create_vad,
)


def _read_rss_mb() -> float:
    try:
        with open("/proc/self/statm", "r", encoding="utf-8") as fh:
            parts = fh.read().split()
        if len(parts) >= 2:
            return float(int(parts[1]) * os.sysconf("SC_PAGE_SIZE")) / (1024.0 * 1024.0)
    except Exception:
        pass
    return 0.0


def build_arg_parser() -> argparse.ArgumentParser:
    ap = argparse.ArgumentParser(
        description="Unified Voice-Controlled, Vision-Guided Humanoid Robot Assistant."
    )
    ap.add_argument(
        "--mode",
        choices=("diagnostic", "simulation"),
        default=None,
        help="Assistant mode: `diagnostic` (no robot movement) or `simulation` (MuJoCo dynamic simulator).",
    )
    ap.add_argument(
        "--backend",
        choices=("mujoco-kinematic", "mujoco-dynamic", "unitree"),
        default="mujoco-dynamic",
        help="Execution backend (`unitree` stays disabled for safety unless SDK & operator flags exist).",
    )
    ap.add_argument(
        "--input",
        dest="input_mode",
        choices=("microphone", "wav", "text", "interactive-text"),
        default=None,
        help="Command input mode.",
    )
    ap.add_argument("--list-devices", action="store_true", help="List available audio input devices and exit.")
    ap.add_argument("--check-only", action="store_true", help="Run startup health checks and exit without running.")
    ap.add_argument("--text", type=str, default=None, help="Explicit text command (`--input text`).")
    ap.add_argument("--file", type=str, default=None, help="Path to WAV audio command (`--input wav`).")
    ap.add_argument(
        "--mock-transcript",
        type=str,
        default=None,
        help="Explicit test transcript for WAV mode when faster-whisper is absent (never used in microphone mode).",
    )
    ap.add_argument(
        "--camera",
        choices=("simulated", "webcam", "video"),
        default="simulated",
        help="Visual perception camera source (applies to vision/manipulation tasks).",
    )
    ap.add_argument("--video-file", type=str, default=None, help="Video path when `--camera video`.")
    ap.add_argument("--device", type=str, default=None, help="Microphone or webcam device index/name.")
    ap.add_argument("--model-size", type=str, default=None, help="Whisper model size (default from config: tiny.en).")
    ap.add_argument("--model-dir", type=str, default=None, help="Path to local CTranslate2 Whisper model directory.")
    ap.add_argument("--max-commands", type=int, default=None, help="Optional maximum voice/text turns before exiting.")
    ap.add_argument("--duration-s", type=float, default=4.0, help="Legacy push-to-talk window when `--mode` is omitted.")
    ap.add_argument("--config", type=str, default="config/voice.yaml")
    ap.add_argument("--show", action="store_true", help="Display interactive MuJoCo OpenCV preview window cleanly.")
    ap.add_argument("--save-log", type=str, default=None, help="Save JSON execution & metrics log.")
    ap.add_argument("--save-video", type=str, default=None, help="Save MuJoCo MP4 video recording.")
    return ap


def _build_recognizer(cfg: VoiceConfig, *, model_size: str | None = None, model_dir: str | None = None) -> FasterWhisperRecognizer:
    eff_model = str(model_dir) if model_dir else (model_size or cfg.stt_model_size)
    return FasterWhisperRecognizer(
        model_size=eff_model,
        device=cfg.stt_device,
        compute_type=cfg.stt_compute_type,
        language=cfg.stt_language,
        local_files_only=cfg.stt_local_files_only,
        download_root=cfg.stt_download_root,
        cpu_threads=cfg.stt_cpu_threads,
        beam_size=cfg.stt_beam_size,
    )


def _list_audio_devices_cli() -> int:
    try:
        devices = SoundDeviceAudioInput.list_devices()
    except AudioCaptureError as exc:
        print(f"Microphone enumeration failed: {exc}", file=sys.stderr)
        return 4
    if not devices:
        print("No audio input devices found.", file=sys.stderr)
        return 4
    try:
        default_dev = SoundDeviceAudioInput.resolve_device_info(None)
        default_idx = default_dev.index
    except AudioCaptureError:
        default_idx = -1
    print("=== Available Audio Input Devices ===")
    for dev in devices:
        tag = " [DEFAULT]" if dev.index == default_idx else ""
        print(
            f"  [{dev.index}] {dev.name}{tag} | hostapi={dev.hostapi} | "
            f"channels={dev.max_input_channels} | default_sr={dev.default_samplerate_hz:.0f} Hz"
        )
    return 0


def _draw_status_hud(frame: Any, status_text: str) -> Any:
    out = frame.copy()
    cv2.rectangle(out, (0, 0), (out.shape[1], 32), (20, 24, 30), -1)
    cv2.putText(
        out,
        f"G1 Voice Assistant | {status_text} | [q] quit  [e] E-STOP",
        (10, 22),
        cv2.FONT_HERSHEY_SIMPLEX,
        0.52,
        (235, 245, 245),
        1,
        cv2.LINE_AA,
    )
    return out


def main(argv: list[str] | None = None) -> int:
    args = build_arg_parser().parse_args(argv)

    if args.list_devices:
        return _list_audio_devices_cli()

    cfg_path = PROJECT_ROOT / args.config if not Path(args.config).is_absolute() else Path(args.config)
    cfg = VoiceConfig.from_file(cfg_path) if cfg_path.exists() else VoiceConfig()

    input_mode = args.input_mode
    if input_mode is None:
        input_mode = "text" if args.text is not None else ("wav" if args.file is not None else "microphone")

    # Determine operational mode cleanly while preserving legacy defaults
    mode = args.mode or "simulation"
    if mode == "simulation" and args.backend == "unitree":
        # Hardware stays safety-disabled identically to existing CLI behavior
        hw = UnitreeG1HardwareBackend(estop=EmergencyStopController())
        hw_status = hw.backend_status()
        print("=== Robot Backend Status ===")
        print(json.dumps(hw_status.to_dict(), indent=2))
        print(f"Backend refused execution safely: {hw_status.reason}", file=sys.stderr)
        hw.close()
        return 2

    if mode == "diagnostic":
        report = run_startup_checks(
            mode="diagnostic",
            input_mode=input_mode,
            voice_cfg=cfg,
            device=args.device,
            model_size=args.model_size,
            model_dir=args.model_dir,
            check_microphone=(input_mode == "microphone" or args.check_only),
            check_asr=((input_mode in ("microphone", "wav") and args.mock_transcript is None) or args.check_only),
            safety_initialized_ok=True,
        )
        if args.check_only or not report.ready:
            print(report.format_report())
        if args.check_only:
            return 0 if report.ready else (4 if any(not c.ok and "Microphone" in c.name for c in report.checks if c.required) else 3)
        if not report.ready:
            mic_failed = any(not c.ok and c.required and "Microphone" in c.name for c in report.checks)
            return 4 if mic_failed else 3

        mic_label = (
            f"[{report.active_microphone.index}] {report.active_microphone.name}"
            if report.active_microphone is not None
            else "None (non-mic input)"
        )
        asr_label = (
            f"Faster Whisper ({args.model_dir or args.model_size or cfg.stt_model_size})"
            if args.mock_transcript is None
            else "Callable mock transcript (offline test)"
        )
        parser = NaturalLanguageCommandParser(min_transcription_confidence=cfg.min_transcription_confidence)
        session = VoiceAssistantSession(
            mode="diagnostic",
            parser=parser,
            microphone_label=mic_label,
            asr_label=asr_label,
        )
        vad = create_vad(
            cfg.vad_backend,
            config=cfg.to_vad_config(),
            silero_model_path=cfg.silero_model_path,
        )
        turns = []
        if input_mode == "text":
            if not args.text:
                print("--text is required for `--input text`", file=sys.stderr)
                return 2
            session.print_banner()
            turns.append(session.execute_text_command(args.text, source_type="text"))
        elif input_mode == "interactive-text":
            turns = session.run_text_repl(max_commands=args.max_commands)
        elif input_mode == "wav":
            if not args.file:
                print("--file is required for `--input wav`", file=sys.stderr)
                return 2
            recognizer = (
                CallableSpeechRecognizer(
                    lambda a, sr: TranscriptionResult(
                        transcription=str(args.mock_transcript),
                        confidence=0.95,
                        language=cfg.stt_language or "en",
                        duration_s=len(a) / float(max(sr, 1)),
                        is_complete=True,
                        backend="simulated_callable_asr",
                    ),
                    backend_name="simulated_callable_asr",
                )
                if args.mock_transcript is not None
                else _build_recognizer(cfg, model_size=args.model_size, model_dir=args.model_dir)
            )
            session.print_banner()
            src = WavFileAudioInput(args.file, chunk_duration_ms=cfg.chunk_duration_ms)
            turns = session.run_microphone_loop(src, vad, recognizer, max_commands=args.max_commands)
        else:
            dev_sel: int | str | None = int(args.device) if (args.device and args.device.isdigit()) else (args.device or cfg.device)
            mic = SoundDeviceAudioInput(
                sample_rate_hz=cfg.sample_rate_hz,
                chunk_duration_ms=cfg.chunk_duration_ms,
                device=dev_sel,
                max_queue_chunks=cfg.max_queue_chunks,
            )
            recognizer = _build_recognizer(cfg, model_size=args.model_size, model_dir=args.model_dir)
            turns = session.run_microphone_loop(mic, vad, recognizer, max_commands=args.max_commands)

        if args.save_log:
            lp = Path(args.save_log)
            lp.parent.mkdir(parents=True, exist_ok=True)
            lp.write_text(
                json.dumps({"mode": "diagnostic", "startup": report.to_dict(), "turns": [t.to_dict() for t in turns]}, indent=2),
                encoding="utf-8",
            )
        return 0

    # Simulation mode (`--mode simulation` or legacy non-`--mode` CLI calls)
    estop = EmergencyStopController()
    robot: RobotInterface | None = None
    manip_ctx: ManipulationContext | None = None
    ext_cam: CameraInterface | None = None

    # Pre-check lightweight requirements BEFORE instantiating MuJoCo if running check_only or mic/ASR missing
    if args.mode == "simulation" and (args.check_only or input_mode == "microphone"):
        pre_report = run_startup_checks(
            mode="simulation",
            input_mode=input_mode,
            voice_cfg=cfg,
            device=args.device,
            model_size=args.model_size,
            model_dir=args.model_dir,
            check_microphone=True,
            check_asr=True,
            mujoco_initialized_ok=None,
            safety_initialized_ok=True,
        )
        if not args.check_only and not pre_report.ready:
            print(pre_report.format_report())
            mic_failed = any(not c.ok and c.required and "Microphone" in c.name for c in pre_report.checks)
            return 4 if mic_failed else 3

    try:
        try:
            if args.backend == "mujoco-kinematic" and args.mode != "simulation":
                robot = MuJoCoKinematicRobotBackend(estop=estop)
            else:
                robot = MuJoCoDynamicRobotBackend(estop=estop)
            status = robot.backend_status()
            mj_init_ok = bool(status.available and status.ready)
            mj_init_detail = f"{status.backend_name} ({status.simulation_mode}, {status.controlled_dof} DoF)"
        except Exception as exc:
            report = run_startup_checks(
                mode="simulation",
                input_mode=input_mode,
                voice_cfg=cfg,
                device=args.device,
                model_size=args.model_size,
                model_dir=args.model_dir,
                check_microphone=(input_mode == "microphone" or args.check_only),
                check_asr=((input_mode in ("microphone", "wav") and args.mock_transcript is None) or args.check_only),
                mujoco_initialized_ok=False,
                mujoco_detail=f"Initialization error: {exc}",
            )
            print(report.format_report())
            return 2

        if isinstance(robot, MuJoCoDynamicRobotBackend):
            if args.camera == "simulated":
                ext_cam = robot.create_rgbd_camera()
            elif args.camera == "video":
                if not args.video_file:
                    print("--video-file is required with `--camera video`", file=sys.stderr)
                    return 2
                ext_cam = VideoFileCamera(args.video_file)
            else:
                dev_cam = int(args.device) if (args.device and args.device.isdigit()) else 0
                ext_cam = WebcamCamera(device_index=dev_cam)
            manip_ctx = ManipulationContext(
                robot,
                camera=ext_cam,
                detector=OpenCVColorShapeDetector(min_area_px=90.0),
            )

        report = run_startup_checks(
            mode="simulation",
            input_mode=input_mode,
            voice_cfg=cfg,
            device=args.device,
            model_size=args.model_size,
            model_dir=args.model_dir,
            check_microphone=(input_mode == "microphone" or args.check_only),
            check_asr=((input_mode in ("microphone", "wav") and args.mock_transcript is None) or args.check_only),
            mujoco_initialized_ok=mj_init_ok,
            mujoco_detail=mj_init_detail,
            safety_initialized_ok=True,
        )

        if args.check_only:
            print(report.format_report())
            return 0 if report.ready else (4 if any(not c.ok and "Microphone" in c.name for c in report.checks if c.required) else 3)

        if not report.ready:
            print(report.format_report())
            mic_failed = any(not c.ok and c.required and "Microphone" in c.name for c in report.checks)
            return 4 if mic_failed else 3

        if not status.available or not status.ready:
            print(f"Backend refused execution safely: {status.reason}", file=sys.stderr)
            return 2

        registry = create_default_skill_registry(manipulation_context=manip_ctx)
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
            manipulation_context=manip_ctx,
        )

        video_frames: list[Any] = []
        preview_open = bool(args.show)
        user_quit = {"flag": False}
        last_render_t = 0.0
        last_rendered_status = ""

        def _poll_preview_keys() -> None:
            nonlocal preview_open
            key = cv2.waitKey(1) & 0xFF
            if key == ord("q"):
                preview_open = False
                user_quit["flag"] = True
                estop.request_cancel("user_closed_preview", source="ui")
            elif key == ord("e"):
                estop.trigger_estop("operator_hotkey_e", source="ui")

        def _render_preview(status_label: str) -> None:
            nonlocal preview_open, last_render_t, last_rendered_status
            if not (args.save_video or preview_open):
                return
            if not isinstance(robot, (MuJoCoDynamicRobotBackend, MuJoCoKinematicRobotBackend)):
                return
            now = time.monotonic()
            if status_label != "EXECUTING":
                needs_render = (status_label != last_rendered_status) or ((now - last_render_t) >= 0.50)
                if not needs_render:
                    if preview_open:
                        _poll_preview_keys()
                    return
            last_render_t = now
            last_rendered_status = status_label
            frame = robot.render_bgr()
            if manip_ctx is not None and manip_ctx.perception.last_result is not None and args.camera == "simulated":
                p_res = manip_ctx.perception.last_result
                ov = draw_perception_overlay(
                    p_res.frame.color_bgr,
                    p_res.scene_objects,
                    latency_ms=p_res.latency_ms,
                )
                frame[-190:-10, 10:250] = cv2.resize(ov, (240, 180))
            if args.save_video and status_label == "EXECUTING":
                video_frames.append(frame)
            if preview_open:
                hud = _draw_status_hud(frame, status_label)
                cv2.imshow("Unitree G1 Voice Assistant", hud)
                _poll_preview_keys()

        def _on_step(step_idx: int, _state: Any) -> None:
            if step_idx % 2 == 0:
                _render_preview("EXECUTING")

        if preview_open:
            _render_preview("LISTENING")

        mic_label = (
            f"[{report.active_microphone.index}] {report.active_microphone.name}"
            if report.active_microphone is not None
            else "None (non-mic input)"
        )
        asr_label = (
            f"Faster Whisper ({args.model_dir or args.model_size or cfg.stt_model_size})"
            if args.mock_transcript is None
            else "Callable mock transcript (offline test)"
        )
        session = VoiceAssistantSession(
            mode="simulation",
            parser=parser,
            validator=validator,
            manager=manager,
            manipulation_context=manip_ctx,
            microphone_label=mic_label,
            asr_label=asr_label,
        )

        vad_cfg = cfg.to_vad_config()
        vad = create_vad(cfg.vad_backend, config=vad_cfg, silero_model_path=cfg.silero_model_path)

        t0 = time.perf_counter()
        records: list[TaskRecord] = []
        turns = []

        if args.mode is None:
            # Legacy CLI behavior preserved cleanly for automated smoke scripts & callers
            print("=== Robot Backend Status ===")
            print(json.dumps(status.to_dict(), indent=2))
            if input_mode == "text":
                if not args.text:
                    print("--text is required for `--input text`", file=sys.stderr)
                    return 2
                records.append(manager.execute_text(args.text, on_step=_on_step))
            elif input_mode == "interactive-text":
                turns = session.run_text_repl(max_commands=args.max_commands, on_step=_on_step)
                records = [t.task_record for t in turns if t.task_record is not None]
            elif input_mode == "wav":
                if not args.file:
                    print("--file is required for `--input wav`", file=sys.stderr)
                    return 2
                recognizer = (
                    CallableSpeechRecognizer(
                        lambda a, sr: TranscriptionResult(
                            transcription=str(args.mock_transcript),
                            confidence=0.95,
                            language=cfg.stt_language or "en",
                            duration_s=len(a) / float(max(sr, 1)),
                            is_complete=True,
                            backend="simulated_callable_asr",
                        ),
                        backend_name="simulated_callable_asr",
                    )
                    if args.mock_transcript is not None
                    else _build_recognizer(cfg, model_size=args.model_size, model_dir=args.model_dir)
                )
                audio_src = WavFileAudioInput(args.file, chunk_duration_ms=cfg.chunk_duration_ms)
                records = manager.execute_audio_stream(audio_src, vad, recognizer, source_type="wav", on_step=_on_step)
            else:
                # Legacy microphone capture with startup validation
                dev_sel = int(args.device) if (args.device and args.device.isdigit()) else cfg.device
                mic = SoundDeviceAudioInput(
                    sample_rate_hz=cfg.sample_rate_hz,
                    chunk_duration_ms=cfg.chunk_duration_ms,
                    device=dev_sel,
                    max_queue_chunks=cfg.max_queue_chunks,
                )
                recognizer = _build_recognizer(cfg, model_size=args.model_size, model_dir=args.model_dir)
                turns = session.run_microphone_loop(
                    mic,
                    vad,
                    recognizer,
                    max_commands=args.max_commands,
                    should_stop=lambda: user_quit["flag"],
                    on_step=_on_step,
                    on_idle_tick=_render_preview,
                )
                records = [t.task_record for t in turns if t.task_record is not None]
        else:
            # Explicit `--mode simulation` interactive path
            if input_mode == "text":
                if not args.text:
                    print("--text is required for `--input text`", file=sys.stderr)
                    return 2
                session.print_banner()
                turns = [session.execute_text_command(args.text, source_type="text", on_step=_on_step)]
            elif input_mode == "interactive-text":
                turns = session.run_text_repl(max_commands=args.max_commands, on_step=_on_step)
            elif input_mode == "wav":
                if not args.file:
                    print("--file is required for `--input wav`", file=sys.stderr)
                    return 2
                recognizer = (
                    CallableSpeechRecognizer(
                        lambda a, sr: TranscriptionResult(
                            transcription=str(args.mock_transcript),
                            confidence=0.95,
                            language=cfg.stt_language or "en",
                            duration_s=len(a) / float(max(sr, 1)),
                            is_complete=True,
                            backend="simulated_callable_asr",
                        ),
                        backend_name="simulated_callable_asr",
                    )
                    if args.mock_transcript is not None
                    else _build_recognizer(cfg, model_size=args.model_size, model_dir=args.model_dir)
                )
                src = WavFileAudioInput(args.file, chunk_duration_ms=cfg.chunk_duration_ms)
                turns = session.run_microphone_loop(
                    src,
                    vad,
                    recognizer,
                    max_commands=args.max_commands,
                    should_stop=lambda: user_quit["flag"],
                    on_step=_on_step,
                    on_idle_tick=_render_preview,
                )
            else:
                dev_sel = int(args.device) if (args.device and args.device.isdigit()) else (args.device or cfg.device)
                mic = SoundDeviceAudioInput(
                    sample_rate_hz=cfg.sample_rate_hz,
                    chunk_duration_ms=cfg.chunk_duration_ms,
                    device=dev_sel,
                    max_queue_chunks=cfg.max_queue_chunks,
                )
                recognizer = _build_recognizer(cfg, model_size=args.model_size, model_dir=args.model_dir)
                turns = session.run_microphone_loop(
                    mic,
                    vad,
                    recognizer,
                    max_commands=args.max_commands,
                    should_stop=lambda: user_quit["flag"],
                    on_step=_on_step,
                    on_idle_tick=_render_preview,
                )
            records = [t.task_record for t in turns if t.task_record is not None]

        elapsed_ms = (time.perf_counter() - t0) * 1000.0
        if args.save_video and not video_frames and isinstance(robot, (MuJoCoDynamicRobotBackend, MuJoCoKinematicRobotBackend)):
            frame = robot.render_bgr()
            if manip_ctx is not None and manip_ctx.perception.last_result is not None and args.camera == "simulated":
                p_res = manip_ctx.perception.last_result
                ov = draw_perception_overlay(p_res.frame.color_bgr, p_res.scene_objects, latency_ms=p_res.latency_ms)
                frame[-190:-10, 10:250] = cv2.resize(ov, (240, 180))
            video_frames = [frame] * 15

        if args.save_video and video_frames:
            vp = Path(args.save_video)
            vp.parent.mkdir(parents=True, exist_ok=True)
            h, w = video_frames[0].shape[:2]
            wr = cv2.VideoWriter(str(vp), cv2.VideoWriter_fourcc(*"mp4v"), 25.0, (w, h))
            for fr in video_frames:
                wr.write(fr)
            wr.release()

        out_payload = {
            "mode": mode,
            "backend_status": status.to_dict(),
            "wall_latency_ms": round(elapsed_ms, 2),
            "rss_mb": round(_read_rss_mb(), 2),
            "perception_stats": manip_ctx.perception.performance_stats() if manip_ctx else None,
            "tasks": [r.to_dict() for r in records],
            "turns": [t.to_dict() for t in turns] if turns else None,
        }
        if args.mode is None:
            print(json.dumps(out_payload, indent=2))
        if args.save_log:
            lp = Path(args.save_log)
            lp.parent.mkdir(parents=True, exist_ok=True)
            lp.write_text(json.dumps(out_payload, indent=2), encoding="utf-8")

        if args.mode == "simulation":
            if input_mode == "text":
                return 0 if (turns and turns[0].result_status in ("COMPLETED", "CANCELLED", "EMERGENCY_STOP")) else 1
            return 0
        if not records or any(r.final_state == "FAILED" for r in records):
            return 1
        return 0
    finally:
        if args.show:
            cv2.destroyAllWindows()
        if manip_ctx is not None:
            manip_ctx.close()
        if robot is not None:
            robot.close()


if __name__ == "__main__":
    raise SystemExit(main())
