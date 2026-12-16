"""Unified Voice-Controlled, Vision-Guided Humanoid Robot Assistant CLI (Phases 1-9)."""

from __future__ import annotations

import argparse
from dataclasses import asdict
import importlib.util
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
from task_manager import TaskExecutionManager, TaskRecord
from voice import (
    BufferAudioInput,
    CallableSpeechRecognizer,
    FasterWhisperRecognizer,
    SoundDeviceAudioInput,
    TranscriptionResult,
    VADConfig,
    VoiceConfig,
    WavFileAudioInput,
    create_speech_recognizer,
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
        "--backend",
        choices=("mujoco-kinematic", "mujoco-dynamic", "unitree"),
        default="mujoco-dynamic",
        help="Execution backend (`unitree` is safety-disabled unless SDK & operator flags exist).",
    )
    ap.add_argument(
        "--input",
        dest="input_mode",
        choices=("microphone", "wav", "text"),
        default=None,
        help="Command input mode.",
    )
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
    ap.add_argument("--duration-s", type=float, default=4.0, help="Microphone capture window seconds.")
    ap.add_argument("--config", type=str, default="config/voice.yaml")
    ap.add_argument("--show", action="store_true", help="Display OpenCV preview window cleanly.")
    ap.add_argument("--save-log", type=str, default=None, help="Save JSON execution & metrics log.")
    ap.add_argument("--save-video", type=str, default=None, help="Save MuJoCo MP4 video recording.")
    return ap


def _check_real_asr_ready(cfg: VoiceConfig) -> tuple[bool, str]:
    if importlib.util.find_spec("faster_whisper") is None:
        return False, (
            "Live ASR (`faster-whisper`) is not installed in `.venv`. "
            "Use `--input text` or `--input wav --mock-transcript ...`."
        )
    rec = FasterWhisperRecognizer(
        model_size=cfg.stt_model_size,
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
        input_mode = "text" if args.text is not None else ("wav" if args.file is not None else "microphone")

    cfg_path = PROJECT_ROOT / args.config if not Path(args.config).is_absolute() else Path(args.config)
    cfg = VoiceConfig.from_file(cfg_path) if cfg_path.exists() else VoiceConfig()

    estop = EmergencyStopController()
    robot: RobotInterface
    if args.backend == "mujoco-dynamic":
        robot = MuJoCoDynamicRobotBackend(estop=estop)
    elif args.backend == "mujoco-kinematic":
        robot = MuJoCoKinematicRobotBackend(estop=estop)
    else:
        robot = UnitreeG1HardwareBackend(estop=estop)

    status = robot.backend_status()
    print("=== Robot Backend Status ===")
    print(json.dumps(status.to_dict(), indent=2))
    if not status.available or not status.ready:
        print(f"Backend refused execution safely: {status.reason}", file=sys.stderr)
        robot.close()
        return 2

    manip_ctx: ManipulationContext | None = None
    ext_cam: CameraInterface | None = None
    try:
        if isinstance(robot, MuJoCoDynamicRobotBackend):
            if args.camera == "simulated":
                ext_cam = robot.create_rgbd_camera()
            elif args.camera == "video":
                if not args.video_file:
                    print("--video-file is required with `--camera video`", file=sys.stderr)
                    return 2
                ext_cam = VideoFileCamera(args.video_file)
            else:
                dev = int(args.device) if (args.device and args.device.isdigit()) else 0
                ext_cam = WebcamCamera(device_index=dev)
            manip_ctx = ManipulationContext(
                robot,
                camera=ext_cam,
                detector=OpenCVColorShapeDetector(min_area_px=90.0),
            )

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

        def _on_step(step_idx: int, _state: Any) -> None:
            nonlocal preview_open
            if step_idx % 2 == 0 and (args.save_video or preview_open):
                if isinstance(robot, (MuJoCoDynamicRobotBackend, MuJoCoKinematicRobotBackend)):
                    frame = robot.render_bgr()
                    if manip_ctx is not None and manip_ctx.perception.last_result is not None and args.camera == "simulated":
                        # Compose side-by-side overview + perception view for video clarity
                        p_res = manip_ctx.perception.last_result
                        ov = draw_perception_overlay(
                            p_res.frame.color_bgr,
                            p_res.scene_objects,
                            latency_ms=p_res.latency_ms,
                        )
                        ov_resized = cv2.resize(ov, (240, 180))
                        frame[-190:-10, 10:250] = ov_resized
                    if args.save_video:
                        video_frames.append(frame)
                    if preview_open:
                        cv2.imshow("Unitree G1 Voice Assistant", frame)
                        if (cv2.waitKey(1) & 0xFF) == ord("q"):
                            preview_open = False
                            estop.request_cancel("user_closed_preview", source="ui")

        t0 = time.perf_counter()
        records: list[TaskRecord] = []
        if input_mode == "text":
            if not args.text:
                print("--text is required for `--input text`", file=sys.stderr)
                return 2
            records.append(manager.execute_text(args.text, on_step=_on_step))
        elif input_mode == "wav":
            if not args.file:
                print("--file is required for `--input wav`", file=sys.stderr)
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
            )
            if args.mock_transcript is not None:
                recognizer = CallableSpeechRecognizer(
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
            else:
                ok_asr, msg_asr = _check_real_asr_ready(cfg)
                if not ok_asr:
                    print(f"ASR unavailable: {msg_asr}", file=sys.stderr)
                    return 3
                recognizer = create_speech_recognizer(cfg.stt_backend, model_size=cfg.stt_model_size)
            audio_src = WavFileAudioInput(args.file, chunk_duration_ms=cfg.chunk_duration_ms)
            records = manager.execute_audio_stream(audio_src, vad, recognizer, source_type="wav", on_step=_on_step)
        elif input_mode == "microphone":
            ok_asr, msg_asr = _check_real_asr_ready(cfg)
            print(f"Live ASR ready: {ok_asr} ({msg_asr})")
            if not ok_asr:
                return 3
            recognizer = create_speech_recognizer(cfg.stt_backend, model_size=cfg.stt_model_size)
            vad = create_vad(cfg.vad_backend)
            dev = int(args.device) if (args.device and args.device.isdigit()) else cfg.device
            mic = SoundDeviceAudioInput(sample_rate_hz=cfg.sample_rate_hz, chunk_duration_ms=cfg.chunk_duration_ms, device=dev)
            captured = []
            mic.start()
            t_end = time.monotonic() + float(args.duration_s)
            try:
                while time.monotonic() < t_end:
                    c = mic.read_chunk()
                    if c is not None:
                        captured.append(c.samples)
            finally:
                mic.stop()
            import numpy as np

            mono = np.concatenate(captured) if captured else np.zeros(0, dtype=np.float32)
            records = manager.execute_audio_stream(
                BufferAudioInput(mono, sample_rate_hz=cfg.sample_rate_hz, chunk_duration_ms=cfg.chunk_duration_ms),
                vad,
                recognizer,
                source_type="microphone",
                on_step=_on_step,
            )

        elapsed_ms = (time.perf_counter() - t0) * 1000.0
        if args.save_video and not video_frames and isinstance(robot, (MuJoCoDynamicRobotBackend, MuJoCoKinematicRobotBackend)):
            # Non-motion vision commands (e.g., FindObjectSkill): capture representative scene frame.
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
            "backend_status": status.to_dict(),
            "wall_latency_ms": round(elapsed_ms, 2),
            "rss_mb": round(_read_rss_mb(), 2),
            "perception_stats": manip_ctx.perception.performance_stats() if manip_ctx else None,
            "tasks": [r.to_dict() for r in records],
        }
        print(json.dumps(out_payload, indent=2))
        if args.save_log:
            lp = Path(args.save_log)
            lp.parent.mkdir(parents=True, exist_ok=True)
            lp.write_text(json.dumps(out_payload, indent=2), encoding="utf-8")

        if not records or any(r.final_state == "FAILED" for r in records):
            return 1
        return 0
    finally:
        if args.show:
            cv2.destroyAllWindows()
        if manip_ctx is not None:
            manip_ctx.close()
        robot.close()


if __name__ == "__main__":
    raise SystemExit(main())
