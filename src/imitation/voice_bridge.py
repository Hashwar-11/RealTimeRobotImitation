"""Non-blocking voice command override bridge for real-time human imitation."""

from __future__ import annotations

from dataclasses import dataclass
import math
import sys
import threading
import time
from typing import Sequence

import numpy as np

from language import (
    ActionType,
    ArmSide,
    CommandValidator,
    NaturalLanguageCommandParser,
    ParseStatus,
)
from safety import EmergencyStopController
from voice import (
    AudioCaptureError,
    BufferAudioInput,
    SoundDeviceAudioInput,
    SpeechRecognizer,
    TranscriptionResult,
    VoiceActivityDetector,
    VoiceConfig,
    create_speech_recognizer,
    create_vad,
)

_WAVE_BASE_JOINTS: dict[str, dict[str, float]] = {
    "left": {
        "left_shoulder_pitch_joint": -1.20,
        "left_shoulder_roll_joint": 0.68,
        "left_shoulder_yaw_joint": 0.20,
        "left_elbow_joint": 0.55,
        "left_wrist_roll_joint": 0.0,
        "left_wrist_pitch_joint": 0.0,
        "left_wrist_yaw_joint": 0.0,
    },
    "right": {
        "right_shoulder_pitch_joint": -1.20,
        "right_shoulder_roll_joint": -0.68,
        "right_shoulder_yaw_joint": -0.20,
        "right_elbow_joint": 0.55,
        "right_wrist_roll_joint": 0.0,
        "right_wrist_pitch_joint": 0.0,
        "right_wrist_yaw_joint": 0.0,
    },
}

_RAISE_POSE_JOINTS: dict[str, dict[str, float]] = {
    "left": {
        "left_shoulder_pitch_joint": -1.25,
        "left_shoulder_roll_joint": 0.45,
        "left_shoulder_yaw_joint": 0.25,
        "left_elbow_joint": 0.25,
        "left_wrist_roll_joint": 0.0,
        "left_wrist_pitch_joint": 0.0,
        "left_wrist_yaw_joint": 0.0,
    },
    "right": {
        "right_shoulder_pitch_joint": -1.25,
        "right_shoulder_roll_joint": -0.45,
        "right_shoulder_yaw_joint": -0.25,
        "right_elbow_joint": 0.25,
        "right_wrist_roll_joint": 0.0,
        "right_wrist_pitch_joint": 0.0,
        "right_wrist_yaw_joint": 0.0,
    },
}

_ALLOWED_IMITATION_ACTIONS = frozenset(
    {
        ActionType.WAVE,
        ActionType.RAISE_HAND,
        ActionType.GREET,
        ActionType.STOP,
        ActionType.CANCEL,
    }
)


def _quintic(u: float) -> float:
    x = max(0.0, min(1.0, float(u)))
    return x * x * x * (10.0 + x * (-15.0 + 6.0 * x))


def _raised_cosine_envelope(u: float, edge_frac: float = 0.15) -> float:
    if u <= 0.0 or u >= 1.0:
        return 0.0
    if u < edge_frac:
        return 0.5 * (1.0 - math.cos(math.pi * (u / edge_frac)))
    if u > 1.0 - edge_frac:
        return 0.5 * (1.0 - math.cos(math.pi * ((1.0 - u) / edge_frac)))
    return 1.0


def _resolve_arms(arm: ArmSide, *, allow_both: bool = True) -> tuple[str, ...]:
    if arm == ArmSide.LEFT:
        return ("left",)
    if arm == ArmSide.RIGHT:
        return ("right",)
    if arm == ArmSide.BOTH and allow_both:
        return ("left", "right")
    return ("right",)


@dataclass
class _ActiveVoiceGesture:
    action: ActionType
    arms: tuple[str, ...]
    speed_scale: float
    total_duration_s: float
    raw_text: str
    start_s: float = 0.0
    q_start: np.ndarray | None = None


class VoiceCommandOverrideController:
    """Thread-safe voice gesture & E-stop override layer for live human imitation."""

    def __init__(
        self,
        *,
        joint_names: Sequence[str],
        neutral_q: np.ndarray,
        lower_limits: np.ndarray,
        upper_limits: np.ndarray,
        min_transcription_confidence: float = 0.60,
        min_parse_confidence: float = 0.60,
        estop: EmergencyStopController | None = None,
    ) -> None:
        self.joint_names = tuple(joint_names)
        self._name_to_idx = {name: idx for idx, name in enumerate(self.joint_names)}
        self.neutral_q = np.asarray(neutral_q, dtype=np.float64).copy()
        self.lower_limits = np.asarray(lower_limits, dtype=np.float64).copy()
        self.upper_limits = np.asarray(upper_limits, dtype=np.float64).copy()
        self.estop = estop if estop is not None else EmergencyStopController()
        self.parser = NaturalLanguageCommandParser(min_transcription_confidence=min_transcription_confidence)
        self.validator = CommandValidator(
            min_confidence=min_parse_confidence,
            has_actuated_head=False,
            allowed_actions=set(_ALLOWED_IMITATION_ACTIONS),
        )
        self._lock = threading.Lock()
        self._active_gesture: _ActiveVoiceGesture | None = None
        self._estop_hold_q: np.ndarray | None = None
        self._status_text = "LISTENING"
        self._last_transcript = ""

    def set_listener_state(self, state: str) -> None:
        with self._lock:
            if self.estop.is_estopped:
                self._status_text = "E-STOP FROZEN — press [u] to unlock"
                return
            if self._active_gesture is None:
                self._status_text = str(state)

    def unlock_estop(self, *, operator_confirmed: bool = True) -> None:
        with self._lock:
            self.estop.reset(operator_confirmed=operator_confirmed)
            self._estop_hold_q = None
            self._active_gesture = None
            self._status_text = "LISTENING"

    def hud_banner(self, *, muted: bool = False) -> str:
        with self._lock:
            mute_tag = "MUTED [v]" if muted else "MIC ON [v]"
            spoken = f" | Heard: {self._last_transcript!r}" if self._last_transcript else ""
            return f"[VOICE {mute_tag}] {self._status_text}{spoken} | [u]Unlock E-STOP"

    def submit_transcription(
        self,
        stt: TranscriptionResult,
        *,
        now_s: float | None = None,
    ) -> dict[str, object]:
        parse_res = self.parser.parse(stt)
        val_res = self.validator.validate(parse_res)
        now = time.monotonic() if now_s is None else float(now_s)

        with self._lock:
            if stt.transcription.strip():
                self._last_transcript = stt.transcription.strip()

            if not val_res.valid or val_res.command is None:
                err = val_res.errors[0] if val_res.errors else (parse_res.reason or "rejected")
                if not self.estop.is_estopped and self._active_gesture is None:
                    self._status_text = f"IGNORED ({err})"
                return {
                    "accepted": False,
                    "outcome": err,
                    "transcription": stt.transcription,
                    "confidence": round(float(stt.confidence), 4),
                }

            cmd = val_res.command
            if cmd.action == ActionType.STOP:
                self.estop.trigger_estop(cmd.raw_text or "voice_stop", source="voice")
                self._active_gesture = None
                self._status_text = "E-STOP FROZEN — press [u] to unlock"
                return {
                    "accepted": True,
                    "outcome": "EMERGENCY_STOP",
                    "transcription": stt.transcription,
                    "confidence": round(float(stt.confidence), 4),
                }

            if cmd.action == ActionType.CANCEL:
                self.estop.request_cancel(cmd.raw_text or "voice_cancel", source="voice")
                self._active_gesture = None
                self._status_text = "CANCELLED -> MIMICKING"
                return {
                    "accepted": True,
                    "outcome": "CANCELLED",
                    "transcription": stt.transcription,
                    "confidence": round(float(stt.confidence), 4),
                }

            if self.estop.is_estopped:
                self._status_text = "E-STOP FROZEN — press [u] to unlock"
                return {
                    "accepted": False,
                    "outcome": "blocked_by_estop",
                    "transcription": stt.transcription,
                    "confidence": round(float(stt.confidence), 4),
                }

            self.estop.clear_cancel()
            speed = max(0.25, min(1.0, float(cmd.constraints.max_speed_scale)))
            if cmd.action == ActionType.WAVE:
                arms = _resolve_arms(cmd.arm, allow_both=True)
                dur = (0.70 + 2.00 + 0.70) / speed
            elif cmd.action == ActionType.RAISE_HAND:
                arms = _resolve_arms(cmd.arm, allow_both=True)
                dur = (0.85 + 0.75) / speed + 1.30
            elif cmd.action == ActionType.GREET:
                arms = _resolve_arms(cmd.arm, allow_both=False)
                dur = (0.75 + 1.80 + 0.70) / speed
            else:
                return {
                    "accepted": False,
                    "outcome": f"unsupported:{cmd.action.value}",
                    "transcription": stt.transcription,
                    "confidence": round(float(stt.confidence), 4),
                }

            self._active_gesture = _ActiveVoiceGesture(
                action=cmd.action,
                arms=arms,
                speed_scale=speed,
                total_duration_s=dur,
                raw_text=cmd.raw_text,
                start_s=now,
                q_start=None,
            )
            arm_label = "both" if len(arms) == 2 else arms[0]
            self._status_text = f"EXECUTING {cmd.action.value.upper()} ({arm_label})"
            return {
                "accepted": True,
                "outcome": f"EXECUTING:{cmd.action.value}:{arm_label}",
                "transcription": stt.transcription,
                "confidence": round(float(stt.confidence), 4),
            }

    def _overlay_pose(self, q_base_source: np.ndarray, arms: tuple[str, ...], table: dict[str, dict[str, float]]) -> np.ndarray:
        q = np.asarray(q_base_source, dtype=np.float64).copy()
        for side in arms:
            for jname, jval in table[side].items():
                idx = self._name_to_idx.get(jname)
                if idx is not None:
                    q[idx] = float(jval)
            prefix = f"{side}_hand_"
            for idx, jname in enumerate(self.joint_names):
                if jname.startswith(prefix):
                    q[idx] = 0.0
        return q

    def _eval_gesture(self, g: _ActiveVoiceGesture, elapsed: float, q_mimic: np.ndarray) -> np.ndarray:
        assert g.q_start is not None
        speed = g.speed_scale

        if g.action == ActionType.WAVE:
            lift_s = 0.70 / speed
            wave_s = 2.00 / speed
            ret_s = 0.70 / speed
            q_wave_base = self._overlay_pose(q_mimic, g.arms, _WAVE_BASE_JOINTS)
            if elapsed < lift_s:
                w = _quintic(elapsed / max(lift_s, 1e-6))
                return (1.0 - w) * g.q_start + w * q_wave_base
            if elapsed < (lift_s + wave_s):
                u = (elapsed - lift_s) / max(wave_s, 1e-6)
                osc = math.sin(2.0 * math.pi * 2.5 * u) * _raised_cosine_envelope(u)
                q_out = q_wave_base.copy()
                for side in g.arms:
                    sign = 1.0 if side == "left" else -1.0
                    sr_idx = self._name_to_idx.get(f"{side}_shoulder_roll_joint")
                    wy_idx = self._name_to_idx.get(f"{side}_wrist_yaw_joint")
                    if sr_idx is not None:
                        q_out[sr_idx] += sign * 0.22 * osc
                    if wy_idx is not None:
                        q_out[wy_idx] += sign * 0.26 * osc
                return q_out
            w = _quintic((elapsed - lift_s - wave_s) / max(ret_s, 1e-6))
            return (1.0 - w) * q_wave_base + w * q_mimic

        if g.action == ActionType.RAISE_HAND:
            lift_s = 0.85 / speed
            hold_s = 1.30
            ret_s = 0.75 / speed
            q_raise = self._overlay_pose(q_mimic, g.arms, _RAISE_POSE_JOINTS)
            if elapsed < lift_s:
                w = _quintic(elapsed / max(lift_s, 1e-6))
                return (1.0 - w) * g.q_start + w * q_raise
            if elapsed < (lift_s + hold_s):
                return q_raise
            w = _quintic((elapsed - lift_s - hold_s) / max(ret_s, 1e-6))
            return (1.0 - w) * q_raise + w * q_mimic

        # GREET
        raise_s = 0.75 / speed
        wave_s = 1.80 / speed
        ret_s = 0.70 / speed
        q_raise = self._overlay_pose(q_mimic, g.arms, _RAISE_POSE_JOINTS)
        q_wave_base = self._overlay_pose(q_mimic, g.arms, _WAVE_BASE_JOINTS)
        if elapsed < raise_s:
            w = _quintic(elapsed / max(raise_s, 1e-6))
            return (1.0 - w) * g.q_start + w * q_raise
        if elapsed < (raise_s + wave_s):
            u = (elapsed - raise_s) / max(wave_s, 1e-6)
            alpha_pose = _quintic(min(1.0, u / 0.20))
            q_out = (1.0 - alpha_pose) * q_raise + alpha_pose * q_wave_base
            osc = math.sin(2.0 * math.pi * 2.0 * u) * _raised_cosine_envelope(u)
            for side in g.arms:
                sign = 1.0 if side == "left" else -1.0
                sr_idx = self._name_to_idx.get(f"{side}_shoulder_roll_joint")
                wy_idx = self._name_to_idx.get(f"{side}_wrist_yaw_joint")
                if sr_idx is not None:
                    q_out[sr_idx] += sign * 0.22 * osc
                if wy_idx is not None:
                    q_out[wy_idx] += sign * 0.26 * osc
            return q_out
        w = _quintic((elapsed - raise_s - wave_s) / max(ret_s, 1e-6))
        return (1.0 - w) * q_wave_base + w * q_mimic

    def apply_override(
        self,
        q_mimic: np.ndarray,
        q_current: np.ndarray,
        *,
        now_s: float | None = None,
    ) -> tuple[np.ndarray, bool, float | None, float | None]:
        """Returns `(q_target, override_active, left_grip_override, right_grip_override)`."""
        mimic = np.asarray(q_mimic, dtype=np.float64)
        curr = np.asarray(q_current, dtype=np.float64)
        now = time.monotonic() if now_s is None else float(now_s)

        with self._lock:
            if self.estop.is_estopped:
                if self._estop_hold_q is None:
                    self._estop_hold_q = curr.copy()
                self._status_text = "E-STOP FROZEN — press [u] to unlock"
                return np.clip(self._estop_hold_q.copy(), self.lower_limits, self.upper_limits), True, None, None

            self._estop_hold_q = None
            g = self._active_gesture
            if g is None:
                return mimic, False, None, None

            if g.q_start is None:
                g.q_start = curr.copy()

            elapsed = max(0.0, now - g.start_s)
            if elapsed >= g.total_duration_s:
                self._active_gesture = None
                self._status_text = "LISTENING"
                return mimic, False, None, None

            q_out = self._eval_gesture(g, elapsed, mimic)
            l_grip = 0.0 if ("left" in g.arms) else None
            r_grip = 0.0 if ("right" in g.arms) else None
            return np.clip(q_out, self.lower_limits, self.upper_limits), True, l_grip, r_grip


class BackgroundVoiceListener:
    """Daemon thread streaming microphone audio through VAD + ASR into `VoiceCommandOverrideController`."""

    def __init__(
        self,
        override: VoiceCommandOverrideController,
        voice_cfg: VoiceConfig,
        *,
        device: int | str | None = None,
        audio_source: object | None = None,
        vad: VoiceActivityDetector | None = None,
        recognizer: SpeechRecognizer | None = None,
    ) -> None:
        self.override = override
        self.cfg = voice_cfg
        self.device = device if device is not None else voice_cfg.device
        self._audio_source = audio_source
        self._vad = vad
        self._recognizer = recognizer
        self._stop_event = threading.Event()
        self._muted = False
        self._mute_lock = threading.Lock()
        self._thread: threading.Thread | None = None

    @property
    def is_muted(self) -> bool:
        with self._mute_lock:
            return self._muted

    def toggle_mute(self) -> bool:
        with self._mute_lock:
            self._muted = not self._muted
            muted_now = self._muted
        if muted_now:
            self.override.set_listener_state("MUTED")
        else:
            self.override.set_listener_state("LISTENING")
        return muted_now

    def hud_banner(self) -> str:
        return self.override.hud_banner(muted=self.is_muted)

    def start(self) -> None:
        if self._thread is not None and self._thread.is_alive():
            return
        self._stop_event.clear()
        self._thread = threading.Thread(
            target=self._run_loop,
            name="imitation-voice-listener",
            daemon=True,
        )
        self._thread.start()

    def stop(self, timeout_s: float = 2.0) -> None:
        self._stop_event.set()
        if self._thread is not None and self._thread.is_alive():
            self._thread.join(timeout=max(0.1, float(timeout_s)))

    def _calibrate_if_live(self, src: object, vad: VoiceActivityDetector) -> None:
        if not isinstance(src, SoundDeviceAudioInput) or not hasattr(vad, "calibrate_noise_floor"):
            return
        cal_chunks = []
        deadline = time.monotonic() + 0.25
        while len(cal_chunks) < 8 and time.monotonic() < deadline and not self._stop_event.is_set():
            try:
                c = src.read_chunk(timeout_s=0.1)
            except AudioCaptureError:
                break
            if c is not None:
                cal_chunks.append(c)
        if cal_chunks:
            vad.calibrate_noise_floor(cal_chunks)  # type: ignore[attr-defined]

    def _run_loop(self) -> None:
        self.override.set_listener_state("INITIALIZING ASR")
        recognizer = self._recognizer
        if recognizer is None:
            recognizer = create_speech_recognizer(
                self.cfg.stt_backend,
                model_size=self.cfg.stt_model_size,
                device=self.cfg.stt_device,
                compute_type=self.cfg.stt_compute_type,
                language=self.cfg.stt_language,
                local_files_only=self.cfg.stt_local_files_only,
                download_root=self.cfg.stt_download_root,
                cpu_threads=self.cfg.stt_cpu_threads,
                beam_size=self.cfg.stt_beam_size,
            )

        if hasattr(recognizer, "_ensure_model"):
            try:
                recognizer._ensure_model()  # type: ignore[attr-defined]
            except Exception as exc:
                self.override.set_listener_state("ASR UNAVAILABLE")
                print(f"[VOICE ERROR] Speech recognizer unavailable: {exc}", file=sys.stderr, flush=True)
                return

        vad = self._vad or create_vad(
            self.cfg.vad_backend,
            config=self.cfg.to_vad_config(),
            silero_model_path=self.cfg.silero_model_path,
        )
        src = self._audio_source or SoundDeviceAudioInput(
            sample_rate_hz=self.cfg.sample_rate_hz,
            chunk_duration_ms=self.cfg.chunk_duration_ms,
            device=self.device,
            max_queue_chunks=self.cfg.max_queue_chunks,
        )

        vad.reset()
        try:
            src.start()  # type: ignore[attr-defined]
        except Exception as exc:
            self.override.set_listener_state("MIC UNAVAILABLE")
            print(f"[VOICE ERROR] Failed to start microphone: {exc}", file=sys.stderr, flush=True)
            return

        speech_announced = False
        was_muted = False
        try:
            self._calibrate_if_live(src, vad)
            self.override.set_listener_state("LISTENING")
            print("[VOICE] Background voice listener ready (say 'wave', 'raise left hand', 'greet', 'stop', 'cancel').", flush=True)

            while not self._stop_event.is_set():
                if self.is_muted:
                    was_muted = True
                    self._stop_event.wait(0.05)
                    continue
                if was_muted:
                    was_muted = False
                    vad.reset()
                    if hasattr(src, "flush_queue"):
                        src.flush_queue()  # type: ignore[attr-defined]
                    self._calibrate_if_live(src, vad)
                    speech_announced = False
                    self.override.set_listener_state("LISTENING")

                try:
                    chunk = src.read_chunk(timeout_s=0.15)  # type: ignore[attr-defined]
                except AudioCaptureError as exc:
                    self.override.set_listener_state("MIC ERROR")
                    print(f"[VOICE ERROR] Microphone stream failed: {exc}", file=sys.stderr, flush=True)
                    break

                if chunk is None:
                    if not isinstance(src, SoundDeviceAudioInput):
                        tail = vad.flush()
                        if tail is not None:
                            self.override.set_listener_state("TRANSCRIBING")
                            stt = recognizer.transcribe(tail.audio, tail.sample_rate_hz, is_complete=tail.is_complete)
                            res = self.override.submit_transcription(stt)
                            print(
                                f"[VOICE] {stt.transcription!r} (conf={stt.confidence:.2f}) -> {res['outcome']}",
                                flush=True,
                            )
                        if isinstance(src, BufferAudioInput) or not getattr(src, "is_active", True):
                            break
                    continue

                decision, seg = vad.process_chunk(chunk)
                if decision.in_utterance and not speech_announced:
                    speech_announced = True
                    self.override.set_listener_state("HEARING SPEECH")

                if seg is None:
                    continue

                speech_announced = False
                self.override.set_listener_state("TRANSCRIBING")
                stt = recognizer.transcribe(seg.audio, seg.sample_rate_hz, is_complete=seg.is_complete)
                res = self.override.submit_transcription(stt)
                print(
                    f"[VOICE] {stt.transcription!r} (conf={stt.confidence:.2f}) -> {res['outcome']}",
                    flush=True,
                )

                vad.reset()
                if hasattr(src, "flush_queue"):
                    src.flush_queue()  # type: ignore[attr-defined]
                self._calibrate_if_live(src, vad)
        finally:
            try:
                src.stop()  # type: ignore[attr-defined]
            except Exception:
                pass
