"""Interactive voice assistant session, startup diagnostics, and transparent turn logging."""

from __future__ import annotations

from dataclasses import asdict, dataclass, field
import importlib.util
from pathlib import Path
import time
from typing import Any, Callable, TextIO
import sys

from language import (
    ActionType,
    CommandValidator,
    NaturalLanguageCommandParser,
    ParseStatus,
    TaskCommand,
)
from task_manager.executor import TaskExecutionManager, TaskRecord
from task_manager.state_machine import TaskState
from task_manager.task_planner import plan_command_to_skill
from voice.audio_input import AudioCaptureError, AudioDeviceInfo, AudioInputSource, SoundDeviceAudioInput
from voice.config import VoiceConfig
from voice.speech_recognition import (
    ASRAvailability,
    FasterWhisperRecognizer,
    SpeechRecognizer,
    TranscriptionResult,
)
from voice.vad import VoiceActivityDetector

PROJECT_ROOT = Path(__file__).resolve().parents[2]
_ROBOT_MJCF_REL = Path("assets/unitree_g1/g1_with_revo_hands.xml")

_SKILL_CLASS_NAMES: dict[str, str] = {
    "wave": "WaveSkill",
    "raise_hand": "RaiseHandSkill",
    "greet": "GreetSkill",
    "find_object": "FindObjectSkill",
    "point": "PointSkill",
    "reach_object": "ReachObjectSkill",
    "grasp_object": "GraspObjectSkill",
    "lift_object": "LiftObjectSkill",
    "move_object": "MoveObjectSkill",
    "place_object": "PlaceObjectSkill",
    "release_object": "ReleaseObjectSkill",
    "pick_and_place": "PickAndPlaceSkill",
    "emergency_stop": "EmergencyStopController",
    "cancel_task": "TaskCancellation",
}


@dataclass(frozen=True)
class StartupCheckItem:
    """Single pre-flight health check item with actionable fix hint."""

    name: str
    ok: bool
    required: bool
    detail: str
    remediation: str = ""

    def to_dict(self) -> dict[str, Any]:
        return asdict(self)


@dataclass
class StartupCheckReport:
    """Aggregated startup check report for microphone, ASR, configs, MuJoCo, and safety."""

    mode: str
    input_mode: str
    checks: list[StartupCheckItem] = field(default_factory=list)
    active_microphone: AudioDeviceInfo | None = None
    asr_status: ASRAvailability | None = None
    missing_dependencies: list[str] = field(default_factory=list)

    @property
    def ready(self) -> bool:
        return all(c.ok for c in self.checks if c.required)

    def format_report(self) -> str:
        lines = [
            "==================================================",
            "STARTUP PRE-FLIGHT CHECKS",
            "==================================================",
            f"Mode: {self.mode.upper()} | Input: {self.input_mode} | Physical Hardware: DISABLED",
        ]
        if self.active_microphone is not None:
            lines.append(
                f"Active Microphone: [{self.active_microphone.index}] {self.active_microphone.name} "
                f"(default {self.active_microphone.default_samplerate_hz:.0f} Hz)"
            )
        lines.append("-" * 50)
        for item in self.checks:
            tag = "OK" if item.ok else ("FAIL" if item.required else "WARN")
            lines.append(f"[{tag:4s}] {item.name}: {item.detail}")
            if not item.ok and item.remediation:
                for sub in item.remediation.splitlines():
                    lines.append(f"       -> {sub}")
        lines.append("==================================================")
        return "\n".join(lines)

    def to_dict(self) -> dict[str, Any]:
        return {
            "mode": self.mode,
            "input_mode": self.input_mode,
            "ready": self.ready,
            "active_microphone": asdict(self.active_microphone) if self.active_microphone is not None else None,
            "asr_status": asdict(self.asr_status) if self.asr_status is not None else None,
            "missing_dependencies": list(self.missing_dependencies),
            "checks": [c.to_dict() for c in self.checks],
        }


def run_startup_checks(
    *,
    mode: str = "simulation",
    input_mode: str = "microphone",
    voice_cfg: VoiceConfig,
    device: int | str | None = None,
    model_size: str | None = None,
    model_dir: str | None = None,
    check_microphone: bool = True,
    check_asr: bool = True,
    mujoco_initialized_ok: bool | None = None,
    mujoco_detail: str = "",
    safety_initialized_ok: bool = True,
    config_files: tuple[str, ...] = (
        "config/voice.yaml",
        "config/camera.yaml",
        "config/robot_hardware.yaml",
    ),
) -> StartupCheckReport:
    """Runs non-crashing dependency, mic, ASR model, config, robot model, and safety checks."""
    checks: list[StartupCheckItem] = []
    missing_deps: list[str] = []

    # 1. Core Python dependencies
    core_pkgs = ["numpy", "scipy", "cv2"]
    if mode == "simulation":
        core_pkgs.append("mujoco")
    if input_mode == "microphone" or check_microphone:
        core_pkgs.append("sounddevice")

    missing_core = [pkg for pkg in core_pkgs if importlib.util.find_spec(pkg) is None]
    missing_deps.extend(missing_core)
    checks.append(
        StartupCheckItem(
            name="Python core dependencies",
            ok=(len(missing_core) == 0),
            required=True,
            detail=(
                f"Installed: {', '.join(core_pkgs)}"
                if not missing_core
                else f"Missing required packages: {', '.join(missing_core)}"
            ),
            remediation=(
                f".venv/bin/pip install {' '.join('opencv-python' if p == 'cv2' else p for p in missing_core)}"
                if missing_core
                else ""
            ),
        )
    )

    # 2. Configuration files
    missing_cfgs = [c for c in config_files if not (PROJECT_ROOT / c).exists()]
    checks.append(
        StartupCheckItem(
            name="Configuration files",
            ok=(len(missing_cfgs) == 0),
            required=True,
            detail=(
                f"Verified {', '.join(config_files)}"
                if not missing_cfgs
                else f"Missing config file(s): {', '.join(missing_cfgs)}"
            ),
            remediation="Restore missing YAML config files under config/." if missing_cfgs else "",
        )
    )

    # 3. Robot MJCF & MuJoCo simulation checks
    mjcf_path = PROJECT_ROOT / _ROBOT_MJCF_REL
    sim_required = mode == "simulation"
    checks.append(
        StartupCheckItem(
            name="Robot MJCF model",
            ok=mjcf_path.exists(),
            required=sim_required,
            detail=str(mjcf_path) if mjcf_path.exists() else f"Missing {mjcf_path}",
            remediation="Ensure Unitree G1 + Revo hands XML exists at assets/unitree_g1/." if not mjcf_path.exists() else "",
        )
    )
    if mode == "simulation":
        mj_installed = importlib.util.find_spec("mujoco") is not None
        mj_ok = mj_installed and (True if mujoco_initialized_ok is None else bool(mujoco_initialized_ok))
        checks.append(
            StartupCheckItem(
                name="MuJoCo dynamic simulator",
                ok=mj_ok,
                required=True,
                detail=mujoco_detail or ("Ready (`mj_step` dynamic physics)" if mj_ok else "MuJoCo not initialized"),
                remediation="" if mj_ok else "Verify `.venv/bin/pip install mujoco` and `MUJOCO_GL=egl` if headless.",
            )
        )
    else:
        checks.append(
            StartupCheckItem(
                name="MuJoCo simulator",
                ok=True,
                required=False,
                detail="Skipped (diagnostic mode: robot movement disabled)",
            )
        )

    # 4. Safety & hardware interlock
    checks.append(
        StartupCheckItem(
            name="SafetySupervisor & Hardware Interlock",
            ok=bool(safety_initialized_ok),
            required=True,
            detail="EmergencyStopController armed; Unitree physical hardware DISABLED (allow_physical_motion=False)",
        )
    )

    # 5. Microphone check
    active_mic: AudioDeviceInfo | None = None
    if check_microphone:
        req_mic = input_mode == "microphone"
        try:
            sel = int(device) if (device is not None and str(device).isdigit()) else device
            if sel is None:
                sel = voice_cfg.device
            active_mic = SoundDeviceAudioInput.resolve_device_info(sel)
            checks.append(
                StartupCheckItem(
                    name="Microphone input",
                    ok=True,
                    required=req_mic,
                    detail=f"[{active_mic.index}] {active_mic.name} ({active_mic.hostapi}, {active_mic.default_samplerate_hz:.0f} Hz)",
                )
            )
        except AudioCaptureError as exc:
            checks.append(
                StartupCheckItem(
                    name="Microphone input",
                    ok=False,
                    required=req_mic,
                    detail=str(exc),
                    remediation="Connect a microphone or pass `--device <index|name>` (`--list-devices` to inspect).",
                )
            )

    # 6. Faster Whisper & local model check
    asr_status: ASRAvailability | None = None
    if check_asr:
        req_asr = input_mode == "microphone"
        eff_model = model_dir if model_dir else (model_size or voice_cfg.stt_model_size)
        rec = FasterWhisperRecognizer(
            model_size=eff_model,
            device=voice_cfg.stt_device,
            compute_type=voice_cfg.stt_compute_type,
            language=voice_cfg.stt_language,
            local_files_only=voice_cfg.stt_local_files_only,
            download_root=voice_cfg.stt_download_root,
            cpu_threads=voice_cfg.stt_cpu_threads,
        )
        asr_status = rec.check_availability()
        if not asr_status.package_installed:
            missing_deps.append("faster_whisper")
            rem = (
                f"Install faster-whisper: {asr_status.install_command}\n"
                f"{asr_status.model_instructions}"
            )
        elif not asr_status.model_available:
            rem = asr_status.model_instructions
        else:
            rem = ""
        checks.append(
            StartupCheckItem(
                name="Faster Whisper ASR & local model",
                ok=asr_status.available,
                required=req_asr,
                detail=asr_status.reason,
                remediation=rem,
            )
        )

    return StartupCheckReport(
        mode=mode,
        input_mode=input_mode,
        checks=checks,
        active_microphone=active_mic,
        asr_status=asr_status,
        missing_dependencies=sorted(set(missing_deps)),
    )


@dataclass
class AssistantTurnResult:
    """Explicit lifecycle record for a single voice/text command turn."""

    mode: str
    source_type: str
    audio_captured: bool
    speech_recognized: bool
    command_understood: bool
    command_accepted: bool
    task_planned: bool
    task_executed: bool
    result_status: str
    transcription: str
    confidence: float
    action: str | None = None
    arm: str | None = None
    target_object: dict[str, Any] | None = None
    destination: str | None = None
    selected_skill: str | None = None
    skill_params: dict[str, Any] = field(default_factory=dict)
    perception_summary: str = "Not run"
    localization_summary: str = "Not run"
    execution_stages: list[str] = field(default_factory=list)
    clarification_prompt: str | None = None
    failure_reason: str = ""
    task_record: TaskRecord | None = None

    def to_dict(self) -> dict[str, Any]:
        return {
            "mode": self.mode,
            "source_type": self.source_type,
            "audio_captured": self.audio_captured,
            "speech_recognized": self.speech_recognized,
            "command_understood": self.command_understood,
            "command_accepted": self.command_accepted,
            "task_planned": self.task_planned,
            "task_executed": self.task_executed,
            "result_status": self.result_status,
            "transcription": self.transcription,
            "confidence": round(float(self.confidence), 4),
            "action": self.action,
            "arm": self.arm,
            "target_object": self.target_object,
            "destination": self.destination,
            "selected_skill": self.selected_skill,
            "skill_params": dict(self.skill_params),
            "perception_summary": self.perception_summary,
            "localization_summary": self.localization_summary,
            "execution_stages": list(self.execution_stages),
            "clarification_prompt": self.clarification_prompt,
            "failure_reason": self.failure_reason,
            "task_record": self.task_record.to_dict() if self.task_record is not None else None,
        }


class VoiceAssistantSession:
    """Interactive voice/text session controller with transparent stage output."""

    def __init__(
        self,
        *,
        mode: str = "simulation",
        parser: NaturalLanguageCommandParser | None = None,
        validator: CommandValidator | None = None,
        manager: TaskExecutionManager | None = None,
        manipulation_context: Any | None = None,
        microphone_label: str = "None (non-mic input)",
        asr_label: str = "Faster Whisper",
        out: TextIO | None = None,
    ) -> None:
        if mode not in ("diagnostic", "simulation"):
            raise ValueError(f"mode must be 'diagnostic' or 'simulation', got {mode!r}")
        if mode == "simulation" and manager is None:
            raise ValueError("TaskExecutionManager is required for simulation mode")

        self.mode = mode
        self.manager = manager
        self.manipulation_context = manipulation_context
        self.parser = parser if parser is not None else (
            manager.parser if manager is not None else NaturalLanguageCommandParser()
        )
        if validator is not None:
            self.validator = validator
        elif manager is not None:
            self.validator = manager.validator
        else:
            from skills.registry import create_default_skill_registry

            # Determine supported action set without instantiating MuJoCo in diagnostic mode
            all_actions = {a for a in ActionType}
            all_actions.discard(ActionType.HOLD)
            all_actions.discard(ActionType.LOOK_TOWARD)
            _ = create_default_skill_registry
            self.validator = CommandValidator(has_actuated_head=False, allowed_actions=all_actions)

        self.microphone_label = microphone_label
        self.asr_label = asr_label
        self.out = out if out is not None else sys.stdout
        self.turns: list[AssistantTurnResult] = []
        self.current_status: str = "IDLE"

    def _emit(self, line: str) -> None:
        print(line, file=self.out, flush=True)

    def print_banner(self) -> None:
        backend_label = (
            "DISABLED (Diagnostic Mode - No Robot Movement)"
            if self.mode == "diagnostic"
            else "MuJoCo Dynamic Simulator (`mj_step`)"
        )
        self._emit("")
        self._emit("==================================================")
        self._emit("HUMANOID ROBOT VOICE ASSISTANT")
        self._emit("==================================================")
        self._emit(f"Mode:               {self.mode.upper()}")
        self._emit(f"Backend:            {backend_label}")
        self._emit(f"Microphone:         {self.microphone_label}")
        self._emit(f"Speech Recognition: {self.asr_label}")
        self._emit("Robot:              Unitree G1 + Revo Hands")
        self._emit("Physical Hardware:  DISABLED")
        self._emit("==================================================")

    def _extract_perception_and_loc(self, cmd: TaskCommand | None, rec: TaskRecord | None) -> tuple[str, str]:
        if cmd is None or not cmd.requires_vision:
            act = cmd.action.name if cmd is not None else "NONE"
            return (f"Not required for {act}", f"Not required for {act}")

        perc_parts: list[str] = []
        loc_parts: list[str] = []
        ctx = self.manipulation_context
        if ctx is not None:
            last_res = getattr(getattr(ctx, "perception", None), "last_result", None)
            if last_res is not None and getattr(last_res, "scene_objects", None):
                objs = [f"{o.color} {o.object_class} ({o.confidence:.2f})" for o in last_res.scene_objects]
                perc_parts.append(f"{len(objs)} object(s) detected: [{', '.join(objs)}]")
            q_res = getattr(ctx, "last_resolved_query", None)
            if q_res is not None and q_res.localized is not None:
                lo = q_res.localized
                wb = tuple(round(float(v), 3) for v in lo.position_world_m)
                bb = tuple(round(float(v), 3) for v in lo.position_base_m)
                loc_parts.append(
                    f"{lo.color} {lo.object_class} -> world={wb} m, robot_base={bb} m "
                    f"(dist={lo.distance_from_base_m:.2f} m, depth={lo.depth_source})"
                )
            elif q_res is not None and not q_res.found:
                loc_parts.append(f"Target not resolved ({q_res.reason})")

        if not loc_parts and rec is not None and rec.verification_result:
            loc_dict = (rec.verification_result.get("metrics") or {}).get("localized_object")
            if isinstance(loc_dict, dict):
                wb = loc_dict.get("position_world_m")
                bb = loc_dict.get("position_base_m")
                loc_parts.append(
                    f"{loc_dict.get('color')} {loc_dict.get('object_class')} -> "
                    f"world={wb} m, robot_base={bb} m (depth={loc_dict.get('depth_source')})"
                )

        if not perc_parts:
            perc_parts.append("Observed simulation camera frame" if self.mode == "simulation" else "Pending simulation (diagnostic mode)")
        if not loc_parts:
            loc_parts.append("Unavailable" if self.mode == "simulation" else "Pending simulation (diagnostic mode)")
        return "; ".join(perc_parts), "; ".join(loc_parts)

    def _print_turn(self, turn: AssistantTurnResult) -> None:
        self._emit("")
        self._emit("TRANSCRIPTION:")
        self._emit(f"\"{turn.transcription}\" (confidence={turn.confidence:.2f}, source={turn.source_type})")
        self._emit("")
        self._emit("PARSED COMMAND:")
        self._emit(f"Action: {turn.action or 'NONE'}")
        if turn.arm is not None:
            self._emit(f"Arm: {turn.arm}")
        if turn.target_object is not None:
            attrs = turn.target_object.get("attributes") or {}
            self._emit(f"Object: {turn.target_object.get('class')} | Attributes: {attrs}")
        else:
            self._emit("Object: None")
        if turn.destination is not None:
            self._emit(f"Destination: {turn.destination}")
        self._emit("")
        self._emit("VALIDATION:")
        if turn.command_accepted:
            self._emit("ACCEPTED")
        elif turn.result_status == "CLARIFICATION_REQUIRED":
            self._emit("CLARIFICATION_REQUIRED")
            if turn.clarification_prompt:
                self._emit(f"Prompt: {turn.clarification_prompt}")
        elif turn.result_status == "UNSUPPORTED":
            self._emit("UNSUPPORTED")
            self._emit(f"Reason: {turn.failure_reason or 'Unsupported command'}")
        else:
            self._emit(f"REJECTED ({turn.failure_reason})")
        self._emit("")
        self._emit("PLANNING:")
        if turn.task_planned and turn.selected_skill:
            self._emit(f"Selected skill: {turn.selected_skill} | Params: {turn.skill_params}")
        else:
            self._emit("None")
        self._emit("")
        self._emit("PERCEPTION:")
        self._emit(turn.perception_summary)
        self._emit("")
        self._emit("LOCALIZATION:")
        self._emit(turn.localization_summary)
        self._emit("")
        self._emit("EXECUTION:")
        if turn.mode == "diagnostic":
            self._emit("Disabled (diagnostic mode — no robot commands sent)")
        elif turn.execution_stages:
            self._emit(" -> ".join(turn.execution_stages))
        else:
            self._emit("Not executed")
        self._emit("")
        self._emit("RESULT:")
        if turn.failure_reason and turn.result_status not in ("COMPLETED", "DIAGNOSTIC_OK"):
            self._emit(f"{turn.result_status} ({turn.failure_reason})")
        else:
            self._emit(turn.result_status)

    def process_transcription(
        self,
        stt: TranscriptionResult,
        *,
        source_type: str = "microphone",
        audio_captured: bool = True,
        timeout_s: float | None = None,
        on_step: Callable[[int, Any], None] | None = None,
    ) -> AssistantTurnResult:
        """Runs a single TranscriptionResult through NLU, validator, planner, and (in simulation) MuJoCo."""
        text = stt.transcription.strip()
        speech_recognized = bool(text)
        self._emit(f'[ASR] "{text}" (conf={stt.confidence:.2f}, backend={stt.backend or "unknown"})')

        if stt.error == "empty_audio" or not text:
            turn = AssistantTurnResult(
                mode=self.mode,
                source_type=source_type,
                audio_captured=audio_captured,
                speech_recognized=False,
                command_understood=False,
                command_accepted=False,
                task_planned=False,
                task_executed=False,
                result_status="EMPTY_AUDIO" if not text else "REJECTED",
                transcription=text,
                confidence=float(stt.confidence),
                perception_summary="Not run (empty transcription)",
                localization_summary="Not run (empty transcription)",
                clarification_prompt="I did not hear a clear command. Please repeat clearly.",
                failure_reason=stt.error or "empty_transcription",
            )
            self._print_turn(turn)
            self.turns.append(turn)
            return turn

        parse_res = self.parser.parse(stt)
        val_res = self.validator.validate(parse_res)

        cmd = val_res.command
        action_str = cmd.action.name if cmd is not None else None
        arm_str = cmd.arm.value if cmd is not None else None
        obj_dict = cmd.target_object.to_dict() if (cmd is not None and cmd.target_object is not None) else None
        dest_str = cmd.destination.label if (cmd is not None and cmd.destination is not None) else None

        if cmd is not None:
            self._emit(f"[NLU] Action: {cmd.action.name} | Arm: {cmd.arm.value}" + (f" | Object: {obj_dict}" if obj_dict else ""))
        else:
            self._emit(f"[NLU] Status: {parse_res.status.value} ({parse_res.reason})")

        # Determine symbolic skill mapping cleanly before execution
        planned_step = plan_command_to_skill(cmd) if (val_res.valid and cmd is not None) else None
        skill_label: str | None = None
        skill_params: dict[str, Any] = {}
        if cmd is not None and cmd.action == ActionType.STOP:
            skill_label = "EmergencyStopController"
        elif cmd is not None and cmd.action == ActionType.CANCEL:
            skill_label = "TaskCancellation"
        elif planned_step is not None:
            skill_label = _SKILL_CLASS_NAMES.get(planned_step.skill_name, planned_step.skill_name)
            skill_params = dict(planned_step.params)

        if not val_res.valid or cmd is None:
            if parse_res.status == ParseStatus.UNSUPPORTED:
                status_out = "UNSUPPORTED"
                reason = parse_res.reason or "unsupported_command"
            elif val_res.requires_clarification or parse_res.status in (
                ParseStatus.AMBIGUOUS,
                ParseStatus.INCOMPLETE,
                ParseStatus.LOW_CONFIDENCE,
            ):
                status_out = "CLARIFICATION_REQUIRED"
                reason = ";".join(val_res.errors) if val_res.errors else parse_res.reason
            else:
                status_out = "REJECTED"
                reason = ";".join(val_res.errors) if val_res.errors else parse_res.reason

            self._emit(f"[VALIDATION] {status_out}: {reason}")
            turn = AssistantTurnResult(
                mode=self.mode,
                source_type=source_type,
                audio_captured=audio_captured,
                speech_recognized=speech_recognized,
                command_understood=(parse_res.status != ParseStatus.UNSUPPORTED and cmd is not None),
                command_accepted=False,
                task_planned=False,
                task_executed=False,
                result_status=status_out,
                transcription=text,
                confidence=float(stt.confidence),
                action=action_str,
                arm=arm_str,
                target_object=obj_dict,
                destination=dest_str,
                perception_summary="Not run (validation did not accept command)",
                localization_summary="Not run (validation did not accept command)",
                clarification_prompt=val_res.clarification_prompt or parse_res.clarification_prompt,
                failure_reason=reason,
            )
            self._print_turn(turn)
            self.turns.append(turn)
            return turn

        self._emit("[VALIDATION] ACCEPTED")
        if skill_label:
            self._emit(f"[PLANNER] Selected: {skill_label}")

        # Diagnostic mode: stop strictly before any robot execution
        if self.mode == "diagnostic":
            self._emit("[EXECUTION] Skipped (diagnostic mode — robot movement disabled)")
            self._emit("[RESULT] DIAGNOSTIC_OK")
            perc_s, loc_s = self._extract_perception_and_loc(cmd, None)
            turn = AssistantTurnResult(
                mode=self.mode,
                source_type=source_type,
                audio_captured=audio_captured,
                speech_recognized=True,
                command_understood=True,
                command_accepted=True,
                task_planned=bool(skill_label),
                task_executed=False,
                result_status="DIAGNOSTIC_OK",
                transcription=text,
                confidence=float(stt.confidence),
                action=action_str,
                arm=arm_str,
                target_object=obj_dict,
                destination=dest_str,
                selected_skill=skill_label,
                skill_params=skill_params,
                perception_summary=perc_s,
                localization_summary=loc_s,
                execution_stages=["DIAGNOSTIC_DRY_RUN (no robot backend instantiated)"],
            )
            self._print_turn(turn)
            self.turns.append(turn)
            return turn

        # Simulation mode: run through the real TaskExecutionManager & MuJoCoDynamicRobotBackend
        assert self.manager is not None
        self.current_status = "EXECUTING"
        self._emit("[EXECUTION] Running in MuJoCo...")
        rec = self.manager.execute_transcription(
            stt,
            source_type=source_type,
            timeout_s=timeout_s,
            on_step=on_step,
        )
        perc_s, loc_s = self._extract_perception_and_loc(cmd, rec)
        stages = [
            f"{h.get('from_state')}->{h.get('to_state')}({h.get('reason')})"
            for h in rec.state_history
        ]
        if rec.selected_skill:
            skill_label = _SKILL_CLASS_NAMES.get(rec.selected_skill, rec.selected_skill)
        self._emit(f"[RESULT] {rec.final_state}" + (f" ({rec.failure_reason})" if rec.failure_reason else ""))

        turn = AssistantTurnResult(
            mode=self.mode,
            source_type=source_type,
            audio_captured=audio_captured,
            speech_recognized=True,
            command_understood=True,
            command_accepted=True,
            task_planned=bool(rec.selected_skill or skill_label),
            task_executed=bool(rec.execution_result is not None or rec.final_state == TaskState.EMERGENCY_STOP.value),
            result_status=rec.final_state,
            transcription=text,
            confidence=float(stt.confidence),
            action=action_str,
            arm=arm_str,
            target_object=obj_dict,
            destination=dest_str,
            selected_skill=skill_label,
            skill_params=dict(rec.skill_params or skill_params),
            perception_summary=perc_s,
            localization_summary=loc_s,
            execution_stages=stages,
            failure_reason=rec.failure_reason,
            task_record=rec,
        )
        self._print_turn(turn)
        self.turns.append(turn)
        return turn

    def execute_text_command(
        self,
        text: str,
        *,
        source_type: str = "text",
        timeout_s: float | None = None,
        on_step: Callable[[int, Any], None] | None = None,
    ) -> AssistantTurnResult:
        stt = TranscriptionResult(
            transcription=str(text),
            confidence=1.0,
            language="en",
            is_complete=bool(str(text).strip()),
            backend="text_input",
        )
        return self.process_transcription(
            stt,
            source_type=source_type,
            audio_captured=False,
            timeout_s=timeout_s,
            on_step=on_step,
        )

    def run_microphone_loop(
        self,
        audio_source: AudioInputSource,
        vad: VoiceActivityDetector,
        recognizer: SpeechRecognizer,
        *,
        max_commands: int | None = None,
        silence_report_interval_s: float = 10.0,
        should_stop: Callable[[], bool] | None = None,
        on_step: Callable[[int, Any], None] | None = None,
        on_idle_tick: Callable[[str], None] | None = None,
    ) -> list[AssistantTurnResult]:
        """Continuous multi-command listen -> VAD -> ASR -> NLU -> execute -> listen loop."""
        self.print_banner()
        vad.reset()
        audio_source.start()
        results: list[AssistantTurnResult] = []
        speech_announced = False
        last_activity_t = time.monotonic()
        last_idle_tick_t = 0.0
        last_tick_status = ""
        last_dropped_chunks = int(getattr(audio_source, "dropped_chunks", 0))

        def _emit_idle_tick(status_label: str, *, force: bool = False) -> None:
            nonlocal last_idle_tick_t, last_tick_status
            if on_idle_tick is None:
                return
            now = time.monotonic()
            if force or status_label != last_tick_status or (now - last_idle_tick_t) >= 0.10:
                last_idle_tick_t = now
                last_tick_status = status_label
                on_idle_tick(status_label)

        def _calibrate_live_mic() -> None:
            if not isinstance(audio_source, SoundDeviceAudioInput) or not hasattr(vad, "calibrate_noise_floor"):
                return
            cal_chunks = []
            cal_deadline = time.monotonic() + 0.25
            while len(cal_chunks) < 8 and time.monotonic() < cal_deadline:
                if should_stop is not None and should_stop():
                    break
                try:
                    c = audio_source.read_chunk(timeout_s=0.1)
                except AudioCaptureError:
                    break
                if c is not None:
                    cal_chunks.append(c)
            if cal_chunks:
                nf = float(vad.calibrate_noise_floor(cal_chunks))  # type: ignore[attr-defined]
                self._emit(f"[VOICE] Noise floor calibrated ({nf:.4f}).")

        try:
            _calibrate_live_mic()
            self.current_status = "LISTENING"
            self._emit("")
            self._emit("Status: LISTENING (speak naturally; say 'stop' for E-stop or Ctrl+C to quit)")
            while True:
                if should_stop is not None and should_stop():
                    break
                if max_commands is not None and len(results) >= max_commands:
                    break
                if self.mode == "simulation" and self.manager is not None and self.manager.estop.is_estopped:
                    self.current_status = "EMERGENCY_STOP"
                    self._emit("[SAFETY] EMERGENCY_STOP is latched; operator reset required before further motion.")
                    break

                try:
                    chunk = audio_source.read_chunk(timeout_s=0.15)
                except AudioCaptureError as exc:
                    self._emit(f"[ERROR] Microphone audio capture failed: {exc}")
                    break

                cur_dropped = int(getattr(audio_source, "dropped_chunks", 0))
                if cur_dropped > last_dropped_chunks:
                    self._emit(
                        f"[WARN] Audio input dropped {cur_dropped - last_dropped_chunks} chunk(s) (total={cur_dropped})."
                    )
                    last_dropped_chunks = cur_dropped

                _emit_idle_tick(self.current_status)

                if chunk is None:
                    flushed = None if isinstance(audio_source, SoundDeviceAudioInput) else vad.flush()
                    if flushed is not None:
                        self.current_status = "TRANSCRIBING"
                        _emit_idle_tick("TRANSCRIBING", force=True)
                        stt = recognizer.transcribe(
                            flushed.audio,
                            flushed.sample_rate_hz,
                            is_complete=flushed.is_complete,
                        )
                        results.append(
                            self.process_transcription(stt, source_type="microphone", on_step=on_step)
                        )
                        speech_announced = False
                        last_activity_t = time.monotonic()
                        self.current_status = "LISTENING"
                    else:
                        now = time.monotonic()
                        if (now - last_activity_t) >= float(silence_report_interval_s):
                            self._emit("[VOICE] Silence detected; still listening...")
                            last_activity_t = now
                        # If non-streaming finite source ended cleanly, exit loop
                        if not getattr(audio_source, "is_active", True) and not isinstance(audio_source, SoundDeviceAudioInput):
                            break
                        if not isinstance(audio_source, SoundDeviceAudioInput):
                            break
                    continue

                decision, seg = vad.process_chunk(chunk)
                if decision.in_utterance:
                    last_activity_t = time.monotonic()
                    if not speech_announced:
                        speech_announced = True
                        self._emit("[VOICE] Audio detected")
                        _emit_idle_tick("HEARING SPEECH", force=True)

                if seg is None:
                    continue

                speech_announced = False
                self.current_status = "TRANSCRIBING"
                _emit_idle_tick("TRANSCRIBING", force=True)
                stt = recognizer.transcribe(
                    seg.audio,
                    seg.sample_rate_hz,
                    is_complete=seg.is_complete,
                )
                turn = self.process_transcription(stt, source_type="microphone", on_step=on_step)
                results.append(turn)

                # Clear any acoustic noise buffered during robot motion before listening again
                vad.reset()
                if hasattr(audio_source, "flush_queue"):
                    audio_source.flush_queue()
                _calibrate_live_mic()
                last_activity_t = time.monotonic()
                if max_commands is None or len(results) < max_commands:
                    if not (self.mode == "simulation" and self.manager is not None and self.manager.estop.is_estopped):
                        self.current_status = "LISTENING"
                        self._emit("")
                        self._emit("Status: LISTENING")
        except KeyboardInterrupt:
            self._emit("\n[VOICE] Session stopped by operator (KeyboardInterrupt).")
        finally:
            audio_source.stop()
            self.current_status = "IDLE"
        return results

    def run_text_repl(
        self,
        *,
        input_fn: Callable[[str], str] = input,
        max_commands: int | None = None,
        on_step: Callable[[int, Any], None] | None = None,
    ) -> list[AssistantTurnResult]:
        """Interactive multi-command text loop sharing the exact NLU/validation/MuJoCo pipeline."""
        self.print_banner()
        results: list[AssistantTurnResult] = []
        self._emit("Interactive text mode active. Type a command (or 'quit' / 'exit' to stop).")
        while max_commands is None or len(results) < max_commands:
            try:
                line = input_fn("\nCommand> ").strip()
            except EOFError:
                break
            if not line:
                continue
            if line.lower() in ("quit", "exit"):
                break
            results.append(self.execute_text_command(line, source_type="interactive_text", on_step=on_step))
            if self.mode == "simulation" and self.manager is not None and self.manager.estop.is_estopped:
                self._emit("[SAFETY] EMERGENCY_STOP latched. Type `reset` is disabled for safety; restart with operator confirmation.")
                break
        return results
