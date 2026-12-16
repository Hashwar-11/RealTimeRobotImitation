"""Central TaskExecutionManager coordinating voice, NLU, 15-state FSM, skills, and safety."""

from __future__ import annotations

from dataclasses import asdict, dataclass, field
import json
from pathlib import Path
import threading
import time
from typing import Any, Callable
import uuid

from language.command_parser import NaturalLanguageCommandParser
from language.command_validator import CommandValidator
from language.task_schema import (
    ActionType,
    ArmSide,
    ParseResult,
    TaskCommand,
    ValidationResult,
)
from robot.robot_interface import RobotInterface
from robot.robot_state import RobotState
from safety.emergency_stop import EmergencyStopController, EmergencyStopState
from skills.registry import SkillRegistry
from task_manager.state_machine import TaskState, TaskStateMachine
from task_manager.task_planner import plan_command_to_skill
from voice.audio_input import AudioInputSource
from voice.speech_recognition import SpeechRecognizer, TranscriptionResult
from voice.vad import VoiceActivityDetector


@dataclass
class TaskRecord:
    """Complete structured audit log of one voice/text command lifecycle."""

    task_id: str
    source_type: str
    original_text: str
    transcription: dict[str, Any] | None = None
    parsed: dict[str, Any] | None = None
    validation: dict[str, Any] | None = None
    selected_skill: str | None = None
    skill_params: dict[str, Any] = field(default_factory=dict)
    feasibility_ok: bool = False
    feasibility_reason: str = ""
    execution_result: dict[str, Any] | None = None
    verification_result: dict[str, Any] | None = None
    final_state: str = TaskState.IDLE.value
    state_history: list[dict[str, Any]] = field(default_factory=list)
    failure_reason: str = ""
    started_at_s: float = 0.0
    ended_at_s: float = 0.0
    duration_s: float = 0.0

    def to_dict(self) -> dict[str, Any]:
        return {
            "task_id": self.task_id,
            "source_type": self.source_type,
            "original_text": self.original_text,
            "transcription": self.transcription,
            "parsed": self.parsed,
            "validation": self.validation,
            "selected_skill": self.selected_skill,
            "skill_params": dict(self.skill_params),
            "feasibility_ok": bool(self.feasibility_ok),
            "feasibility_reason": self.feasibility_reason,
            "execution_result": self.execution_result,
            "verification_result": self.verification_result,
            "final_state": self.final_state,
            "state_history": list(self.state_history),
            "failure_reason": self.failure_reason,
            "started_at_s": round(float(self.started_at_s), 6),
            "ended_at_s": round(float(self.ended_at_s), 6),
            "duration_s": round(float(self.duration_s), 6),
        }


def build_skill_params_for_command(cmd: TaskCommand) -> dict[str, Any]:
    """Maps a validated symbolic TaskCommand into typed skill parameters (no motor values)."""
    planned = plan_command_to_skill(cmd)
    return dict(planned.params) if planned is not None else {}


class TaskExecutionManager:
    """Coordinates voice perception, NLU, 15-state FSM, safety E-Stop, and Skill execution."""

    def __init__(
        self,
        *,
        robot: RobotInterface,
        registry: SkillRegistry,
        estop: EmergencyStopController | None = None,
        parser: NaturalLanguageCommandParser | None = None,
        validator: CommandValidator | None = None,
        manipulation_context: Any | None = None,
        log_dir: str | Path | None = None,
    ) -> None:
        self.robot = robot
        self.registry = registry
        self.manipulation_context = manipulation_context
        self.estop = estop if estop is not None else EmergencyStopController()
        self.parser = parser if parser is not None else NaturalLanguageCommandParser()
        has_head = robot.backend_status().has_actuated_head
        self.validator = (
            validator
            if validator is not None
            else CommandValidator(
                has_actuated_head=has_head,
                allowed_actions=set(self.registry.list_actions()),
            )
        )
        self.log_dir = Path(log_dir) if log_dir is not None else None
        self.fsm = TaskStateMachine(TaskState.IDLE)

        self._execution_lock = threading.Lock()
        self._history_lock = threading.Lock()
        self._history: list[TaskRecord] = []

        # Bind E-Stop callback independently of parser/STT.
        self.estop.register_callback(self._on_safety_event)

    @property
    def state(self) -> TaskState:
        return self.fsm.state

    def _on_safety_event(self, estop_state: EmergencyStopState) -> None:
        if estop_state.active:
            self.robot.stop()
            self.fsm.enter_emergency_stop(reason=estop_state.reason or "estop_triggered")
        elif estop_state.cancel_requested:
            self.robot.stop()

    def trigger_emergency_stop(
        self,
        reason: str = "operator_estop",
        *,
        source: str = "manual",
    ) -> EmergencyStopState:
        """Immediately latches E-Stop, stops robot trajectory, and forces FSM to EMERGENCY_STOP."""
        self.robot.stop()
        st = self.estop.trigger_estop(reason=reason, source=source)
        self.fsm.enter_emergency_stop(reason=reason)
        return st

    def cancel_active_task(
        self,
        reason: str = "operator_cancel",
        *,
        source: str = "manual",
    ) -> EmergencyStopState:
        """Requests cancellation of an active skill without latching hardware E-Stop."""
        st = self.estop.request_cancel(reason=reason, source=source)
        self.robot.stop()
        return st

    def reset_emergency_stop(self, *, operator_confirmed: bool = False) -> EmergencyStopState:
        """Clears an active E-Stop latch ONLY when operator confirmation is explicit."""
        st = self.estop.reset(operator_confirmed=operator_confirmed)
        self.fsm.reset_to_idle(
            reason="operator_confirmed_estop_reset",
            operator_confirmed=operator_confirmed,
        )
        return st

    def task_history(self) -> list[TaskRecord]:
        with self._history_lock:
            return list(self._history)

    def _record_task(self, rec: TaskRecord) -> TaskRecord:
        with self._history_lock:
            self._history.append(rec)
        return rec

    def _interrupt_record(
        self,
        *,
        task_id: str,
        source_type: str,
        original_text: str,
        transcription: dict[str, Any] | None,
        parse_res: ParseResult,
        val_res: ValidationResult,
        started: float,
    ) -> TaskRecord:
        assert val_res.command is not None
        if val_res.command.action == ActionType.STOP:
            self.trigger_emergency_stop(
                reason=val_res.command.raw_text or "voice_stop",
                source="voice" if source_type in ("wav", "microphone", "transcription") else "command",
            )
            now = time.monotonic()
            return self._record_task(
                TaskRecord(
                    task_id=task_id,
                    source_type=source_type,
                    original_text=original_text,
                    transcription=transcription,
                    parsed=parse_res.to_dict(),
                    validation=val_res.to_dict(),
                    selected_skill="emergency_stop",
                    final_state=TaskState.EMERGENCY_STOP.value,
                    state_history=[h.to_dict() for h in self.fsm.history],
                    started_at_s=started,
                    ended_at_s=now,
                    duration_s=now - started,
                )
            )

        self.cancel_active_task(
            reason=val_res.command.raw_text or "voice_cancel",
            source="voice" if source_type in ("wav", "microphone", "transcription") else "command",
        )
        # If no active skill holds the execution lock, transition FSM cleanly through CANCELLED -> IDLE.
        if self._execution_lock.acquire(blocking=False):
            try:
                if self.fsm.can_transition(TaskState.CANCELLED):
                    self.fsm.transition(
                        TaskState.CANCELLED,
                        reason=val_res.command.raw_text or "cancel_command",
                    )
                    self.estop.clear_cancel()
                    self.fsm.reset_to_idle(reason="cancel_command")
            finally:
                self._execution_lock.release()
        now = time.monotonic()
        return self._record_task(
            TaskRecord(
                task_id=task_id,
                source_type=source_type,
                original_text=original_text,
                transcription=transcription,
                parsed=parse_res.to_dict(),
                validation=val_res.to_dict(),
                selected_skill="cancel_task",
                final_state=TaskState.CANCELLED.value,
                state_history=[h.to_dict() for h in self.fsm.history],
                started_at_s=started,
                ended_at_s=now,
                duration_s=now - started,
            )
        )

    def execute_text(
        self,
        text: str,
        *,
        timeout_s: float | None = None,
        on_step: Callable[[int, RobotState], None] | None = None,
    ) -> TaskRecord:
        stt = TranscriptionResult(
            transcription=str(text),
            confidence=1.0,
            language="en",
            is_complete=True,
            backend="text_input",
        )
        return self.execute_transcription(
            stt,
            source_type="text",
            timeout_s=timeout_s,
            on_step=on_step,
        )

    def execute_transcription(
        self,
        transcription: TranscriptionResult,
        *,
        source_type: str = "transcription",
        timeout_s: float | None = None,
        on_step: Callable[[int, RobotState], None] | None = None,
        _pre_history_start: int | None = None,
    ) -> TaskRecord:
        """Executes a single transcribed command through NLU -> Validator -> FSM -> Skill."""
        task_id = uuid.uuid4().hex
        started = time.monotonic()
        stt_dict = transcription.to_dict()

        # Priority 1: Check for STOP / CANCEL interrupts even while another task holds the motion lock.
        pre_parse = self.parser.parse(transcription)
        pre_val = self.validator.validate(pre_parse)
        if pre_val.is_emergency_interrupt and pre_val.command is not None:
            return self._interrupt_record(
                task_id=task_id,
                source_type=source_type,
                original_text=transcription.transcription,
                transcription=stt_dict,
                parse_res=pre_parse,
                val_res=pre_val,
                started=started,
            )

        # Priority 2: Enforce E-Stop lock before acquiring execution.
        if self.estop.is_estopped or self.fsm.state == TaskState.EMERGENCY_STOP:
            now = time.monotonic()
            return self._record_task(
                TaskRecord(
                    task_id=task_id,
                    source_type=source_type,
                    original_text=transcription.transcription,
                    transcription=stt_dict,
                    parsed=pre_parse.to_dict(),
                    validation=pre_val.to_dict(),
                    final_state=TaskState.EMERGENCY_STOP.value,
                    state_history=[h.to_dict() for h in self.fsm.history],
                    failure_reason="estop_active_requires_operator_reset",
                    started_at_s=started,
                    ended_at_s=now,
                    duration_s=now - started,
                )
            )

        # Priority 3: Prevent concurrent conflicting motion commands.
        if not self._execution_lock.acquire(blocking=False):
            now = time.monotonic()
            return self._record_task(
                TaskRecord(
                    task_id=task_id,
                    source_type=source_type,
                    original_text=transcription.transcription,
                    transcription=stt_dict,
                    parsed=pre_parse.to_dict(),
                    validation=pre_val.to_dict(),
                    final_state=TaskState.FAILED.value,
                    failure_reason="concurrent_motion_command_rejected",
                    started_at_s=started,
                    ended_at_s=now,
                    duration_s=now - started,
                )
            )

        rec = TaskRecord(
            task_id=task_id,
            source_type=source_type,
            original_text=transcription.transcription,
            transcription=stt_dict,
            started_at_s=started,
        )
        try:
            # Clear stale non-E-Stop cancel signal before beginning a fresh validated task.
            if self.estop.is_cancel_requested and not self.estop.is_estopped:
                self.estop.clear_cancel()

            hist_start = _pre_history_start if _pre_history_start is not None else len(self.fsm.history)
            if self.fsm.state == TaskState.IDLE:
                self.fsm.transition(TaskState.UNDERSTANDING, reason="parse_command")
            elif self.fsm.state == TaskState.TRANSCRIBING:
                self.fsm.transition(TaskState.UNDERSTANDING, reason="parse_transcription")

            parse_res = pre_parse
            rec.parsed = parse_res.to_dict()

            self.fsm.transition(TaskState.VALIDATING, reason="validate_command")
            val_res = self.validator.validate(parse_res)
            rec.validation = val_res.to_dict()

            if not val_res.valid or val_res.command is None:
                reason = ";".join(val_res.errors) if val_res.errors else (parse_res.reason or "invalid_command")
                self.fsm.transition(TaskState.FAILED, reason=reason)
                rec.final_state = TaskState.FAILED.value
                rec.failure_reason = reason
                self.fsm.reset_to_idle(reason="validation_failed")
                return self._finalize_record(rec, hist_start)

            cmd = val_res.command
            if not self.registry.has_action(cmd.action):
                reason = f"no_skill_registered_for_action:{cmd.action.value}"
                self.fsm.transition(TaskState.FAILED, reason=reason)
                rec.final_state = TaskState.FAILED.value
                rec.failure_reason = reason
                self.fsm.reset_to_idle(reason="unregistered_skill")
                return self._finalize_record(rec, hist_start)

            if cmd.requires_vision:
                self.fsm.transition(TaskState.OBSERVING, reason=f"observe_scene:{cmd.action.value}")
                if self.manipulation_context is not None:
                    self.fsm.transition(TaskState.LOCALIZING, reason="localize_3d_objects")
                    localized, obs_reason = self.manipulation_context.observe_and_localize()
                    if not localized:
                        self.fsm.transition(TaskState.FAILED, reason=obs_reason)
                        rec.final_state = TaskState.FAILED.value
                        rec.failure_reason = obs_reason
                        self.fsm.reset_to_idle(reason="observation_failed")
                        return self._finalize_record(rec, hist_start)
                    # Check target disambiguation cleanly before moving joints.
                    obj_spec = cmd.target_object
                    q_res = self.manipulation_context.resolve_target(
                        object_class=obj_spec.object_class if obj_spec else "object",
                        color=obj_spec.attributes.get("color") if obj_spec else None,
                        spatial=obj_spec.attributes.get("spatial") if obj_spec else None,
                    )
                    if q_res.ambiguous:
                        reason = q_res.clarification_prompt or q_res.reason
                        self.fsm.transition(TaskState.FAILED, reason=reason)
                        rec.final_state = TaskState.FAILED.value
                        rec.failure_reason = reason
                        self.fsm.reset_to_idle(reason="ambiguous_visual_target")
                        return self._finalize_record(rec, hist_start)

            self.fsm.transition(TaskState.PLANNING, reason=f"select_skill:{cmd.action.value}")
            skill = self.registry.get_for_action(cmd.action)
            params = build_skill_params_for_command(cmd)
            rec.selected_skill = skill.name
            rec.skill_params = dict(params)

            # Re-check E-Stop before feasibility check.
            if self.estop.is_estopped:
                self.fsm.enter_emergency_stop(reason="estop_before_feasibility")
                rec.final_state = TaskState.EMERGENCY_STOP.value
                rec.failure_reason = f"estop_active:{self.estop.state().reason}"
                return self._finalize_record(rec, hist_start)

            self.fsm.transition(TaskState.FEASIBILITY_CHECK, reason=f"check_feasibility:{skill.name}")
            pre_ok, pre_reason = skill.check_preconditions(self.robot, params, estop=self.estop)
            if not pre_ok:
                if self.estop.is_estopped:
                    self.fsm.enter_emergency_stop(reason=pre_reason)
                    rec.final_state = TaskState.EMERGENCY_STOP.value
                else:
                    self.fsm.transition(TaskState.FAILED, reason=pre_reason)
                    rec.final_state = TaskState.FAILED.value
                    self.fsm.reset_to_idle(reason="precondition_failed")
                rec.feasibility_ok = False
                rec.feasibility_reason = pre_reason
                rec.failure_reason = pre_reason
                return self._finalize_record(rec, hist_start)

            feas_ok, feas_reason = skill.check_feasibility(self.robot, params)
            rec.feasibility_ok = bool(feas_ok)
            rec.feasibility_reason = feas_reason
            if not feas_ok:
                self.fsm.transition(TaskState.FAILED, reason=feas_reason)
                rec.final_state = TaskState.FAILED.value
                rec.failure_reason = feas_reason
                self.fsm.reset_to_idle(reason="feasibility_rejected")
                return self._finalize_record(rec, hist_start)

            self.fsm.transition(TaskState.EXECUTING, reason=f"execute_skill:{skill.name}")
            skill_res = skill.execute(
                self.robot,
                params,
                estop=self.estop,
                cancel_check=lambda: self.estop.is_cancel_requested or self.estop.is_estopped,
                timeout_s=timeout_s,
                on_step=on_step,
            )
            rec.execution_result = skill_res.to_dict()

            if skill_res.estopped or self.estop.is_estopped or self.fsm.state == TaskState.EMERGENCY_STOP:
                self.fsm.enter_emergency_stop(reason=skill_res.failure_reason or "estop_during_execution")
                rec.final_state = TaskState.EMERGENCY_STOP.value
                rec.failure_reason = skill_res.failure_reason or f"estop_active:{self.estop.state().reason}"
                return self._finalize_record(rec, hist_start)

            if skill_res.cancelled:
                if self.fsm.state != TaskState.CANCELLED:
                    self.fsm.transition(TaskState.CANCELLED, reason=skill_res.failure_reason or "cancelled")
                rec.final_state = TaskState.CANCELLED.value
                rec.failure_reason = skill_res.failure_reason or "cancelled_during_execution"
                self.estop.clear_cancel()
                self.fsm.reset_to_idle(reason="task_cancelled")
                return self._finalize_record(rec, hist_start)

            self.fsm.transition(TaskState.VERIFYING, reason=f"verify_skill:{skill.name}")
            rec.verification_result = {
                "verified": bool(skill_res.verified),
                "confidence": float(skill_res.verification_confidence),
                "reason": skill_res.verification_reason,
                "metrics": dict(skill_res.metrics),
            }

            if skill_res.success and skill_res.verified:
                self.fsm.transition(TaskState.COMPLETED, reason=skill_res.verification_reason)
                rec.final_state = TaskState.COMPLETED.value
                self.fsm.reset_to_idle(reason="task_completed")
            else:
                reason = skill_res.failure_reason or "skill_verification_failed"
                self.fsm.transition(TaskState.FAILED, reason=reason)
                rec.final_state = TaskState.FAILED.value
                rec.failure_reason = reason
                self.fsm.reset_to_idle(reason="task_failed")
            return self._finalize_record(rec, hist_start)
        except Exception as exc:
            if not self.estop.is_estopped and self.fsm.state not in (
                TaskState.IDLE,
                TaskState.EMERGENCY_STOP,
            ):
                if self.fsm.can_transition(TaskState.FAILED):
                    self.fsm.transition(TaskState.FAILED, reason=f"exception:{exc}")
                    self.fsm.reset_to_idle(reason="exception_cleanup")
            rec.final_state = TaskState.EMERGENCY_STOP.value if self.estop.is_estopped else TaskState.FAILED.value
            rec.failure_reason = f"exception:{exc}"
            return self._finalize_record(rec, _pre_history_start or 0)
        finally:
            self._execution_lock.release()

    def _finalize_record(self, rec: TaskRecord, hist_start: int) -> TaskRecord:
        now = time.monotonic()
        rec.ended_at_s = now
        rec.duration_s = max(0.0, now - rec.started_at_s)
        rec.state_history = [h.to_dict() for h in self.fsm.history[hist_start:]]
        return self._record_task(rec)

    def execute_audio_stream(
        self,
        audio_source: AudioInputSource,
        vad: VoiceActivityDetector,
        recognizer: SpeechRecognizer,
        *,
        source_type: str = "wav",
        max_segments: int | None = None,
        timeout_s: float | None = None,
        on_step: Callable[[int, RobotState], None] | None = None,
    ) -> list[TaskRecord]:
        """Consumes speech segments from AudioInput -> VAD -> STT and executes each through the FSM."""
        records: list[TaskRecord] = []
        vad.reset()
        audio_source.start()
        try:
            while True:
                if self.estop.is_estopped:
                    break
                if max_segments is not None and len(records) >= max_segments:
                    break
                if self.fsm.state == TaskState.IDLE:
                    hist_start = len(self.fsm.history)
                    self.fsm.transition(TaskState.LISTENING, reason=f"listen:{source_type}")
                else:
                    hist_start = len(self.fsm.history)

                chunk = audio_source.read_chunk()
                if chunk is None:
                    flushed = vad.flush()
                    if flushed is not None:
                        self.fsm.transition(TaskState.TRANSCRIBING, reason="stt_flushed_segment")
                        stt = recognizer.transcribe(
                            flushed.audio,
                            flushed.sample_rate_hz,
                            is_complete=flushed.is_complete,
                        )
                        records.append(
                            self.execute_transcription(
                                stt,
                                source_type=source_type,
                                timeout_s=timeout_s,
                                on_step=on_step,
                                _pre_history_start=hist_start,
                            )
                        )
                    elif self.fsm.state == TaskState.LISTENING:
                        self.fsm.transition(TaskState.IDLE, reason="end_of_audio_stream")
                    break

                _, seg = vad.process_chunk(chunk)
                if seg is None:
                    # Wait silently until VAD emits a complete segment.
                    continue

                if self.fsm.state == TaskState.IDLE:
                    hist_start = len(self.fsm.history)
                    self.fsm.transition(TaskState.LISTENING, reason=f"listen:{source_type}")
                if self.fsm.state == TaskState.LISTENING:
                    self.fsm.transition(TaskState.TRANSCRIBING, reason="stt_segment")
                stt = recognizer.transcribe(
                    seg.audio,
                    seg.sample_rate_hz,
                    is_complete=seg.is_complete,
                )
                rec = self.execute_transcription(
                    stt,
                    source_type=source_type,
                    timeout_s=timeout_s,
                    on_step=on_step,
                    _pre_history_start=hist_start,
                )
                records.append(rec)
                if max_segments is not None and len(records) >= max_segments:
                    break
        finally:
            audio_source.stop()
            if self.fsm.state == TaskState.LISTENING:
                self.fsm.transition(TaskState.IDLE, reason="stream_closed")
        return records

    def save_log(self, path: str | Path) -> Path:
        out_path = Path(path)
        out_path.parent.mkdir(parents=True, exist_ok=True)
        payload = {
            "backend_status": self.robot.backend_status().to_dict(),
            "estop_state": asdict(self.estop.state()),
            "fsm_state": self.fsm.state.value,
            "tasks": [r.to_dict() for r in self.task_history()],
        }
        out_path.write_text(json.dumps(payload, indent=2), encoding="utf-8")
        return out_path
