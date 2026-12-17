"""Natural-language command parser with explicit ambiguity, confidence, and safety gating."""

from __future__ import annotations

import re
from typing import Any, Protocol

from language.task_schema import (
    ActionType,
    ArmSide,
    DestinationSpec,
    ExecutionConstraints,
    ObjectSpec,
    ParseResult,
    ParseStatus,
    TaskCommand,
)
from voice.speech_recognition import TranscriptionResult


_FORBIDDEN_MOTOR_KEYS = frozenset(
    {
        "joint_angles",
        "q_target",
        "q_ctrl",
        "qpos",
        "torques",
        "trajectory_points",
        "motor_commands",
    }
)

_COLORS = (
    "red",
    "blue",
    "green",
    "yellow",
    "black",
    "white",
    "orange",
    "clear",
    "transparent",
    "silver",
)

_MATERIAL_ATTRS = ("plastic", "metal", "wooden", "glass", "cardboard", "paper")
_SIZE_ATTRS = ("small", "large", "big", "tiny", "tall")

_KNOWN_OBJECTS = {
    "bottle": "bottle",
    "bottles": "bottle",
    "cup": "cup",
    "cups": "cup",
    "mug": "cup",
    "box": "box",
    "boxes": "box",
    "book": "book",
    "books": "book",
    "phone": "phone",
    "phones": "phone",
    "cellphone": "phone",
    "chair": "chair",
    "chairs": "chair",
    "table": "table",
    "tables": "table",
    "desk": "table",
    "door": "door",
    "person": "person",
    "human": "person",
    "user": "person",
    "can": "can",
    "apple": "apple",
}

_DEICTIC_NOUNS = ("that", "this", "it", "something", "thing", "stuff", "one")
_DESTINATIONS = ("table", "desk", "shelf", "counter", "tray", "box", "floor")


class StructuredLLMBackend(Protocol):
    """Optional external LLM hook returning structured task JSON (never motor commands)."""

    def parse_to_structured_dict(self, text: str) -> dict[str, Any]: ...


def _normalize_text(text: str) -> str:
    cleaned = re.sub(r"[^a-z0-9\s'-]+", " ", text.lower())
    return re.sub(r"\s+", " ", cleaned).strip()


def _extract_arm(norm: str) -> ArmSide:
    has_left = bool(re.search(r"\bleft\b", norm))
    has_right = bool(re.search(r"\bright\b", norm))
    has_both = bool(re.search(r"\bboth\b", norm))
    if has_both or (has_left and has_right):
        return ArmSide.BOTH
    if has_left:
        return ArmSide.LEFT
    if has_right:
        return ArmSide.RIGHT
    return ArmSide.AUTO


def _extract_speed_scale(norm: str) -> float:
    if re.search(r"\b(slowly|slow|gently|carefully)\b", norm):
        return 0.45
    return 1.0


def _extract_object_spec(clause: str) -> tuple[ObjectSpec | None, bool]:
    """Extracts structured `ObjectSpec` plus whether a deictic/generic pronoun appeared."""
    tokens = clause.split()
    attrs: dict[str, str] = {}
    matched_class: str | None = None

    for tok in tokens:
        if tok in _COLORS:
            attrs["color"] = tok
        elif tok in _MATERIAL_ATTRS:
            attrs["material"] = tok
        elif tok in _SIZE_ATTRS:
            attrs["size"] = tok
        elif tok in _KNOWN_OBJECTS and matched_class is None:
            matched_class = _KNOWN_OBJECTS[tok]

    if "closest" in tokens or "nearest" in tokens:
        attrs["spatial"] = "nearest"
    elif "left" in tokens and ("side" in tokens or "table" in tokens):
        attrs["spatial"] = "left"
    elif "right" in tokens and ("side" in tokens or "table" in tokens):
        attrs["spatial"] = "right"

    deictic = any(tok in _DEICTIC_NOUNS for tok in tokens) or bool(re.search(r"\bthe object\b", clause))
    if matched_class is not None:
        return ObjectSpec(object_class=matched_class, attributes=attrs), False
    # Allow generic `object`/`thing` ONLY when qualified by a clear spatial cue ("nearest object", "object on the left").
    if deictic and "spatial" in attrs and ("object" in tokens or "thing" in tokens or "item" in tokens):
        return ObjectSpec(object_class="object", attributes=attrs), False
    return None, deictic


class NaturalLanguageCommandParser:
    """Translates natural-language utterances or `TranscriptionResult` into validated `ParseResult`."""

    def __init__(
        self,
        *,
        min_transcription_confidence: float = 0.65,
        llm_backend: StructuredLLMBackend | None = None,
    ) -> None:
        self.min_transcription_confidence = float(min_transcription_confidence)
        self.llm_backend = llm_backend

    def parse(
        self,
        source: str | TranscriptionResult,
        *,
        visible_object_count: int | None = None,
        active_object: ObjectSpec | None = None,
    ) -> ParseResult:
        if isinstance(source, TranscriptionResult):
            raw_text = source.transcription.strip()
            stt_conf = float(source.confidence)
            is_complete = bool(source.is_complete)
            stt_error = source.error
        else:
            raw_text = str(source).strip()
            stt_conf = 1.0
            is_complete = True
            stt_error = None

        norm = _normalize_text(raw_text)
        if not norm:
            return ParseResult(
                status=ParseStatus.INCOMPLETE,
                confidence=0.0,
                clarification_prompt="I did not hear a clear command. Please repeat your instruction.",
                reason=f"transcription_error:{stt_error}" if stt_error else "empty_transcription",
                raw_text=raw_text,
            )

        # Priority 1: Safety interrupts are recognized even if STT confidence was modest
        if re.search(r"\b(emergency stop|e-stop|estop|halt|freeze|stop)\b", norm):
            return ParseResult(
                status=ParseStatus.PARSED,
                command=TaskCommand(
                    action=ActionType.STOP,
                    arm=ArmSide.AUTO,
                    requires_vision=False,
                    requires_manipulation=False,
                    raw_text=raw_text,
                    confidence=max(stt_conf, 0.95),
                ),
                confidence=max(stt_conf, 0.95),
                reason="emergency_stop_command",
                raw_text=raw_text,
            )

        if re.search(r"\b(cancel|abort|never mind|nevermind)\b", norm):
            return ParseResult(
                status=ParseStatus.PARSED,
                command=TaskCommand(
                    action=ActionType.CANCEL,
                    arm=ArmSide.AUTO,
                    requires_vision=False,
                    requires_manipulation=False,
                    raw_text=raw_text,
                    confidence=max(stt_conf, 0.95),
                ),
                confidence=max(stt_conf, 0.95),
                reason="task_cancellation_command",
                raw_text=raw_text,
            )

        if not is_complete:
            return ParseResult(
                status=ParseStatus.INCOMPLETE,
                confidence=stt_conf,
                clarification_prompt="Your speech sounded cut off. Please repeat the full command.",
                reason="incomplete_speech_segment",
                raw_text=raw_text,
            )

        if stt_conf < self.min_transcription_confidence:
            return ParseResult(
                status=ParseStatus.LOW_CONFIDENCE,
                confidence=stt_conf,
                clarification_prompt="I am uncertain about what you said. Please repeat clearly.",
                reason=f"transcription_confidence_below_threshold:{stt_conf:.2f}<{self.min_transcription_confidence:.2f}",
                raw_text=raw_text,
            )

        # Optional structured LLM path (strictly validated; forbidden from emitting motor/joint fields)
        if self.llm_backend is not None:
            llm_res = self._try_llm_parse(raw_text, stt_conf)
            if llm_res is not None:
                return llm_res

        return self._parse_deterministic(
            norm,
            raw_text=raw_text,
            stt_conf=stt_conf,
            visible_object_count=visible_object_count,
            active_object=active_object,
        )

    def _try_llm_parse(self, raw_text: str, stt_conf: float) -> ParseResult | None:
        assert self.llm_backend is not None
        payload = self.llm_backend.parse_to_structured_dict(raw_text)
        if not isinstance(payload, dict):
            return ParseResult(
                status=ParseStatus.UNSUPPORTED,
                confidence=0.0,
                reason="llm_returned_non_dict",
                raw_text=raw_text,
            )
        bad_keys = _FORBIDDEN_MOTOR_KEYS.intersection(payload.keys())
        if bad_keys:
            return ParseResult(
                status=ParseStatus.UNSUPPORTED,
                confidence=0.0,
                reason=f"rejected_motor_control_fields:{sorted(bad_keys)}",
                raw_text=raw_text,
            )
        try:
            action = ActionType(str(payload["action"]))
        except (KeyError, ValueError):
            return None
        arm = ArmSide(str(payload.get("arm", "auto")))
        t_obj = payload.get("target_object")
        obj_spec = None
        if isinstance(t_obj, dict) and t_obj.get("class"):
            obj_spec = ObjectSpec(
                object_class=str(t_obj["class"]),
                attributes={str(k): str(v) for k, v in dict(t_obj.get("attributes", {})).items()},
            )
        dest_raw = payload.get("destination")
        dest_spec = None
        if isinstance(dest_raw, dict) and dest_raw.get("label"):
            dest_spec = DestinationSpec(
                label=str(dest_raw["label"]),
                is_original_location=bool(dest_raw.get("is_original_location", False)),
            )
        conf = min(stt_conf, float(payload.get("confidence", stt_conf)))
        cmd = TaskCommand(
            action=action,
            target_object=obj_spec,
            arm=arm,
            destination=dest_spec,
            requires_vision=bool(payload.get("requires_vision", False)),
            requires_manipulation=bool(payload.get("requires_manipulation", False)),
            raw_text=raw_text,
            confidence=conf,
        )
        return ParseResult(status=ParseStatus.PARSED, command=cmd, confidence=conf, raw_text=raw_text)

    def _parse_deterministic(
        self,
        norm: str,
        *,
        raw_text: str,
        stt_conf: float,
        visible_object_count: int | None,
        active_object: ObjectSpec | None,
    ) -> ParseResult:
        arm = _extract_arm(norm)
        speed_scale = _extract_speed_scale(norm)
        constraints = ExecutionConstraints(
            max_speed_scale=speed_scale,
            hold_after_completion=bool(re.search(r"\bhold\b", norm)),
        )

        # 1. Social & non-object gestures
        if re.search(r"\b(wave|waving)\b", norm):
            resolved_arm = ArmSide.RIGHT if arm == ArmSide.AUTO else arm
            conf = min(stt_conf, 0.96)
            return ParseResult(
                status=ParseStatus.PARSED,
                command=TaskCommand(
                    action=ActionType.WAVE,
                    arm=resolved_arm,
                    requires_vision=False,
                    requires_manipulation=False,
                    constraints=constraints,
                    raw_text=raw_text,
                    confidence=conf,
                ),
                confidence=conf,
                raw_text=raw_text,
            )

        if re.search(r"\b(greet|say hello|hello)\b", norm):
            resolved_arm = ArmSide.RIGHT if arm == ArmSide.AUTO else arm
            conf = min(stt_conf, 0.94)
            return ParseResult(
                status=ParseStatus.PARSED,
                command=TaskCommand(
                    action=ActionType.GREET,
                    arm=resolved_arm,
                    requires_vision=False,
                    requires_manipulation=False,
                    constraints=constraints,
                    raw_text=raw_text,
                    confidence=conf,
                ),
                confidence=conf,
                raw_text=raw_text,
            )

        if re.search(r"\b(raise|lift up)\b", norm) and re.search(r"\b(hand|arm|hands|arms)\b", norm):
            if arm == ArmSide.AUTO:
                return ParseResult(
                    status=ParseStatus.AMBIGUOUS,
                    confidence=stt_conf,
                    clarification_prompt="Which hand should I raise: left, right, or both?",
                    reason="missing_arm_for_raise_hand",
                    raw_text=raw_text,
                )
            conf = min(stt_conf, 0.96)
            return ParseResult(
                status=ParseStatus.PARSED,
                command=TaskCommand(
                    action=ActionType.RAISE_HAND,
                    arm=arm,
                    requires_vision=False,
                    requires_manipulation=False,
                    constraints=constraints,
                    raw_text=raw_text,
                    confidence=conf,
                ),
                confidence=conf,
                raw_text=raw_text,
            )

        # Compound pick-and-place / move-to-destination commands (e.g.
        # "Pick up the bottle and place it on the table." or "Move the blue cup to the left side of the table.")
        if re.search(r"\b(pick up|pickup|grasp|grab|take)\b", norm) and re.search(
            r"\b(place|put|set down)\b", norm
        ):
            parts = re.split(r"\b(?:and then|and|then)\b", norm, maxsplit=1)
            pick_clause = parts[0]
            place_clause = parts[1] if len(parts) > 1 else norm
            obj_spec, _ = _extract_object_spec(pick_clause)
            dest_spec: DestinationSpec | None = None
            if re.search(r"\bleft\b", place_clause):
                dest_spec = DestinationSpec(label="left_side_of_table", spatial_relation="left")
            elif re.search(r"\bright\b", place_clause):
                dest_spec = DestinationSpec(label="right_side_of_table", spatial_relation="right")
            else:
                m_d = re.search(r"\b(?:on|onto|in|into|at)\s+(?:the\s+)?([a-z]+)\b", place_clause)
                if m_d and m_d.group(1) in _DESTINATIONS:
                    dest_spec = DestinationSpec(label=m_d.group(1), spatial_relation="on")
            if obj_spec is None:
                return ParseResult(
                    status=ParseStatus.AMBIGUOUS,
                    confidence=stt_conf,
                    clarification_prompt="Which object should I pick up and place?",
                    reason="missing_object_for_pick_and_place",
                    raw_text=raw_text,
                )
            if dest_spec is None:
                return ParseResult(
                    status=ParseStatus.AMBIGUOUS,
                    confidence=stt_conf,
                    clarification_prompt="Where should I place the object?",
                    reason="missing_destination_for_pick_and_place",
                    raw_text=raw_text,
                )
            conf = min(stt_conf, 0.94)
            return ParseResult(
                status=ParseStatus.PARSED,
                command=TaskCommand(
                    action=ActionType.PICK_AND_PLACE,
                    target_object=obj_spec,
                    arm=arm,
                    destination=dest_spec,
                    requires_vision=True,
                    requires_manipulation=True,
                    constraints=constraints,
                    raw_text=raw_text,
                    confidence=conf,
                ),
                confidence=conf,
                raw_text=raw_text,
            )

        if re.search(r"\bmove\b", norm) and re.search(r"\b(to|onto|on|into)\b", norm):
            m_to = re.search(r"\b(?:to|onto|into)\b", norm)
            assert m_to is not None
            src_clause = norm[: m_to.start()].strip()
            dst_clause = norm[m_to.end() :].strip()
            obj_spec, _ = _extract_object_spec(src_clause)
            dest_label = (
                "left_side_of_table"
                if re.search(r"\bleft\b", dst_clause)
                else "right_side_of_table"
                if re.search(r"\bright\b", dst_clause)
                else "table"
            )
            dest_rel = (
                "left" if "left" in dest_label else "right" if "right" in dest_label else "on"
            )
            if obj_spec is None:
                return ParseResult(
                    status=ParseStatus.AMBIGUOUS,
                    confidence=stt_conf,
                    clarification_prompt="Which object should I move?",
                    reason="ambiguous_move_source_object",
                    raw_text=raw_text,
                )
            conf = min(stt_conf, 0.93)
            return ParseResult(
                status=ParseStatus.PARSED,
                command=TaskCommand(
                    action=ActionType.PICK_AND_PLACE,
                    target_object=obj_spec,
                    arm=arm,
                    destination=DestinationSpec(label=dest_label, spatial_relation=dest_rel),
                    requires_vision=True,
                    requires_manipulation=True,
                    constraints=constraints,
                    raw_text=raw_text,
                    confidence=conf,
                ),
                confidence=conf,
                raw_text=raw_text,
            )

        # Split destination clause first when placing/putting back
        if re.search(r"\b(place|put|set down)\b", norm):
            dest_spec: DestinationSpec | None = None
            obj_clause = norm
            if re.search(r"\b(back|where you found|original)\b", norm):
                dest_spec = DestinationSpec(label="original_location", is_original_location=True, spatial_relation="at")
            else:
                m_dest = re.search(r"\b(?:on|onto|in|into|at)\s+(?:the\s+)?([a-z]+)\b", norm)
                if m_dest and m_dest.group(1) in _DESTINATIONS:
                    dest_spec = DestinationSpec(label=m_dest.group(1), spatial_relation="on")
                    obj_clause = norm[: m_dest.start()].strip()

            obj_spec, deictic = _extract_object_spec(obj_clause)
            if obj_spec is None and active_object is not None and (deictic or (dest_spec and dest_spec.is_original_location)):
                obj_spec = active_object
            if dest_spec is None:
                return ParseResult(
                    status=ParseStatus.AMBIGUOUS,
                    confidence=stt_conf,
                    clarification_prompt="Where should I place the object?",
                    reason="missing_place_destination",
                    raw_text=raw_text,
                )
            if obj_spec is None:
                return ParseResult(
                    status=ParseStatus.AMBIGUOUS,
                    confidence=stt_conf,
                    clarification_prompt="Which object should I place?",
                    reason="ambiguous_object_reference",
                    raw_text=raw_text,
                )
            conf = min(stt_conf, 0.94)
            return ParseResult(
                status=ParseStatus.PARSED,
                command=TaskCommand(
                    action=ActionType.PLACE,
                    target_object=obj_spec,
                    arm=arm,
                    destination=dest_spec,
                    requires_vision=True,
                    requires_manipulation=True,
                    constraints=constraints,
                    raw_text=raw_text,
                    confidence=conf,
                ),
                confidence=conf,
                raw_text=raw_text,
            )

        # Release / open hand
        if re.search(r"\b(release|drop|let go|open)\b", norm):
            obj_spec, _ = _extract_object_spec(norm)
            conf = min(stt_conf, 0.93)
            return ParseResult(
                status=ParseStatus.PARSED,
                command=TaskCommand(
                    action=ActionType.RELEASE,
                    target_object=obj_spec or active_object,
                    arm=arm,
                    requires_vision=False,
                    requires_manipulation=True,
                    constraints=constraints,
                    raw_text=raw_text,
                    confidence=conf,
                ),
                confidence=conf,
                raw_text=raw_text,
            )

        # Look / point toward visual target
        if re.search(r"\b(look|turn|face)\b", norm):
            obj_spec, deictic = _extract_object_spec(norm)
            if obj_spec is None:
                return ParseResult(
                    status=ParseStatus.AMBIGUOUS,
                    confidence=stt_conf,
                    clarification_prompt="What target should I look toward?",
                    reason="missing_or_ambiguous_look_target" if deictic or True else "",
                    raw_text=raw_text,
                )
            conf = min(stt_conf, 0.93)
            return ParseResult(
                status=ParseStatus.PARSED,
                command=TaskCommand(
                    action=ActionType.LOOK_TOWARD,
                    target_object=obj_spec,
                    arm=ArmSide.AUTO,
                    requires_vision=True,
                    requires_manipulation=False,
                    constraints=constraints,
                    raw_text=raw_text,
                    confidence=conf,
                ),
                confidence=conf,
                raw_text=raw_text,
            )

        if re.search(r"\bpoint\b", norm):
            obj_spec, _ = _extract_object_spec(norm)
            if obj_spec is None:
                return ParseResult(
                    status=ParseStatus.AMBIGUOUS,
                    confidence=stt_conf,
                    clarification_prompt="What object or direction should I point toward?",
                    reason="missing_point_target",
                    raw_text=raw_text,
                )
            conf = min(stt_conf, 0.94)
            return ParseResult(
                status=ParseStatus.PARSED,
                command=TaskCommand(
                    action=ActionType.POINT,
                    target_object=obj_spec,
                    arm=arm,
                    requires_vision=True,
                    requires_manipulation=False,
                    constraints=constraints,
                    raw_text=raw_text,
                    confidence=conf,
                ),
                confidence=conf,
                raw_text=raw_text,
            )

        # Find / locate / search
        if re.search(r"\b(find|locate|search|look for|where is)\b", norm):
            obj_spec, _ = _extract_object_spec(norm)
            if obj_spec is None:
                return ParseResult(
                    status=ParseStatus.AMBIGUOUS,
                    confidence=stt_conf,
                    clarification_prompt="Which object would you like me to find?",
                    reason="missing_find_target",
                    raw_text=raw_text,
                )
            conf = min(stt_conf, 0.95)
            return ParseResult(
                status=ParseStatus.PARSED,
                command=TaskCommand(
                    action=ActionType.FIND_OBJECT,
                    target_object=obj_spec,
                    arm=ArmSide.AUTO,
                    requires_vision=True,
                    requires_manipulation=False,
                    constraints=constraints,
                    raw_text=raw_text,
                    confidence=conf,
                ),
                confidence=conf,
                raw_text=raw_text,
            )

        # Reach
        if re.search(r"\breach\b", norm):
            obj_spec, deictic = _extract_object_spec(norm)
            if obj_spec is None:
                if deictic and active_object is not None and (visible_object_count is None or visible_object_count == 1):
                    obj_spec = active_object
                else:
                    return ParseResult(
                        status=ParseStatus.AMBIGUOUS,
                        confidence=stt_conf,
                        clarification_prompt="Which object should I reach toward?",
                        reason="ambiguous_reach_target",
                        raw_text=raw_text,
                    )
            conf = min(stt_conf, 0.93)
            return ParseResult(
                status=ParseStatus.PARSED,
                command=TaskCommand(
                    action=ActionType.REACH,
                    target_object=obj_spec,
                    arm=arm,
                    requires_vision=True,
                    requires_manipulation=True,
                    constraints=constraints,
                    raw_text=raw_text,
                    confidence=conf,
                ),
                confidence=conf,
                raw_text=raw_text,
            )

        # Lift
        if re.search(r"\blift\b", norm):
            obj_spec, deictic = _extract_object_spec(norm)
            if obj_spec is None and active_object is not None and (visible_object_count is None or visible_object_count <= 1):
                obj_spec = active_object
            if obj_spec is None:
                return ParseResult(
                    status=ParseStatus.AMBIGUOUS,
                    confidence=stt_conf,
                    clarification_prompt="Which object should I lift?",
                    reason="ambiguous_lift_target" if deictic or True else "",
                    raw_text=raw_text,
                )
            conf = min(stt_conf, 0.95)
            return ParseResult(
                status=ParseStatus.PARSED,
                command=TaskCommand(
                    action=ActionType.LIFT,
                    target_object=obj_spec,
                    arm=arm,
                    requires_vision=True,
                    requires_manipulation=True,
                    constraints=constraints,
                    raw_text=raw_text,
                    confidence=conf,
                ),
                confidence=conf,
                raw_text=raw_text,
            )

        # Grasp / pick up / grab
        if re.search(r"\b(pick up|pickup|pick|grasp|grab|take)\b", norm):
            obj_spec, deictic = _extract_object_spec(norm)
            if obj_spec is None:
                if deictic and visible_object_count is not None and visible_object_count > 1:
                    return ParseResult(
                        status=ParseStatus.AMBIGUOUS,
                        confidence=stt_conf,
                        clarification_prompt="Multiple objects are visible. Please name which object you want me to pick up.",
                        reason="deictic_reference_with_multiple_visible_objects",
                        raw_text=raw_text,
                    )
                return ParseResult(
                    status=ParseStatus.AMBIGUOUS,
                    confidence=stt_conf,
                    clarification_prompt="Which specific object should I pick up?",
                    reason="ambiguous_grasp_target",
                    raw_text=raw_text,
                )
            conf = min(stt_conf, 0.95)
            return ParseResult(
                status=ParseStatus.PARSED,
                command=TaskCommand(
                    action=ActionType.GRASP,
                    target_object=obj_spec,
                    arm=arm,
                    requires_vision=True,
                    requires_manipulation=True,
                    constraints=constraints,
                    raw_text=raw_text,
                    confidence=conf,
                ),
                confidence=conf,
                raw_text=raw_text,
            )

        # Hold (standalone hold)
        if re.search(r"\bhold\b", norm):
            obj_spec, _ = _extract_object_spec(norm)
            target = obj_spec or active_object
            if target is None:
                return ParseResult(
                    status=ParseStatus.AMBIGUOUS,
                    confidence=stt_conf,
                    clarification_prompt="Which object should I hold?",
                    reason="ambiguous_hold_target",
                    raw_text=raw_text,
                )
            conf = min(stt_conf, 0.93)
            return ParseResult(
                status=ParseStatus.PARSED,
                command=TaskCommand(
                    action=ActionType.HOLD,
                    target_object=target,
                    arm=arm,
                    requires_vision=False,
                    requires_manipulation=True,
                    constraints=constraints,
                    raw_text=raw_text,
                    confidence=conf,
                ),
                confidence=conf,
                raw_text=raw_text,
            )

        return ParseResult(
            status=ParseStatus.UNSUPPORTED,
            confidence=0.0,
            clarification_prompt=None,
            reason=f"unsupported_command:{norm}",
            raw_text=raw_text,
        )
