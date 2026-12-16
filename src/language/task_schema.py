"""Strict typed task schemas for structured voice-to-robot command understanding."""

from __future__ import annotations

from dataclasses import asdict, dataclass, field
from enum import Enum
from typing import Any


class ActionType(str, Enum):
    """Supported high-level robot skill and safety interrupt actions."""

    WAVE = "wave"
    RAISE_HAND = "raise_hand"
    POINT = "point"
    GREET = "greet"
    LOOK_TOWARD = "look_toward"
    FIND_OBJECT = "find_object"
    REACH = "reach"
    GRASP = "grasp"
    LIFT = "lift"
    HOLD = "hold"
    PLACE = "place"
    PICK_AND_PLACE = "pick_and_place"
    RELEASE = "release"
    STOP = "stop"
    CANCEL = "cancel"


class ArmSide(str, Enum):
    """Requested robot anatomical arm for execution."""

    LEFT = "left"
    RIGHT = "right"
    BOTH = "both"
    AUTO = "auto"


class ParseStatus(str, Enum):
    """Explicit outcome of parsing a transcribed natural-language instruction."""

    PARSED = "parsed"
    AMBIGUOUS = "ambiguous"
    LOW_CONFIDENCE = "low_confidence"
    INCOMPLETE = "incomplete"
    UNSUPPORTED = "unsupported"


@dataclass(frozen=True)
class ObjectSpec:
    """Structured target object description extracted from language."""

    object_class: str
    attributes: dict[str, str] = field(default_factory=dict)

    def to_dict(self) -> dict[str, Any]:
        return {
            "class": self.object_class,
            "attributes": dict(self.attributes),
        }


@dataclass(frozen=True)
class DestinationSpec:
    """Structured placement destination (named surface or original found location)."""

    label: str
    is_original_location: bool = False
    spatial_relation: str = "on"

    def to_dict(self) -> dict[str, Any]:
        return asdict(self)


@dataclass(frozen=True)
class ExecutionConstraints:
    """High-level execution constraints permitted from language (no raw joint values)."""

    max_speed_scale: float = 1.0
    hold_after_completion: bool = False
    requires_confirmation: bool = False

    def __post_init__(self) -> None:
        if not (0.1 <= float(self.max_speed_scale) <= 1.0):
            raise ValueError(f"max_speed_scale must be in [0.1, 1.0], got {self.max_speed_scale}")


@dataclass(frozen=True)
class TaskCommand:
    """Validated symbolic robot task (strictly decoupled from motor/joint control)."""

    action: ActionType
    target_object: ObjectSpec | None = None
    arm: ArmSide = ArmSide.AUTO
    destination: DestinationSpec | None = None
    requires_vision: bool = False
    requires_manipulation: bool = False
    constraints: ExecutionConstraints = field(default_factory=ExecutionConstraints)
    raw_text: str = ""
    confidence: float = 1.0

    def to_dict(self) -> dict[str, Any]:
        return {
            "action": self.action.value,
            "target_object": self.target_object.to_dict() if self.target_object is not None else None,
            "arm": self.arm.value,
            "destination": self.destination.to_dict() if self.destination is not None else None,
            "requires_vision": bool(self.requires_vision),
            "requires_manipulation": bool(self.requires_manipulation),
            "constraints": asdict(self.constraints),
            "raw_text": self.raw_text,
            "confidence": round(float(self.confidence), 4),
        }


@dataclass(frozen=True)
class ParseResult:
    """Complete natural-language parse result with explicit ambiguity & uncertainty status."""

    status: ParseStatus
    command: TaskCommand | None = None
    confidence: float = 0.0
    clarification_prompt: str | None = None
    reason: str = ""
    raw_text: str = ""

    def to_dict(self) -> dict[str, Any]:
        return {
            "status": self.status.value,
            "command": self.command.to_dict() if self.command is not None else None,
            "confidence": round(float(self.confidence), 4),
            "clarification_prompt": self.clarification_prompt,
            "reason": self.reason,
            "raw_text": self.raw_text,
        }


@dataclass(frozen=True)
class ValidationResult:
    """Outcome of strict pre-execution semantic and safety validation."""

    valid: bool
    command: TaskCommand | None = None
    errors: tuple[str, ...] = ()
    warnings: tuple[str, ...] = ()
    requires_clarification: bool = False
    clarification_prompt: str | None = None
    is_emergency_interrupt: bool = False

    def to_dict(self) -> dict[str, Any]:
        return {
            "valid": bool(self.valid),
            "command": self.command.to_dict() if self.command is not None else None,
            "errors": list(self.errors),
            "warnings": list(self.warnings),
            "requires_clarification": bool(self.requires_clarification),
            "clarification_prompt": self.clarification_prompt,
            "is_emergency_interrupt": bool(self.is_emergency_interrupt),
        }
