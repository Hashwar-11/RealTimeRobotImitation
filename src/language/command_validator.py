"""Pre-execution validator ensuring only complete, unambiguous, robot-feasible commands proceed."""

from __future__ import annotations

from language.task_schema import (
    ActionType,
    ParseResult,
    ParseStatus,
    TaskCommand,
    ValidationResult,
)


_ACTIONS_REQUIRING_TARGET_OBJECT = frozenset(
    {
        ActionType.POINT,
        ActionType.LOOK_TOWARD,
        ActionType.FIND_OBJECT,
        ActionType.REACH,
        ActionType.GRASP,
        ActionType.LIFT,
        ActionType.PICK_AND_PLACE,
    }
)


class CommandValidator:
    """Validates parsed NL commands against confidence, completeness, and robot capability bounds."""

    def __init__(
        self,
        *,
        min_confidence: float = 0.70,
        has_actuated_head: bool = False,
        allowed_actions: set[ActionType] | None = None,
    ) -> None:
        self.min_confidence = float(min_confidence)
        self.has_actuated_head = bool(has_actuated_head)
        self.allowed_actions = set(allowed_actions) if allowed_actions is not None else None

    def validate(self, result: ParseResult | TaskCommand) -> ValidationResult:
        if isinstance(result, ParseResult):
            if result.status == ParseStatus.AMBIGUOUS:
                return ValidationResult(
                    valid=False,
                    errors=(result.reason or "ambiguous_command",),
                    requires_clarification=True,
                    clarification_prompt=result.clarification_prompt,
                )
            if result.status in (ParseStatus.INCOMPLETE, ParseStatus.LOW_CONFIDENCE):
                return ValidationResult(
                    valid=False,
                    errors=(result.reason or result.status.value,),
                    requires_clarification=True,
                    clarification_prompt=result.clarification_prompt,
                )
            if result.status != ParseStatus.PARSED or result.command is None:
                return ValidationResult(
                    valid=False,
                    errors=(result.reason or "unsupported_command",),
                    requires_clarification=False,
                )
            cmd = result.command
        else:
            cmd = result

        # Always permit safety interrupts immediately
        if cmd.action in (ActionType.STOP, ActionType.CANCEL):
            return ValidationResult(
                valid=True,
                command=cmd,
                is_emergency_interrupt=True,
            )

        errors: list[str] = []
        warnings: list[str] = []

        if self.allowed_actions is not None and cmd.action not in self.allowed_actions:
            errors.append(f"action_not_enabled:{cmd.action.value}")

        if cmd.confidence < self.min_confidence:
            return ValidationResult(
                valid=False,
                command=cmd,
                errors=(f"command_confidence_below_threshold:{cmd.confidence:.2f}",),
                requires_clarification=True,
                clarification_prompt="Command confidence is too low. Please confirm or repeat clearly.",
            )

        if cmd.action in _ACTIONS_REQUIRING_TARGET_OBJECT and cmd.target_object is None:
            errors.append(f"missing_target_object_for:{cmd.action.value}")

        if cmd.action in (ActionType.PLACE, ActionType.PICK_AND_PLACE) and cmd.destination is None:
            errors.append(f"missing_destination_for:{cmd.action.value}")

        if cmd.action == ActionType.LOOK_TOWARD and not self.has_actuated_head:
            warnings.append(
                "unitree_g1_has_no_actuated_neck_joints;look_toward_requires_bounded_waist_yaw_torso_assist"
            )

        if errors:
            return ValidationResult(
                valid=False,
                command=cmd,
                errors=tuple(errors),
                warnings=tuple(warnings),
                requires_clarification=True,
                clarification_prompt="I need more details before executing that command safely.",
            )

        return ValidationResult(
            valid=True,
            command=cmd,
            warnings=tuple(warnings),
        )
