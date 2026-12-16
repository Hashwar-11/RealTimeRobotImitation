"""Symbolic TaskPlanner converting validated TaskCommands into skill selections & parameters."""

from __future__ import annotations

from dataclasses import dataclass
from typing import Any

from language.task_schema import ActionType, ArmSide, TaskCommand


@dataclass(frozen=True)
class PlannedSkillStep:
    """Validated symbolic execution plan entry (strictly zero raw motor values)."""

    action: ActionType
    skill_name: str
    params: dict[str, Any]
    requires_vision: bool
    requires_manipulation: bool


def plan_command_to_skill(cmd: TaskCommand) -> PlannedSkillStep | None:
    """Translates a validated symbolic `TaskCommand` into a concrete skill + typed parameters."""
    arm_auto = cmd.arm.value if cmd.arm in (ArmSide.LEFT, ArmSide.RIGHT, ArmSide.AUTO) else "auto"
    arm_lr = cmd.arm.value if cmd.arm in (ArmSide.LEFT, ArmSide.RIGHT) else "right"
    speed = float(cmd.constraints.max_speed_scale)

    if cmd.action == ActionType.WAVE:
        return PlannedSkillStep(
            action=cmd.action,
            skill_name="wave",
            params={"arm": arm_lr, "speed_scale": speed},
            requires_vision=False,
            requires_manipulation=False,
        )
    if cmd.action == ActionType.RAISE_HAND:
        arm_r = cmd.arm.value if cmd.arm in (ArmSide.LEFT, ArmSide.RIGHT, ArmSide.BOTH) else "right"
        return PlannedSkillStep(
            action=cmd.action,
            skill_name="raise_hand",
            params={
                "arm": arm_r,
                "hold_duration_s": 1.2 if cmd.constraints.hold_after_completion else 0.35,
                "return_to_neutral": False,
                "speed_scale": speed,
            },
            requires_vision=False,
            requires_manipulation=False,
        )
    if cmd.action == ActionType.GREET:
        return PlannedSkillStep(
            action=cmd.action,
            skill_name="greet",
            params={"arm": arm_lr, "speed_scale": speed},
            requires_vision=False,
            requires_manipulation=False,
        )

    obj = cmd.target_object
    obj_cls = obj.object_class if obj is not None else "object"
    obj_color = obj.attributes.get("color") if obj is not None else None
    obj_spatial = obj.attributes.get("spatial") if obj is not None else None
    dest_label = cmd.destination.label if cmd.destination is not None else "table"

    if cmd.action == ActionType.FIND_OBJECT:
        return PlannedSkillStep(
            action=cmd.action,
            skill_name="find_object",
            params={"object_class": obj_cls, "color": obj_color, "spatial": obj_spatial},
            requires_vision=True,
            requires_manipulation=False,
        )
    if cmd.action == ActionType.POINT:
        return PlannedSkillStep(
            action=cmd.action,
            skill_name="point",
            params={
                "object_class": obj_cls,
                "color": obj_color,
                "arm": arm_auto,
                "speed_scale": speed,
            },
            requires_vision=True,
            requires_manipulation=False,
        )
    if cmd.action == ActionType.REACH:
        return PlannedSkillStep(
            action=cmd.action,
            skill_name="reach_object",
            params={
                "object_class": obj_cls,
                "color": obj_color,
                "spatial": obj_spatial,
                "arm": arm_auto,
                "speed_scale": speed,
            },
            requires_vision=True,
            requires_manipulation=True,
        )
    if cmd.action == ActionType.GRASP:
        return PlannedSkillStep(
            action=cmd.action,
            skill_name="grasp_object",
            params={
                "object_class": obj_cls,
                "color": obj_color,
                "spatial": obj_spatial,
                "arm": arm_auto,
                "speed_scale": speed,
            },
            requires_vision=True,
            requires_manipulation=True,
        )
    if cmd.action == ActionType.LIFT:
        return PlannedSkillStep(
            action=cmd.action,
            skill_name="lift_object",
            params={
                "object_class": obj_cls,
                "color": obj_color,
                "arm": arm_auto,
                "speed_scale": speed,
            },
            requires_vision=True,
            requires_manipulation=True,
        )
    if cmd.action == ActionType.PLACE:
        return PlannedSkillStep(
            action=cmd.action,
            skill_name="place_object",
            params={"destination": dest_label, "speed_scale": speed},
            requires_vision=False,
            requires_manipulation=True,
        )
    if cmd.action == ActionType.RELEASE:
        return PlannedSkillStep(
            action=cmd.action,
            skill_name="release_object",
            params={"arm": arm_auto},
            requires_vision=False,
            requires_manipulation=True,
        )
    if cmd.action == ActionType.PICK_AND_PLACE:
        return PlannedSkillStep(
            action=cmd.action,
            skill_name="pick_and_place",
            params={
                "object_class": obj_cls,
                "color": obj_color,
                "spatial": obj_spatial,
                "destination": dest_label,
                "arm": arm_auto,
                "speed_scale": speed,
            },
            requires_vision=True,
            requires_manipulation=True,
        )
    return None
