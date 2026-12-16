"""Registry mapping symbolic ActionType values and skill names to validated BaseSkill instances."""

from __future__ import annotations

from language.task_schema import ActionType
from skills.base_skill import BaseSkill
from skills.greet import GreetSkill
from skills.raise_hand import RaiseHandSkill
from skills.wave import WaveSkill


class SkillRegistry:
    """Central registry preventing duplicate/unregistered skill execution."""

    def __init__(self) -> None:
        self._by_name: dict[str, BaseSkill] = {}
        self._by_action: dict[ActionType, BaseSkill] = {}

    def register(self, skill: BaseSkill) -> None:
        if skill.name in self._by_name:
            raise ValueError(f"Duplicate skill name: {skill.name!r}")
        for action in skill.supported_actions:
            if action in self._by_action:
                raise ValueError(f"Duplicate skill mapping for action {action.value!r}")
        self._by_name[skill.name] = skill
        for action in skill.supported_actions:
            self._by_action[action] = skill

    def get_by_name(self, name: str) -> BaseSkill:
        if name not in self._by_name:
            raise KeyError(f"Unregistered skill: {name!r}")
        return self._by_name[name]

    def get_for_action(self, action: ActionType) -> BaseSkill:
        if action not in self._by_action:
            raise KeyError(f"No skill registered for action {action.value!r}")
        return self._by_action[action]

    def has_action(self, action: ActionType) -> bool:
        return action in self._by_action

    def list_skills(self) -> tuple[str, ...]:
        return tuple(sorted(self._by_name.keys()))

    def list_actions(self) -> tuple[ActionType, ...]:
        return tuple(self._by_action.keys())


def create_default_skill_registry(manipulation_context: object | None = None) -> SkillRegistry:
    """Constructs the Phase 2 gesture registry plus Phase 7 manipulation skills when context is supplied."""
    registry = SkillRegistry()
    raise_skill = RaiseHandSkill()
    wave_skill = WaveSkill()
    greet_skill = GreetSkill(raise_skill=raise_skill, wave_skill=wave_skill)
    registry.register(wave_skill)
    registry.register(raise_skill)
    registry.register(greet_skill)

    if manipulation_context is not None:
        from skills.manipulation_skills import (
            FindObjectSkill,
            GraspObjectSkill,
            LiftObjectSkill,
            ManipulationContext,
            MoveObjectSkill,
            PickAndPlaceSkill,
            PlaceObjectSkill,
            PointSkill,
            ReachObjectSkill,
            ReleaseObjectSkill,
        )

        assert isinstance(manipulation_context, ManipulationContext)
        registry.register(FindObjectSkill(manipulation_context))
        registry.register(PointSkill(manipulation_context))
        registry.register(ReachObjectSkill(manipulation_context))
        registry.register(GraspObjectSkill(manipulation_context))
        registry.register(LiftObjectSkill(manipulation_context))
        registry.register(MoveObjectSkill(manipulation_context))
        registry.register(PlaceObjectSkill(manipulation_context))
        registry.register(ReleaseObjectSkill(manipulation_context))
        registry.register(PickAndPlaceSkill(manipulation_context))
    return registry
