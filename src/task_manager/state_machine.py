"""Deterministic 15-state finite-state machine for voice-controlled robot task execution."""

from __future__ import annotations

from dataclasses import dataclass
from enum import Enum
import threading
import time
from typing import Any


class TaskState(str, Enum):
    """Explicit 15-state execution lifecycle from listening to verification/safety latch."""

    IDLE = "IDLE"
    LISTENING = "LISTENING"
    TRANSCRIBING = "TRANSCRIBING"
    UNDERSTANDING = "UNDERSTANDING"
    VALIDATING = "VALIDATING"
    OBSERVING = "OBSERVING"
    LOCALIZING = "LOCALIZING"
    PLANNING = "PLANNING"
    FEASIBILITY_CHECK = "FEASIBILITY_CHECK"
    EXECUTING = "EXECUTING"
    VERIFYING = "VERIFYING"
    COMPLETED = "COMPLETED"
    FAILED = "FAILED"
    CANCELLED = "CANCELLED"
    EMERGENCY_STOP = "EMERGENCY_STOP"


class InvalidStateTransitionError(RuntimeError):
    """Raised when attempting an illegal FSM transition or bypassing E-Stop latching."""


@dataclass(frozen=True)
class StateTransition:
    """Immutable audit record of a single FSM state transition."""

    from_state: str
    to_state: str
    timestamp_s: float
    reason: str = ""

    def to_dict(self) -> dict[str, Any]:
        return {
            "from_state": self.from_state,
            "to_state": self.to_state,
            "timestamp_s": round(float(self.timestamp_s), 6),
            "reason": self.reason,
        }


# Explicit state-transition graph:
# - Non-E-Stop active states may transition to EMERGENCY_STOP at any instant.
# - Perception states (OBSERVING, LOCALIZING) are optional for pure gesture skills.
# - EMERGENCY_STOP can ONLY exit to IDLE via operator-confirmed reset.
ALLOWED_TRANSITIONS: dict[TaskState, frozenset[TaskState]] = {
    TaskState.IDLE: frozenset(
        {
            TaskState.LISTENING,
            TaskState.TRANSCRIBING,
            TaskState.UNDERSTANDING,
            TaskState.CANCELLED,
            TaskState.FAILED,
            TaskState.EMERGENCY_STOP,
        }
    ),
    TaskState.LISTENING: frozenset(
        {
            TaskState.TRANSCRIBING,
            TaskState.IDLE,
            TaskState.CANCELLED,
            TaskState.FAILED,
            TaskState.EMERGENCY_STOP,
        }
    ),
    TaskState.TRANSCRIBING: frozenset(
        {
            TaskState.UNDERSTANDING,
            TaskState.CANCELLED,
            TaskState.FAILED,
            TaskState.EMERGENCY_STOP,
        }
    ),
    TaskState.UNDERSTANDING: frozenset(
        {
            TaskState.VALIDATING,
            TaskState.CANCELLED,
            TaskState.FAILED,
            TaskState.EMERGENCY_STOP,
        }
    ),
    TaskState.VALIDATING: frozenset(
        {
            TaskState.OBSERVING,
            TaskState.PLANNING,
            TaskState.CANCELLED,
            TaskState.FAILED,
            TaskState.EMERGENCY_STOP,
        }
    ),
    TaskState.OBSERVING: frozenset(
        {
            TaskState.LOCALIZING,
            TaskState.PLANNING,
            TaskState.CANCELLED,
            TaskState.FAILED,
            TaskState.EMERGENCY_STOP,
        }
    ),
    TaskState.LOCALIZING: frozenset(
        {
            TaskState.PLANNING,
            TaskState.CANCELLED,
            TaskState.FAILED,
            TaskState.EMERGENCY_STOP,
        }
    ),
    TaskState.PLANNING: frozenset(
        {
            TaskState.FEASIBILITY_CHECK,
            TaskState.CANCELLED,
            TaskState.FAILED,
            TaskState.EMERGENCY_STOP,
        }
    ),
    TaskState.FEASIBILITY_CHECK: frozenset(
        {
            TaskState.EXECUTING,
            TaskState.CANCELLED,
            TaskState.FAILED,
            TaskState.EMERGENCY_STOP,
        }
    ),
    TaskState.EXECUTING: frozenset(
        {
            TaskState.VERIFYING,
            TaskState.CANCELLED,
            TaskState.FAILED,
            TaskState.EMERGENCY_STOP,
        }
    ),
    TaskState.VERIFYING: frozenset(
        {
            TaskState.COMPLETED,
            TaskState.CANCELLED,
            TaskState.FAILED,
            TaskState.EMERGENCY_STOP,
        }
    ),
    TaskState.COMPLETED: frozenset({TaskState.IDLE, TaskState.EMERGENCY_STOP}),
    TaskState.FAILED: frozenset({TaskState.IDLE, TaskState.EMERGENCY_STOP}),
    TaskState.CANCELLED: frozenset({TaskState.IDLE, TaskState.EMERGENCY_STOP}),
    TaskState.EMERGENCY_STOP: frozenset({TaskState.IDLE}),
}


class TaskStateMachine:
    """Thread-safe deterministic FSM validating every transition and recording history."""

    def __init__(self, initial_state: TaskState = TaskState.IDLE) -> None:
        self._lock = threading.Lock()
        self._state: TaskState = initial_state
        self._history: list[StateTransition] = []

    @property
    def state(self) -> TaskState:
        with self._lock:
            return self._state

    @property
    def history(self) -> list[StateTransition]:
        with self._lock:
            return list(self._history)

    def clear_history(self) -> None:
        with self._lock:
            self._history.clear()

    def can_transition(self, target: TaskState) -> bool:
        with self._lock:
            return target in ALLOWED_TRANSITIONS[self._state]

    def transition(self, target: TaskState, reason: str = "") -> StateTransition:
        if not isinstance(target, TaskState):
            raise InvalidStateTransitionError(f"Expected TaskState, got {target!r}")
        now = time.monotonic()
        with self._lock:
            allowed = ALLOWED_TRANSITIONS[self._state]
            if target not in allowed:
                raise InvalidStateTransitionError(
                    f"Illegal FSM transition {self._state.value} -> {target.value} (reason={reason!r})"
                )
            rec = StateTransition(
                from_state=self._state.value,
                to_state=target.value,
                timestamp_s=now,
                reason=str(reason),
            )
            self._state = target
            self._history.append(rec)
            return rec

    def enter_emergency_stop(self, reason: str = "estop_triggered") -> StateTransition | None:
        """Idempotently enters EMERGENCY_STOP from any non-E-Stop state."""
        now = time.monotonic()
        with self._lock:
            if self._state == TaskState.EMERGENCY_STOP:
                return None
            rec = StateTransition(
                from_state=self._state.value,
                to_state=TaskState.EMERGENCY_STOP.value,
                timestamp_s=now,
                reason=str(reason),
            )
            self._state = TaskState.EMERGENCY_STOP
            self._history.append(rec)
            return rec

    def reset_to_idle(self, reason: str = "task_finished", *, operator_confirmed: bool = False) -> StateTransition | None:
        """Returns terminal state back to IDLE; refuses EMERGENCY_STOP without `operator_confirmed=True`."""
        with self._lock:
            if self._state == TaskState.IDLE:
                return None
            if self._state == TaskState.EMERGENCY_STOP and not operator_confirmed:
                raise PermissionError(
                    "Cannot exit EMERGENCY_STOP to IDLE without operator_confirmed=True"
                )
            if TaskState.IDLE not in ALLOWED_TRANSITIONS[self._state]:
                raise InvalidStateTransitionError(
                    f"Cannot reset non-terminal state {self._state.value} directly to IDLE"
                )
            rec = StateTransition(
                from_state=self._state.value,
                to_state=TaskState.IDLE.value,
                timestamp_s=time.monotonic(),
                reason=str(reason),
            )
            self._state = TaskState.IDLE
            self._history.append(rec)
            return rec
