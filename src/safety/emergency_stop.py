"""Thread-safe Emergency Stop and Task Cancellation controller independent of STT."""

from __future__ import annotations

from dataclasses import dataclass
import threading
import time
from typing import Callable


@dataclass(frozen=True)
class EmergencyStopState:
    """Snapshot of the current system safety latch."""

    active: bool = False
    cancel_requested: bool = False
    reason: str = ""
    source: str = ""
    timestamp_s: float = 0.0


class EmergencyStopController:
    """Independent E-Stop latch & cancellation router (never gated on speech recognition)."""

    def __init__(self) -> None:
        self._lock = threading.Lock()
        self._estop_event = threading.Event()
        self._cancel_event = threading.Event()
        self._state = EmergencyStopState()
        self._callbacks: list[Callable[[EmergencyStopState], None]] = []

    def register_callback(self, callback: Callable[[EmergencyStopState], None]) -> None:
        with self._lock:
            self._callbacks.append(callback)

    def _notify(self, state: EmergencyStopState) -> None:
        with self._lock:
            callbacks = list(self._callbacks)
        for cb in callbacks:
            cb(state)

    def trigger_estop(self, reason: str = "operator_estop", *, source: str = "manual") -> EmergencyStopState:
        """Latches emergency stop and cancellation immediately from any non-STT or voice source."""
        now = time.monotonic()
        with self._lock:
            self._estop_event.set()
            self._cancel_event.set()
            self._state = EmergencyStopState(
                active=True,
                cancel_requested=True,
                reason=str(reason),
                source=str(source),
                timestamp_s=now,
            )
            snapshot = self._state
        self._notify(snapshot)
        return snapshot

    def request_cancel(self, reason: str = "task_cancelled", *, source: str = "manual") -> EmergencyStopState:
        """Signals active task cancellation without latching hardware E-Stop."""
        now = time.monotonic()
        with self._lock:
            self._cancel_event.set()
            self._state = EmergencyStopState(
                active=self._state.active,
                cancel_requested=True,
                reason=str(reason),
                source=str(source),
                timestamp_s=now,
            )
            snapshot = self._state
        self._notify(snapshot)
        return snapshot

    def clear_cancel(self) -> None:
        with self._lock:
            self._cancel_event.clear()
            if not self._state.active:
                self._state = EmergencyStopState()
            else:
                self._state = EmergencyStopState(
                    active=True,
                    cancel_requested=False,
                    reason=self._state.reason,
                    source=self._state.source,
                    timestamp_s=self._state.timestamp_s,
                )

    def reset(self, *, operator_confirmed: bool = False) -> EmergencyStopState:
        """Clears an active E-Stop latch only with explicit operator confirmation."""
        if not operator_confirmed:
            raise PermissionError("EmergencyStop reset requires operator_confirmed=True")
        now = time.monotonic()
        with self._lock:
            self._estop_event.clear()
            self._cancel_event.clear()
            self._state = EmergencyStopState(active=False, cancel_requested=False, reason="reset", source="operator", timestamp_s=now)
            snapshot = self._state
        return snapshot

    @property
    def is_estopped(self) -> bool:
        return self._estop_event.is_set()

    @property
    def is_cancel_requested(self) -> bool:
        return self._cancel_event.is_set()

    def state(self) -> EmergencyStopState:
        with self._lock:
            return self._state

    def check_allowed(self) -> tuple[bool, str | None]:
        """Returns `(True, None)` if execution may proceed, else `(False, reason)`."""
        with self._lock:
            if self._state.active:
                return False, f"estop_active:{self._state.reason}"
            if self._state.cancel_requested:
                return False, f"cancel_requested:{self._state.reason}"
            return True, None
