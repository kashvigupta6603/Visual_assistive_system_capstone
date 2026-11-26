"""
Working memory for the Context Understanding Module.

Working memory stores the actively relevant contextual state for the
current session. It is intentionally bounded so that stale information
does not grow indefinitely.
"""

from __future__ import annotations

from collections import deque
from dataclasses import dataclass
from datetime import datetime, timedelta, timezone
from threading import RLock
from typing import Callable, Iterator
from uuid import UUID

from ..models.context import ContextState
from ..models.event import ContextEvent


@dataclass(frozen=True, slots=True)
class MemorySnapshot:
    """
    Immutable snapshot of working memory.

    A snapshot allows retrieval and debugging without exposing mutable
    internal storage.
    """

    session_id: UUID
    context: ContextState
    events: tuple[ContextEvent, ...]
    captured_at: datetime


class WorkingMemory:
    """
    Bounded short-term memory for contextual state.

    Responsibilities:
        - Maintain the current ContextState.
        - Store a bounded sequence of recent events.
        - Provide efficient recent-event retrieval.
        - Support event expiration.
        - Prevent unbounded memory growth.
        - Provide thread-safe access.

    WorkingMemory does not perform:
        - semantic interpretation
        - entity resolution
        - coreference resolution
        - long-term persistence
        - route planning
    """

    def __init__(
        self,
        session_id: UUID,
        *,
        max_events: int = 50,
        event_ttl: timedelta | None = timedelta(minutes=30),
    ) -> None:
        if max_events <= 0:
            raise ValueError(
                "max_events must be greater than zero."
            )

        if event_ttl is not None and event_ttl <= timedelta(0):
            raise ValueError(
                "event_ttl must be positive or None."
            )

        self._session_id = session_id
        self._max_events = max_events
        self._event_ttl = event_ttl

        self._context = ContextState.create(
            session_id=session_id
        )

        self._events: deque[ContextEvent] = deque(
            maxlen=max_events
        )

        self._lock = RLock()

    @property
    def session_id(self) -> UUID:
        """Return the session associated with this memory."""

        return self._session_id

    @property
    def context(self) -> ContextState:
        """Return the current immutable context state."""

        with self._lock:
            return self._context

    @property
    def size(self) -> int:
        """Return the number of events currently stored."""

        with self._lock:
            return len(self._events)

    def update_context(
        self,
        context: ContextState,
    ) -> None:
        """
        Replace the current contextual state.

        The supplied state must belong to the same session.
        """

        if context.session_id != self._session_id:
            raise ValueError(
                "Context session_id does not match working memory."
            )

        with self._lock:
            self._context = context

    def append_event(
        self,
        event: ContextEvent,
    ) -> None:
        """
        Add an event to working memory.

        Events from another session are rejected.
        """

        if event.session_id != self._session_id:
            raise ValueError(
                "Event session_id does not match working memory."
            )

        with self._lock:
            self._events.append(event)

            self._context = self._context.add_event(
                event
            )

    def append_events(
        self,
        events: Iterator[ContextEvent],
    ) -> None:
        """Append multiple events atomically."""

        events = tuple(events)

        for event in events:
            if event.session_id != self._session_id:
                raise ValueError(
                    "Event session_id does not match working memory."
                )

        with self._lock:
            for event in events:
                self._events.append(event)
                self._context = self._context.add_event(
                    event
                )

    def get_recent_events(
        self,
        limit: int | None = None,
    ) -> tuple[ContextEvent, ...]:
        """
        Return the most recent events.

        Events are returned newest-first.
        """

        with self._lock:
            events = tuple(reversed(self._events))

        if limit is None:
            return events

        if limit <= 0:
            return ()

        return events[:limit]

    def get_events_since(
        self,
        timestamp: datetime,
    ) -> tuple[ContextEvent, ...]:
        """Return events occurring at or after the supplied timestamp."""

        if timestamp.tzinfo is None:
            raise ValueError(
                "timestamp must be timezone-aware."
            )

        with self._lock:
            return tuple(
                event
                for event in self._events
                if event.timestamp >= timestamp
            )

    def find_events(
        self,
        predicate: Callable[[ContextEvent], bool],
    ) -> tuple[ContextEvent, ...]:
        """
        Return events matching a caller-provided predicate.

        This keeps the memory component generic while allowing higher
        layers to implement domain-specific retrieval logic.
        """

        with self._lock:
            return tuple(
                event
                for event in self._events
                if predicate(event)
            )

    def expire_old_events(self) -> int:
        """
        Remove events older than the configured TTL.

        Returns:
            Number of events removed.
        """

        if self._event_ttl is None:
            return 0

        cutoff = datetime.now(timezone.utc) - self._event_ttl

        with self._lock:
            retained = deque(
                (
                    event
                    for event in self._events
                    if event.timestamp >= cutoff
                ),
                maxlen=self._max_events,
            )

            removed = len(self._events) - len(retained)

            self._events = retained

            return removed

    def snapshot(self) -> MemorySnapshot:
        """
        Capture an immutable snapshot of the current working memory.
        """

        with self._lock:
            return MemorySnapshot(
                session_id=self._session_id,
                context=self._context,
                events=tuple(self._events),
                captured_at=datetime.now(timezone.utc),
            )

    def clear(self) -> None:
        """
        Clear working memory and create a fresh context state.

        The session itself remains unchanged.
        """

        with self._lock:
            self._events.clear()

            self._context = ContextState.create(
                session_id=self._session_id
            )