"""
In-memory persistence backend for the Context Understanding Module.

This implementation is intended for:

    - development
    - testing
    - local execution
    - dependency injection

It is NOT intended as durable production storage because all data is
lost when the Python process terminates.
"""

from __future__ import annotations

from datetime import datetime, timezone
from threading import RLock
from uuid import UUID

from ..models.context import ContextState
from ..models.event import ContextEvent
from .base import ContextPersistence


class InMemoryContextPersistence(ContextPersistence):
    """
    Thread-safe in-memory persistence implementation.

    Data is isolated by session ID.

    The implementation keeps:
        - latest ContextState per session
        - events indexed by event ID
        - event ordering per session

    All returned collections are immutable tuples.
    """

    def __init__(self) -> None:
        self._contexts: dict[
            UUID,
            ContextState,
        ] = {}

        self._events: dict[
            UUID,
            ContextEvent,
        ] = {}

        self._session_events: dict[
            UUID,
            list[UUID],
        ] = {}

        self._lock = RLock()

    def save_context(
        self,
        context: ContextState,
    ) -> None:
        """
        Persist the latest context state for a session.
        """

        with self._lock:
            self._contexts[
                context.session_id
            ] = context

    def load_context(
        self,
        session_id: UUID,
    ) -> ContextState | None:
        """
        Load the latest context for a session.
        """

        with self._lock:
            return self._contexts.get(
                session_id
            )

    def delete_context(
        self,
        session_id: UUID,
    ) -> bool:
        """
        Delete only the stored ContextState.

        Events remain untouched.
        """

        with self._lock:
            return (
                self._contexts.pop(
                    session_id,
                    None,
                )
                is not None
            )

    def save_event(
        self,
        event: ContextEvent,
    ) -> None:
        """
        Persist a single event.

        Duplicate event IDs are treated as idempotent writes.
        """

        with self._lock:
            existing = self._events.get(
                event.event_id
            )

            if existing is not None:
                return

            self._events[
                event.event_id
            ] = event

            session_event_ids = (
                self._session_events
                .setdefault(
                    event.session_id,
                    [],
                )
            )

            session_event_ids.append(
                event.event_id
            )

            self._sort_session_events(
                event.session_id
            )

    def save_events(
        self,
        events: tuple[ContextEvent, ...],
    ) -> None:
        """
        Persist multiple events.

        The operation is idempotent with respect to event IDs.
        """

        with self._lock:
            for event in events:
                if event.event_id in self._events:
                    continue

                self._events[
                    event.event_id
                ] = event

                session_event_ids = (
                    self._session_events
                    .setdefault(
                        event.session_id,
                        [],
                    )
                )

                session_event_ids.append(
                    event.event_id
                )

            session_ids = {
                event.session_id
                for event in events
            }

            for session_id in session_ids:
                self._sort_session_events(
                    session_id
                )

    def get_event(
        self,
        event_id: UUID,
    ) -> ContextEvent | None:
        """
        Retrieve an event by ID.
        """

        with self._lock:
            return self._events.get(
                event_id
            )

    def get_events(
        self,
        session_id: UUID,
        *,
        limit: int | None = None,
    ) -> tuple[ContextEvent, ...]:
        """
        Retrieve session events newest-first.
        """

        if limit is not None and limit <= 0:
            return ()

        with self._lock:
            event_ids = self._session_events.get(
                session_id,
                [],
            )

            events = [
                self._events[event_id]
                for event_id in event_ids
                if event_id in self._events
            ]

            events.sort(
                key=lambda event: event.timestamp,
                reverse=True,
            )

            if limit is not None:
                events = events[:limit]

            return tuple(events)

    def get_events_since(
        self,
        session_id: UUID,
        timestamp: datetime,
    ) -> tuple[ContextEvent, ...]:
        """
        Retrieve events occurring at or after timestamp.
        """

        if timestamp.tzinfo is None:
            raise ValueError(
                "timestamp must be timezone-aware."
            )

        with self._lock:
            event_ids = self._session_events.get(
                session_id,
                [],
            )

            events = [
                self._events[event_id]
                for event_id in event_ids
                if (
                    event_id in self._events
                    and self._events[event_id].timestamp
                    >= timestamp
                )
            ]

            events.sort(
                key=lambda event: event.timestamp,
                reverse=True,
            )

            return tuple(events)

    def delete_session(
        self,
        session_id: UUID,
    ) -> bool:
        """
        Delete all persisted data associated with a session.
        """

        with self._lock:
            deleted = False

            if (
                self._contexts.pop(
                    session_id,
                    None,
                )
                is not None
            ):
                deleted = True

            event_ids = self._session_events.pop(
                session_id,
                [],
            )

            for event_id in event_ids:
                if (
                    self._events.pop(
                        event_id,
                        None,
                    )
                    is not None
                ):
                    deleted = True

            return deleted

    def health_check(self) -> bool:
        """
        In-memory backend is available whenever the object exists.
        """

        return True

    def clear(self) -> None:
        """
        Clear the entire persistence backend.

        Primarily useful for tests and application shutdown.
        """

        with self._lock:
            self._contexts.clear()
            self._events.clear()
            self._session_events.clear()

    def context_count(self) -> int:
        """Return the number of persisted sessions."""

        with self._lock:
            return len(self._contexts)

    def event_count(self) -> int:
        """Return the total number of persisted events."""

        with self._lock:
            return len(self._events)

    def _sort_session_events(
        self,
        session_id: UUID,
    ) -> None:
        """
        Keep session event IDs chronologically ordered.

        This method must be called while holding _lock.
        """

        event_ids = self._session_events.get(
            session_id
        )

        if not event_ids:
            return

        event_ids.sort(
            key=lambda event_id: (
                self._events[event_id].timestamp
                if event_id in self._events
                else datetime.min.replace(
                    tzinfo=timezone.utc
                )
            )
        )