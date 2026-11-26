"""
Episodic memory for the Context Understanding Module.

Episodic memory stores contextual events beyond the short-term working
memory window.

The memory layer supports optional persistence through the
ContextPersistence abstraction. This keeps the memory implementation
independent of any specific database.
"""

from __future__ import annotations

from dataclasses import dataclass
from datetime import datetime, timedelta, timezone
from threading import RLock
from uuid import UUID

from ..models.event import ContextEvent
from ..persistence.base import ContextPersistence


@dataclass(frozen=True, slots=True)
class EpisodicMemorySnapshot:
    """
    Immutable snapshot of episodic memory metadata.
    """

    session_id: UUID
    event_count: int
    oldest_event: datetime | None
    newest_event: datetime | None


class EpisodicMemory:
    """
    Long-term contextual event memory.

    Responsibilities:

        - store contextual events
        - retrieve historical events
        - retrieve events by entity
        - retrieve events by time
        - enforce memory limits
        - optionally persist events

    The class does not perform:
        - semantic interpretation
        - entity resolution
        - intent detection
        - navigation
        - safety analysis
    """

    def __init__(
        self,
        session_id: UUID,
        *,
        max_events: int = 1000,
        persistence: ContextPersistence | None = None,
    ) -> None:
        if max_events <= 0:
            raise ValueError(
                "max_events must be greater than zero."
            )

        self._session_id = session_id

        self._max_events = max_events

        self._persistence = persistence

        self._events: dict[
            UUID,
            ContextEvent,
        ] = {}

        self._lock = RLock()

        self._load_persisted_events()

    @property
    def session_id(self) -> UUID:
        """Return the session ID."""

        return self._session_id

    @property
    def max_events(self) -> int:
        """Return configured memory capacity."""

        return self._max_events

    @property
    def persistence(
        self,
    ) -> ContextPersistence | None:
        """Return the configured persistence backend."""

        return self._persistence

    def store(
        self,
        event: ContextEvent,
    ) -> None:
        """
        Store one contextual event.

        Duplicate event IDs are handled idempotently.
        """

        self._validate_event_session(
            event
        )

        with self._lock:
            if event.event_id in self._events:
                return

            self._events[
                event.event_id
            ] = event

            self._enforce_capacity()

            if self._persistence is not None:
                self._persistence.save_event(
                    event
                )

    def store_many(
        self,
        events: tuple[ContextEvent, ...],
    ) -> None:
        """
        Store multiple contextual events.
        """

        for event in events:
            self._validate_event_session(
                event
            )

        with self._lock:
            new_events = [
                event
                for event in events
                if event.event_id
                not in self._events
            ]

            for event in new_events:
                self._events[
                    event.event_id
                ] = event

            self._enforce_capacity()

            if (
                self._persistence is not None
                and new_events
            ):
                self._persistence.save_events(
                    tuple(new_events)
                )

    def get(
        self,
        event_id: UUID,
    ) -> ContextEvent | None:
        """Retrieve an event by ID."""

        with self._lock:
            event = self._events.get(
                event_id
            )

            if event is not None:
                return event

        if self._persistence is not None:
            event = self._persistence.get_event(
                event_id
            )

            if (
                event is not None
                and event.session_id
                == self._session_id
            ):
                return event

        return None

    def get_recent(
        self,
        limit: int = 20,
    ) -> tuple[ContextEvent, ...]:
        """
        Retrieve the most recent events.

        Events are returned newest-first.
        """

        if limit <= 0:
            return ()

        with self._lock:
            events = sorted(
                self._events.values(),
                key=lambda event: event.timestamp,
                reverse=True,
            )[:limit]

        if len(events) >= limit:
            return tuple(events)

        if self._persistence is not None:
            persisted = (
                self._persistence.get_events(
                    self._session_id,
                    limit=limit,
                )
            )

            merged = self._merge_events(
                tuple(events),
                persisted,
            )

            return merged[:limit]

        return tuple(events)

    def get_since(
        self,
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
            local_events = tuple(
                event
                for event in self._events.values()
                if event.timestamp >= timestamp
            )

        if self._persistence is not None:
            persisted_events = (
                self._persistence
                .get_events_since(
                    self._session_id,
                    timestamp,
                )
            )

            return self._merge_events(
                local_events,
                persisted_events,
            )

        return tuple(
            sorted(
                local_events,
                key=lambda event: event.timestamp,
                reverse=True,
            )
        )

    def get_by_entity(
        self,
        entity_id: UUID,
        *,
        limit: int | None = None,
    ) -> tuple[ContextEvent, ...]:
        """
        Retrieve events associated with an entity.
        """

        if (
            limit is not None
            and limit <= 0
        ):
            return ()

        with self._lock:
            events = tuple(
                event
                for event in self._events.values()
                if event.references_entity(
                    entity_id
                )
            )

        if self._persistence is not None:
            persisted = (
                self._persistence
                .get_events(
                    self._session_id
                )
            )

            events = self._merge_events(
                events,
                tuple(
                    event
                    for event in persisted
                    if event.references_entity(
                        entity_id
                    )
                ),
            )

        events = tuple(
            sorted(
                events,
                key=lambda event: event.timestamp,
                reverse=True,
            )
        )

        if limit is not None:
            return events[:limit]

        return events

    def get_by_type(
        self,
        event_type: str,
        *,
        limit: int | None = None,
    ) -> tuple[ContextEvent, ...]:
        """
        Retrieve events matching an event type.
        """

        normalized_type = (
            event_type.strip().casefold()
        )

        if not normalized_type:
            raise ValueError(
                "event_type cannot be empty."
            )

        if (
            limit is not None
            and limit <= 0
        ):
            return ()

        with self._lock:
            events = tuple(
                event
                for event in self._events.values()
                if event.event_type.value.casefold()
                == normalized_type
            )

        if self._persistence is not None:
            persisted = (
                self._persistence
                .get_events(
                    self._session_id
                )
            )

            events = self._merge_events(
                events,
                tuple(
                    event
                    for event in persisted
                    if event.event_type.value.casefold()
                    == normalized_type
                ),
            )

        events = tuple(
            sorted(
                events,
                key=lambda event: event.timestamp,
                reverse=True,
            )
        )

        if limit is not None:
            return events[:limit]

        return events

    def count(self) -> int:
        """Return the number of locally cached events."""

        with self._lock:
            return len(self._events)

    def snapshot(self) -> EpisodicMemorySnapshot:
        """Return an immutable memory snapshot."""

        with self._lock:
            events = tuple(
                self._events.values()
            )

        if not events:
            return EpisodicMemorySnapshot(
                session_id=self._session_id,
                event_count=0,
                oldest_event=None,
                newest_event=None,
            )

        timestamps = [
            event.timestamp
            for event in events
        ]

        return EpisodicMemorySnapshot(
            session_id=self._session_id,
            event_count=len(events),
            oldest_event=min(timestamps),
            newest_event=max(timestamps),
        )

    def clear(self) -> None:
        """
        Clear session events.

        If persistence is configured, persisted session data is also
        removed.
        """

        with self._lock:
            self._events.clear()

            if self._persistence is not None:
                self._persistence.delete_session(
                    self._session_id
                )

    def prune_before(
        self,
        timestamp: datetime,
    ) -> int:
        """
        Remove local events older than timestamp.

        Returns:
            Number of locally removed events.

        Note:
            Persistent deletion is intentionally not performed here
            because the persistence contract currently does not expose
            selective event deletion.
        """

        if timestamp.tzinfo is None:
            raise ValueError(
                "timestamp must be timezone-aware."
            )

        with self._lock:
            event_ids = [
                event_id
                for event_id, event
                in self._events.items()
                if event.timestamp < timestamp
            ]

            for event_id in event_ids:
                del self._events[event_id]

            return len(event_ids)

    def prune_older_than(
        self,
        age: timedelta,
    ) -> int:
        """
        Remove locally cached events older than the specified age.
        """

        if age <= timedelta(0):
            raise ValueError(
                "age must be positive."
            )

        cutoff = (
            datetime.now(timezone.utc)
            - age
        )

        return self.prune_before(
            cutoff
        )

    def health_check(self) -> bool:
        """
        Check memory and optional persistence health.
        """

        if self._persistence is None:
            return True

        return self._persistence.health_check()

    def _load_persisted_events(self) -> None:
        """
        Load persisted events for the current session.

        Failure to load persistence is allowed to propagate because
        silently starting with incomplete historical context can cause
        incorrect contextual decisions.
        """

        if self._persistence is None:
            return

        events = self._persistence.get_events(
            self._session_id,
            limit=self._max_events,
        )

        with self._lock:
            for event in events:
                self._events[
                    event.event_id
                ] = event

            self._enforce_capacity()

    def _enforce_capacity(self) -> None:
        """
        Keep only the newest max_events in local memory.

        This method must be called while holding _lock.
        """

        if len(self._events) <= self._max_events:
            return

        ordered_events = sorted(
            self._events.values(),
            key=lambda event: event.timestamp,
            reverse=True,
        )

        retained = ordered_events[
            :self._max_events
        ]

        self._events = {
            event.event_id: event
            for event in retained
        }

    def _validate_event_session(
        self,
        event: ContextEvent,
    ) -> None:
        """Ensure event belongs to this memory session."""

        if event.session_id != self._session_id:
            raise ValueError(
                "Event belongs to a different session."
            )

    @staticmethod
    def _merge_events(
        first: tuple[ContextEvent, ...],
        second: tuple[ContextEvent, ...],
    ) -> tuple[ContextEvent, ...]:
        """
        Merge event collections by stable event ID.
        """

        merged: dict[
            UUID,
            ContextEvent,
        ] = {}

        for event in (
            *first,
            *second,
        ):
            merged[event.event_id] = event

        return tuple(
            sorted(
                merged.values(),
                key=lambda event: event.timestamp,
                reverse=True,
            )
        )