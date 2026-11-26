"""
Tests for Context Understanding persistence backends.
"""

from __future__ import annotations

from datetime import datetime, timezone
from uuid import uuid4

import pytest

from context_understanding.models.context import ContextState
from context_understanding.models.event import (
    ContextEvent,
    EventImportance,
    EventType,
)
from context_understanding.persistence import (
    InMemoryContextPersistence,
)


def create_event(
    session_id,
) -> ContextEvent:
    """Create a valid test event."""

    return ContextEvent(
        event_id=uuid4(),
        session_id=session_id,
        event_type=EventType.ENTITY_MENTIONED,
        timestamp=datetime.now(
            timezone.utc
        ),
        importance=EventImportance.NORMAL,
        payload={
            "description": "Test event",
        },
        related_entity_ids=(),
    )


def create_context(
    session_id,
) -> ContextState:
    """Create a minimal test context."""

    return ContextState(
        session_id=session_id,
    )


class TestInMemoryContextPersistence:

    def test_health_check(self) -> None:
        backend = (
            InMemoryContextPersistence()
        )

        assert backend.health_check() is True

    def test_context_can_be_saved_and_loaded(self) -> None:
        backend = (
            InMemoryContextPersistence()
        )

        session_id = uuid4()

        context = create_context(
            session_id
        )

        backend.save_context(
            context
        )

        loaded = backend.load_context(
            session_id
        )

        assert loaded == context

    def test_missing_context_returns_none(self) -> None:
        backend = (
            InMemoryContextPersistence()
        )

        assert (
            backend.load_context(
                uuid4()
            )
            is None
        )

    def test_event_can_be_saved_and_loaded(self) -> None:
        backend = (
            InMemoryContextPersistence()
        )

        session_id = uuid4()

        event = create_event(
            session_id
        )

        backend.save_event(
            event
        )

        loaded = backend.get_event(
            event.event_id
        )

        assert loaded == event

    def test_events_are_isolated_by_session(self) -> None:
        backend = (
            InMemoryContextPersistence()
        )

        session_a = uuid4()
        session_b = uuid4()

        event_a = create_event(
            session_a
        )

        event_b = create_event(
            session_b
        )

        backend.save_events(
            (
                event_a,
                event_b,
            )
        )

        events_a = backend.get_events(
            session_a
        )

        events_b = backend.get_events(
            session_b
        )

        assert events_a == (
            event_a,
        )

        assert events_b == (
            event_b,
        )

    def test_events_are_returned_newest_first(
        self,
    ) -> None:
        backend = (
            InMemoryContextPersistence()
        )

        session_id = uuid4()

        older = ContextEvent(
            event_id=uuid4(),
            session_id=session_id,
            event_type=EventType.ENTITY_MENTIONED,
            timestamp=datetime(
                2026,
                1,
                1,
                tzinfo=timezone.utc,
            ),
            importance=EventImportance.NORMAL,
            payload={
                "description": "Older"
            },
            related_entity_ids=(),
        )

        newer = ContextEvent(
            event_id=uuid4(),
            session_id=session_id,
            event_type=EventType.ENTITY_MENTIONED,
            timestamp=datetime(
                2026,
                1,
                2,
                tzinfo=timezone.utc,
            ),
            importance=EventImportance.NORMAL,
            payload={
                "description": "Newer"
            },
            related_entity_ids=(),
        )

        backend.save_events(
            (
                older,
                newer,
            )
        )

        events = backend.get_events(
            session_id
        )

        assert events == (
            newer,
            older,
        )

    def test_duplicate_event_is_idempotent(
        self,
    ) -> None:
        backend = (
            InMemoryContextPersistence()
        )

        session_id = uuid4()

        event = create_event(
            session_id
        )

        backend.save_event(
            event
        )

        backend.save_event(
            event
        )

        events = backend.get_events(
            session_id
        )

        assert len(events) == 1

    def test_delete_context(
        self,
    ) -> None:
        backend = (
            InMemoryContextPersistence()
        )

        session_id = uuid4()

        context = create_context(
            session_id
        )

        backend.save_context(
            context
        )

        assert backend.delete_context(
            session_id
        ) is True

        assert backend.load_context(
            session_id
        ) is None

        assert backend.delete_context(
            session_id
        ) is False

    def test_delete_session_removes_context_and_events(
        self,
    ) -> None:
        backend = (
            InMemoryContextPersistence()
        )

        session_id = uuid4()

        context = create_context(
            session_id
        )

        event = create_event(
            session_id
        )

        backend.save_context(
            context
        )

        backend.save_event(
            event
        )

        assert backend.delete_session(
            session_id
        ) is True

        assert backend.load_context(
            session_id
        ) is None

        assert backend.get_events(
            session_id
        ) == ()

        assert backend.get_event(
            event.event_id
        ) is None

    def test_get_events_since(
        self,
    ) -> None:
        backend = (
            InMemoryContextPersistence()
        )

        session_id = uuid4()

        first = ContextEvent(
            event_id=uuid4(),
            session_id=session_id,
            event_type=EventType.ENTITY_MENTIONED,
            timestamp=datetime(
                2026,
                1,
                1,
                tzinfo=timezone.utc,
            ),
            importance=EventImportance.NORMAL,
            payload={},
            related_entity_ids=(),
        )

        second = ContextEvent(
            event_id=uuid4(),
            session_id=session_id,
            event_type=EventType.ENTITY_MENTIONED,
            timestamp=datetime(
                2026,
                1,
                2,
                tzinfo=timezone.utc,
            ),
            importance=EventImportance.NORMAL,
            payload={},
            related_entity_ids=(),
        )

        backend.save_events(
            (
                first,
                second,
            )
        )

        results = backend.get_events_since(
            session_id,
            datetime(
                2026,
                1,
                2,
                tzinfo=timezone.utc,
            ),
        )

        assert results == (
            second,
        )

    def test_clear_removes_everything(
        self,
    ) -> None:
        backend = (
            InMemoryContextPersistence()
        )

        session_id = uuid4()

        backend.save_context(
            create_context(
                session_id
            )
        )

        backend.save_event(
            create_event(
                session_id
            )
        )

        backend.clear()

        assert backend.context_count() == 0
        assert backend.event_count() == 0