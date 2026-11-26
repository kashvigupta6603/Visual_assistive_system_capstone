"""
Boundary and robustness tests for Context Understanding.
"""

from __future__ import annotations

from datetime import datetime, timedelta, timezone
from uuid import uuid4

import pytest

from context_understanding import create_session

from context_understanding.engine.resolver import (
    ContextResolver,
)

from context_understanding.exceptions import (
    ContextValidationError,
)

from context_understanding.memory.episodic_memory import (
    EpisodicMemory,
)

from context_understanding.models.entity import (
    Entity,
    EntityType,
)

from context_understanding.models.event import (
    ContextEvent,
    EventImportance,
    EventType,
)

from context_understanding.models.reference import (
    Reference,
    ReferenceType,
)

from context_understanding.persistence import (
    InMemoryContextPersistence,
)


def create_entity(
    name: str = "Library",
) -> Entity:
    """Create a valid test entity."""

    return Entity(
        id=uuid4(),
        name=name,
        entity_type=EntityType.LOCATION,
        confidence=0.95,
        aliases=(),
    )


def create_event(
    session_id,
    *,
    timestamp: datetime | None = None,
    event_id=None,
) -> ContextEvent:
    """Create a valid test event."""

    return ContextEvent(
        event_id=event_id or uuid4(),
        session_id=session_id,
        event_type=EventType.ENTITY_MENTIONED,
        timestamp=(
            timestamp
            or datetime.now(timezone.utc)
        ),
        importance=EventImportance.NORMAL,
        payload={
            "description": "Test event",
        },
        related_entity_ids=(),
    )


def create_reference(
    text: str = "Library",
) -> Reference:
    """Create a valid test reference."""

    return Reference(
        text=text,
        reference_type=ReferenceType.COREFERENCE,
        confidence=0.90,
    )


class TestInputBoundaries:
    """Validate public API boundary behavior."""

    def test_empty_process_is_valid(self) -> None:
        service = create_session()

        result = service.process()

        assert result.validation.valid
        assert result.context is not None

    def test_empty_references_return_empty_results(
        self,
    ) -> None:
        service = create_session()

        results = service.resolve_many(())

        assert results == ()

    def test_empty_query_is_handled(self) -> None:
        service = create_session()

        with pytest.raises(ValueError, match="query cannot be empty"):
            service.retrieve("")

    def test_whitespace_query_is_handled(
        self,
    ) -> None:
        service = create_session()

        with pytest.raises(ValueError, match="query cannot be empty"):
            service.retrieve("   ")

    def test_zero_retrieval_limit_is_rejected(
        self,
    ) -> None:
        service = create_session()

        with pytest.raises(
            ValueError,
            match="greater than zero",
        ):
            service.retrieve(
                "Library",
                limit=0,
            )

    def test_negative_retrieval_limit_is_rejected(
        self,
    ) -> None:
        service = create_session()

        with pytest.raises(
            ValueError,
            match="greater than zero",
        ):
            service.retrieve(
                "Library",
                limit=-1,
            )


class TestMemoryBoundaries:
    """Test episodic memory limits and invalid inputs."""

    def test_zero_capacity_is_rejected(
        self,
    ) -> None:
        with pytest.raises(ValueError):
            EpisodicMemory(
                uuid4(),
                max_events=0,
            )

    def test_negative_capacity_is_rejected(
        self,
    ) -> None:
        with pytest.raises(ValueError):
            EpisodicMemory(
                uuid4(),
                max_events=-1,
            )

    def test_memory_capacity_is_enforced(
        self,
    ) -> None:
        session_id = uuid4()

        memory = EpisodicMemory(
            session_id,
            max_events=5,
        )

        events = tuple(
            create_event(
                session_id,
                timestamp=datetime(
                    2026,
                    1,
                    1,
                    tzinfo=timezone.utc,
                )
                + timedelta(
                    minutes=index
                ),
            )
            for index in range(10)
        )

        memory.store_many(events)

        assert memory.count() == 5

        stored = memory.get_recent(
            limit=10
        )

        assert len(stored) == 5

        stored_ids = {
            event.event_id
            for event in stored
        }

        expected_ids = {
            event.event_id
            for event in events[-5:]
        }

        assert stored_ids == expected_ids

    def test_event_from_wrong_session_is_rejected(
        self,
    ) -> None:
        memory = EpisodicMemory(
            uuid4()
        )

        event = create_event(
            uuid4()
        )

        with pytest.raises(ValueError):
            memory.store(event)

    def test_negative_recent_limit_returns_empty(
        self,
    ) -> None:
        memory = EpisodicMemory(
            uuid4()
        )

        assert memory.get_recent(
            limit=-1
        ) == ()

    def test_zero_recent_limit_returns_empty(
        self,
    ) -> None:
        memory = EpisodicMemory(
            uuid4()
        )

        assert memory.get_recent(
            limit=0
        ) == ()

    def test_naive_timestamp_is_rejected(
        self,
    ) -> None:
        memory = EpisodicMemory(
            uuid4()
        )

        with pytest.raises(ValueError):
            memory.get_since(
                datetime.now()
            )

    def test_naive_prune_timestamp_is_rejected(
        self,
    ) -> None:
        memory = EpisodicMemory(
            uuid4()
        )

        with pytest.raises(ValueError):
            memory.prune_before(
                datetime.now()
            )

    def test_non_positive_age_is_rejected(
        self,
    ) -> None:
        memory = EpisodicMemory(
            uuid4()
        )

        with pytest.raises(ValueError):
            memory.prune_older_than(
                timedelta(0)
            )


class TestPersistenceBoundaries:
    """Test persistence edge cases."""

    def test_missing_event_returns_none(
        self,
    ) -> None:
        backend = (
            InMemoryContextPersistence()
        )

        assert backend.get_event(
            uuid4()
        ) is None

    def test_missing_session_returns_empty_events(
        self,
    ) -> None:
        backend = (
            InMemoryContextPersistence()
        )

        assert backend.get_events(
            uuid4()
        ) == ()

    def test_zero_event_limit_returns_empty(
        self,
    ) -> None:
        backend = (
            InMemoryContextPersistence()
        )

        assert backend.get_events(
            uuid4(),
            limit=0,
        ) == ()

    def test_negative_event_limit_returns_empty(
        self,
    ) -> None:
        backend = (
            InMemoryContextPersistence()
        )

        assert backend.get_events(
            uuid4(),
            limit=-1,
        ) == ()

    def test_naive_persistence_timestamp_is_rejected(
        self,
    ) -> None:
        backend = (
            InMemoryContextPersistence()
        )

        with pytest.raises(ValueError):
            backend.get_events_since(
                uuid4(),
                datetime.now(),
            )

    def test_delete_missing_session_is_false(
        self,
    ) -> None:
        backend = (
            InMemoryContextPersistence()
        )

        assert backend.delete_session(
            uuid4()
        ) is False


class TestSessionIsolation:
    """Verify cross-session contamination is impossible."""

    def test_entities_do_not_cross_sessions(
        self,
    ) -> None:
        service_a = create_session()
        service_b = create_session()

        entity = create_entity()

        service_a.process(
            entities=(entity,)
        )

        assert (
            service_a.get_entity(
                entity.id
            )
            == entity
        )

        assert (
            service_b.get_entity(
                entity.id
            )
            is None
        )

    def test_events_do_not_cross_sessions(
        self,
    ) -> None:
        service_a = create_session()
        service_b = create_session()

        event = create_event(
            service_a.session_id
        )

        service_a.process(
            events=(event,)
        )

        assert any(
            item.event_id == event.event_id
            for item in service_a.get_recent_events()
        )

        assert not any(
            item.event_id == event.event_id
            for item in service_b.get_recent_events()
        )


class TestDuplicateHandling:
    """Test idempotent object handling."""

    def test_duplicate_event_id_is_idempotent(
        self,
    ) -> None:
        service = create_session()

        event_id = uuid4()

        event_a = create_event(
            service.session_id,
            event_id=event_id,
        )

        event_b = create_event(
            service.session_id,
            event_id=event_id,
        )

        service.process(
            events=(event_a,)
        )

        service.process(
            events=(event_b,)
        )

        events = (
            service.get_recent_events()
        )

        matching = [
            event
            for event in events
            if event.event_id == event_id
        ]

        assert len(matching) == 1


class TestResolverBoundaries:
    """Test resolver behavior with unusual references."""

    def test_empty_reference_text_is_rejected(
        self,
    ) -> None:
        with pytest.raises(
            ValueError,
            match="Reference text cannot be empty",
        ):
            create_reference("")

    def test_unknown_reference_does_not_force_match(
        self,
    ) -> None:
        service = create_session()

        entity = create_entity(
            "Library"
        )

        reference = create_reference(
            "CompletelyUnknownLocation"
        )

        service.process(
            entities=(entity,)
        )

        result = service.resolve(
            reference
        )

        assert result.resolved_entity is None

    def test_exact_entity_match_resolves(
        self,
    ) -> None:
        service = create_session()

        entity = create_entity(
            "Library"
        )

        reference = create_reference(
            "Library"
        )

        service.process(
            entities=(entity,)
        )

        result = service.resolve(
            reference
        )

        assert (
            result.resolved_entity
            == entity
        )

        assert (
            result.confidence
            >= 0.0
        )