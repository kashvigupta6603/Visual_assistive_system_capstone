"""
Integration tests for the Context Understanding Module.

These tests verify that the major components work together through the
public ContextUnderstandingService API.

The tests intentionally avoid testing private implementation details.
"""

from __future__ import annotations

from uuid import uuid4

import pytest

from context_understanding import (
    ContextUnderstandingService,
    create_session,
)

from context_understanding.models.entity import (
    Entity,
    EntityType,
)
from context_understanding.exceptions import (
    ContextValidationError,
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


def create_service() -> ContextUnderstandingService:
    """Create an isolated service for a test."""

    return create_session()


def create_location_entity(
    name: str,
) -> Entity:
    """Create a test location entity."""

    return Entity(
        id=uuid4(),
        name=name,
        entity_type=EntityType.LOCATION,
        confidence=0.95,
        aliases=(),
    )


def create_reference(
    text: str,
    *,
    reference_type: ReferenceType = ReferenceType.COREFERENCE,
) -> Reference:
    """Create a test reference."""

    return Reference(
        id=uuid4(),
        text=text,
        reference_type=reference_type,
        confidence=0.90,
    )


def create_event(
    session_id,
    *,
    entity_id=None,
) -> ContextEvent:
    """Create a test contextual event."""

    related_entity_ids = ()

    if entity_id is not None:
        related_entity_ids = (entity_id,)

    return ContextEvent(
        event_id=uuid4(),
        session_id=session_id,
        event_type=EventType.ENTITY_MENTIONED,
        timestamp=__import__(
            "datetime"
        ).datetime.now(
            __import__(
                "datetime"
            ).timezone.utc
        ),
        importance=EventImportance.NORMAL,
        payload={
            "description": "User observed a location."
        },
        related_entity_ids=related_entity_ids,
    )


class TestServiceInitialization:
    """Verify service construction."""

    def test_service_can_be_created(self) -> None:
        service = create_service()

        assert service is not None
        assert service.session_id is not None
        assert service.context is not None

    def test_new_session_has_empty_context(self) -> None:
        service = create_service()

        context = service.context

        assert context.entities == ()
        assert context.references == ()
        assert context.events == ()
        assert context.turn_count == 0


class TestEntityProcessing:
    """Verify entity processing through the public service."""

    def test_entity_is_added_to_context(self) -> None:
        service = create_service()

        entity = create_location_entity(
            "Library"
        )

        result = service.process(
            entities=(entity,)
        )

        assert result.validation.valid
        assert service.get_entity(
            entity.id
        ) == entity

    def test_multiple_entities_are_preserved(self) -> None:
        service = create_service()

        library = create_location_entity(
            "Library"
        )

        cafeteria = create_location_entity(
            "Cafeteria"
        )

        result = service.process(
            entities=(
                library,
                cafeteria,
            )
        )

        assert result.validation.valid
        assert len(
            result.context.entities
        ) == 2


class TestEventProcessing:
    """Verify event processing and memory integration."""

    def test_event_is_recorded(self) -> None:
        service = create_service()

        event = create_event(
            service.session_id
        )

        result = service.process(
            events=(event,)
        )

        assert result.validation.valid

        recent_events = (
            service.get_recent_events()
        )

        assert any(
            item.event_id == event.event_id
            for item in recent_events
        )

    def test_event_can_reference_entity(self) -> None:
        service = create_service()

        entity = create_location_entity(
            "Library"
        )

        event = create_event(
            service.session_id,
            entity_id=entity.id,
        )

        result = service.process(
            entities=(entity,),
            events=(event,),
        )

        assert result.validation.valid

        history = (
            service.get_entity_history(
                entity.id
            )
        )

        assert any(
            item.event_id == event.event_id
            for item in history
        )


class TestReferenceResolution:
    """Verify contextual reference resolution."""

    def test_reference_can_be_resolved(self) -> None:
        service = create_service()

        library = create_location_entity(
            "Library"
        )

        reference = create_reference(
            "Library",
        )

        result = service.process(
            entities=(library,),
            references=(reference,),
        )

        assert result.validation.valid
        assert len(result.resolutions) == 1

        resolution = result.resolutions[0]

        assert resolution.resolved_entity == library

    def test_unrelated_reference_is_not_forced(self) -> None:
        service = create_service()

        library = create_location_entity(
            "Library"
        )

        reference = create_reference(
            "Parking",
        )

        result = service.process(
            entities=(library,),
            references=(reference,),
        )

        assert result.validation.valid
        assert len(result.resolutions) == 1

        resolution = result.resolutions[0]

        assert (
            resolution.resolved_entity
            is None
        )


class TestRetrieval:
    """Verify contextual retrieval."""

    def test_entity_can_be_retrieved(self) -> None:
        service = create_service()

        library = create_location_entity(
            "Library"
        )

        service.process(
            entities=(library,)
        )

        result = service.retrieve(
            "Library"
        )

        assert result is not None

        assert any(
            item.entity.id == library.id
            for item in result.entities
        )

    def test_recent_context_returns_events(self) -> None:
        service = create_service()

        event = create_event(
            service.session_id
        )

        service.process(
            events=(event,)
        )

        result = service.recent_context()

        assert any(
            item.event.event_id
            == event.event_id
            for item in result.events
        )


class TestValidation:
    """Verify validation behavior."""

    def test_valid_context_passes_validation(self) -> None:
        service = create_service()

        entity = create_location_entity(
            "Library"
        )

        service.process(
            entities=(entity,)
        )

        validation = service.validate()

        assert validation.valid
        assert validation.errors == ()

    def test_wrong_session_event_is_rejected(self) -> None:
        service = create_service()

        event = create_event(
            uuid4()
        )

        with pytest.raises(
            ContextValidationError
        ):
            service.process(
                events=(event,)
            )


class TestMetrics:
    """Verify operational metrics."""

    def test_processing_updates_metrics(self) -> None:
        service = create_service()

        entity = create_location_entity(
            "Library"
        )

        service.process(
            entities=(entity,)
        )

        metrics = service.get_metrics()

        assert (
            metrics.processed_requests
            == 1
        )

        assert (
            metrics.average_processing_time_seconds
            >= 0.0
        )

    def test_resolution_updates_metrics(self) -> None:
        service = create_service()

        entity = create_location_entity(
            "Library"
        )

        reference = create_reference(
            "Library",
        )

        service.process(
            entities=(entity,),
            references=(reference,),
        )

        metrics = service.get_metrics()

        assert (
            metrics.resolution_attempts
            == 1
        )

        assert (
            metrics.resolved_references
            == 1
        )

    def test_retrieval_updates_metrics(self) -> None:
        service = create_service()

        service.retrieve(
            "Library"
        )

        metrics = service.get_metrics()

        assert (
            metrics.retrieval_operations
            == 1
        )


class TestMemoryIsolation:
    """Verify session isolation."""

    def test_sessions_are_isolated(self) -> None:
        service_a = create_service()
        service_b = create_service()

        entity = create_location_entity(
            "Library"
        )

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