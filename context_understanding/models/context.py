"""
Context state models.

Defines the structured state maintained by the Context Understanding
Module for an active interaction/session.
"""

from __future__ import annotations

from dataclasses import dataclass, field
from datetime import datetime, timezone
from enum import Enum
from typing import Any, Mapping
from uuid import UUID, uuid4

from .entity import Entity
from .event import ContextEvent
from .reference import Reference


class ContextStatus(str, Enum):
    """Lifecycle state of a context."""

    ACTIVE = "active"
    STALE = "stale"
    EXPIRED = "expired"
    INVALID = "invalid"


class ResolutionStatus(str, Enum):
    """Overall state of contextual resolution."""

    COMPLETE = "complete"
    PARTIAL = "partial"
    AMBIGUOUS = "ambiguous"
    UNRESOLVED = "unresolved"
    CONFLICTING = "conflicting"


@dataclass(frozen=True, slots=True)
class ActiveGoal:
    """
    Represents the currently active user goal.

    The Context module stores the goal but does not decide how the goal
    should be executed. Execution belongs to downstream modules.
    """

    goal_type: str
    description: str

    target_entity_id: UUID | None = None

    confidence: float = 1.0

    created_at: datetime = field(
        default_factory=lambda: datetime.now(timezone.utc)
    )

    metadata: Mapping[str, Any] = field(default_factory=dict)

    def __post_init__(self) -> None:
        if not self.goal_type.strip():
            raise ValueError("goal_type cannot be empty.")

        if not self.description.strip():
            raise ValueError("description cannot be empty.")

        if not 0.0 <= self.confidence <= 1.0:
            raise ValueError(
                "Goal confidence must be between 0.0 and 1.0."
            )

        if self.created_at.tzinfo is None:
            raise ValueError(
                "created_at must be timezone-aware."
            )


@dataclass(frozen=True, slots=True)
class ContextState:
    """
    Complete structured state of the current contextual session.

    This is the primary object passed between the Context Understanding
    components.

    The object is immutable. Context updates should produce a new state
    instead of mutating an existing state.
    """

    session_id: UUID

    context_id: UUID = field(default_factory=uuid4)

    status: ContextStatus = ContextStatus.ACTIVE

    resolution_status: ResolutionStatus = ResolutionStatus.UNRESOLVED

    entities: tuple[Entity, ...] = field(default_factory=tuple)

    references: tuple[Reference, ...] = field(default_factory=tuple)

    events: tuple[ContextEvent, ...] = field(default_factory=tuple)

    active_goal: ActiveGoal | None = None

    current_location_entity_id: UUID | None = None

    previous_location_entity_id: UUID | None = None

    active_entity_id: UUID | None = None

    confidence: float = 0.0

    turn_count: int = 0

    created_at: datetime = field(
        default_factory=lambda: datetime.now(timezone.utc)
    )

    updated_at: datetime = field(
        default_factory=lambda: datetime.now(timezone.utc)
    )

    metadata: Mapping[str, Any] = field(default_factory=dict)

    def __post_init__(self) -> None:
        """Validate context state."""

        if not 0.0 <= self.confidence <= 1.0:
            raise ValueError(
                "Context confidence must be between 0.0 and 1.0."
            )

        if self.turn_count < 0:
            raise ValueError("turn_count cannot be negative.")

        if self.created_at.tzinfo is None:
            raise ValueError(
                "created_at must be timezone-aware."
            )

        if self.updated_at.tzinfo is None:
            raise ValueError(
                "updated_at must be timezone-aware."
            )

        if self.updated_at < self.created_at:
            raise ValueError(
                "updated_at cannot be earlier than created_at."
            )

        object.__setattr__(
            self,
            "entities",
            tuple(self.entities),
        )

        object.__setattr__(
            self,
            "references",
            tuple(self.references),
        )

        object.__setattr__(
            self,
            "events",
            tuple(self.events),
        )

    @classmethod
    def create(cls, session_id: UUID) -> ContextState:
        """
        Create an empty active context for a new session.
        """

        now = datetime.now(timezone.utc)

        return cls(
            session_id=session_id,
            status=ContextStatus.ACTIVE,
            resolution_status=ResolutionStatus.UNRESOLVED,
            confidence=0.0,
            created_at=now,
            updated_at=now,
        )

    @property
    def is_active(self) -> bool:
        """Return whether the context is currently usable."""

        return self.status == ContextStatus.ACTIVE

    @property
    def is_resolved(self) -> bool:
        """Return whether contextual resolution is complete."""

        return (
            self.resolution_status
            == ResolutionStatus.COMPLETE
        )

    def get_entity(self, entity_id: UUID) -> Entity | None:
        """Return an entity by ID."""

        for entity in self.entities:
            if entity.id == entity_id:
                return entity

        return None

    def get_reference(self, reference_id: UUID) -> Reference | None:
        """Return a reference by ID."""

        for reference in self.references:
            if reference.id == reference_id:
                return reference

        return None

    def add_entity(self, entity: Entity) -> ContextState:
        """
        Return a new context containing the supplied entity.

        Existing entities with the same ID are replaced.
        """

        updated_entities = [
            existing
            for existing in self.entities
            if existing.id != entity.id
        ]

        updated_entities.append(entity)

        return self._updated(
            entities=tuple(updated_entities)
        )

    def add_reference(
        self,
        reference: Reference,
    ) -> ContextState:
        """
        Return a new context containing the supplied reference.

        Existing references with the same ID are replaced.
        """

        updated_references = [
            existing
            for existing in self.references
            if existing.id != reference.id
        ]

        updated_references.append(reference)

        return self._updated(
            references=tuple(updated_references)
        )

    def add_event(
        self,
        event: ContextEvent,
    ) -> ContextState:
        """Return a new context containing the supplied event."""

        return self._updated(
            events=(*self.events, event)
        )

    def set_goal(
        self,
        goal: ActiveGoal | None,
    ) -> ContextState:
        """Return a new context with the supplied active goal."""

        return self._updated(active_goal=goal)

    def set_active_entity(
        self,
        entity_id: UUID | None,
    ) -> ContextState:
        """Return a new context with a new active entity."""

        return self._updated(
            active_entity_id=entity_id
        )

    def set_current_location(
        self,
        entity_id: UUID | None,
    ) -> ContextState:
        """
        Return a new context with an updated current location.

        The previous current location is automatically moved into
        previous_location_entity_id.
        """

        return self._updated(
            previous_location_entity_id=(
                self.current_location_entity_id
            ),
            current_location_entity_id=entity_id,
        )

    def update_resolution(
        self,
        status: ResolutionStatus,
        confidence: float,
    ) -> ContextState:
        """Update overall contextual resolution."""

        if not 0.0 <= confidence <= 1.0:
            raise ValueError(
                "Context confidence must be between 0.0 and 1.0."
            )

        return self._updated(
            resolution_status=status,
            confidence=confidence,
        )

    def increment_turn(self) -> ContextState:
        """Return a new context with the conversation turn incremented."""

        return self._updated(
            turn_count=self.turn_count + 1
        )

    def mark_stale(self) -> ContextState:
        """Mark the context as stale."""

        return self._updated(
            status=ContextStatus.STALE
        )

    def mark_expired(self) -> ContextState:
        """Mark the context as expired."""

        return self._updated(
            status=ContextStatus.EXPIRED
        )

    def _updated(self, **changes: Any) -> ContextState:
        """
        Create a new ContextState while preserving unchanged fields.

        This method centralizes immutable state transitions.
        """

        changes["updated_at"] = datetime.now(timezone.utc)

        return ContextState(
            session_id=changes.pop(
                "session_id",
                self.session_id,
            ),
            context_id=changes.pop(
                "context_id",
                self.context_id,
            ),
            status=changes.pop(
                "status",
                self.status,
            ),
            resolution_status=changes.pop(
                "resolution_status",
                self.resolution_status,
            ),
            entities=changes.pop(
                "entities",
                self.entities,
            ),
            references=changes.pop(
                "references",
                self.references,
            ),
            events=changes.pop(
                "events",
                self.events,
            ),
            active_goal=changes.pop(
                "active_goal",
                self.active_goal,
            ),
            current_location_entity_id=changes.pop(
                "current_location_entity_id",
                self.current_location_entity_id,
            ),
            previous_location_entity_id=changes.pop(
                "previous_location_entity_id",
                self.previous_location_entity_id,
            ),
            active_entity_id=changes.pop(
                "active_entity_id",
                self.active_entity_id,
            ),
            confidence=changes.pop(
                "confidence",
                self.confidence,
            ),
            turn_count=changes.pop(
                "turn_count",
                self.turn_count,
            ),
            created_at=changes.pop(
                "created_at",
                self.created_at,
            ),
            updated_at=changes.pop(
                "updated_at",
                self.updated_at,
            ),
            metadata=changes.pop(
                "metadata",
                self.metadata,
            ),
        )