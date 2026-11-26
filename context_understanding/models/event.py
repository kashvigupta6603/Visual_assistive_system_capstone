"""
Context event models.

Events represent meaningful occurrences in a conversation or environment.
They form the basis of working memory, episodic memory, context retrieval,
and contextual reasoning.
"""

from __future__ import annotations

from dataclasses import dataclass, field
from datetime import datetime, timezone
from enum import Enum
from typing import Any, Mapping
from uuid import UUID, uuid4


class EventType(str, Enum):
    """Types of events that can affect contextual state."""

    USER_INPUT = "user_input"
    INTENT_DETECTED = "intent_detected"

    ENTITY_MENTIONED = "entity_mentioned"
    ENTITY_RESOLVED = "entity_resolved"
    ENTITY_REJECTED = "entity_rejected"

    REFERENCE_CREATED = "reference_created"
    REFERENCE_RESOLVED = "reference_resolved"
    REFERENCE_AMBIGUOUS = "reference_ambiguous"

    GOAL_CREATED = "goal_created"
    GOAL_UPDATED = "goal_updated"
    GOAL_COMPLETED = "goal_completed"
    GOAL_CANCELLED = "goal_cancelled"

    LOCATION_CHANGED = "location_changed"
    DESTINATION_SELECTED = "destination_selected"
    DESTINATION_CHANGED = "destination_changed"

    USER_CORRECTION = "user_correction"
    USER_CONFIRMATION = "user_confirmation"
    USER_REJECTION = "user_rejection"

    SYSTEM_RESPONSE = "system_response"
    SYSTEM_ACTION = "system_action"

    CONTEXT_UPDATED = "context_updated"
    CONTEXT_EXPIRED = "context_expired"

    UNKNOWN = "unknown"


class EventImportance(str, Enum):
    """Importance level used when deciding memory retention."""

    LOW = "low"
    NORMAL = "normal"
    HIGH = "high"
    CRITICAL = "critical"


@dataclass(frozen=True, slots=True)
class ContextEvent:
    """
    Immutable event stored by the Context Understanding subsystem.

    An event captures something that happened at a particular point in
    the interaction or environment.

    Attributes:
        event_type:
            Category of the event.

        timestamp:
            Time at which the event occurred.

        payload:
            Structured event information.

        session_id:
            Session to which this event belongs.

        turn_id:
            Conversation turn associated with the event, if applicable.

        event_id:
            Unique identifier for this event.

        importance:
            How important this event is for contextual memory.

        source:
            Module or subsystem that generated the event.

        related_entity_ids:
            Entities associated with this event.

        related_event_ids:
            Earlier events that this event depends upon.

        metadata:
            Additional diagnostic/provenance information.
    """

    event_type: EventType
    timestamp: datetime
    payload: Mapping[str, Any]

    session_id: UUID

    turn_id: UUID | None = None

    event_id: UUID = field(default_factory=uuid4)

    importance: EventImportance = EventImportance.NORMAL

    source: str = "unknown"

    related_entity_ids: tuple[UUID, ...] = field(default_factory=tuple)

    related_event_ids: tuple[UUID, ...] = field(default_factory=tuple)

    metadata: Mapping[str, Any] = field(default_factory=dict)

    def __post_init__(self) -> None:
        """Validate event data."""

        if self.timestamp.tzinfo is None:
            raise ValueError("Event timestamp must be timezone-aware.")

        if not isinstance(self.payload, Mapping):
            raise TypeError("Event payload must be a mapping.")

        object.__setattr__(
            self,
            "related_entity_ids",
            tuple(self.related_entity_ids),
        )

        object.__setattr__(
            self,
            "related_event_ids",
            tuple(self.related_event_ids),
        )

    @property
    def is_high_priority(self) -> bool:
        """Return whether the event should receive priority in memory."""

        return self.importance in {
            EventImportance.HIGH,
            EventImportance.CRITICAL,
        }

    def references_entity(self, entity_id: UUID) -> bool:
        """Return whether this event is associated with an entity."""

        return entity_id in self.related_entity_ids

    def references_event(self, event_id: UUID) -> bool:
        """Return whether this event depends on another event."""

        return event_id in self.related_event_ids

    @classmethod
    def create(
        cls,
        *,
        event_type: EventType,
        session_id: UUID,
        payload: Mapping[str, Any] | None = None,
        turn_id: UUID | None = None,
        importance: EventImportance = EventImportance.NORMAL,
        source: str = "unknown",
        related_entity_ids: tuple[UUID, ...] = (),
        related_event_ids: tuple[UUID, ...] = (),
        metadata: Mapping[str, Any] | None = None,
    ) -> ContextEvent:
        """
        Convenience factory for creating a timestamped event.
        """

        return cls(
            event_type=event_type,
            timestamp=datetime.now(timezone.utc),
            payload=dict(payload or {}),
            session_id=session_id,
            turn_id=turn_id,
            importance=importance,
            source=source,
            related_entity_ids=related_entity_ids,
            related_event_ids=related_event_ids,
            metadata=dict(metadata or {}),
        )