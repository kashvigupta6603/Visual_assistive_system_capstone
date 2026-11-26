"""
Entity models for the Context Understanding Module.

An entity represents a meaningful object, location, person, action target,
or other identifiable concept referenced during an interaction.

The model is intentionally domain-agnostic so that it can be used by
navigation, vision, safety, and future modules without coupling this
package to any one subsystem.
"""

from __future__ import annotations

from dataclasses import dataclass, field
from datetime import datetime, timezone
from enum import Enum
from typing import Any, Mapping
from uuid import UUID, uuid4


class EntityType(str, Enum):
    """Supported semantic categories for contextual entities."""

    PERSON = "person"
    LOCATION = "location"
    OBJECT = "object"
    ORGANIZATION = "organization"
    DEVICE = "device"
    ROOM = "room"
    LANDMARK = "landmark"
    ROUTE = "route"
    ACTION = "action"
    EVENT = "event"
    UNKNOWN = "unknown"


class EntityStatus(str, Enum):
    """Lifecycle status of an entity within contextual memory."""

    ACTIVE = "active"
    RESOLVED = "resolved"
    REJECTED = "rejected"
    EXPIRED = "expired"
    UNKNOWN = "unknown"


@dataclass(frozen=True, slots=True)
class Entity:
    """
    Immutable representation of a contextual entity.

    Attributes:
        id:
            Stable unique identifier for this entity instance.

        entity_type:
            Semantic category of the entity.

        name:
            Human-readable name or canonical representation.

        confidence:
            Confidence that the entity interpretation is correct.
            Must be between 0.0 and 1.0.

        source:
            Origin of the entity, e.g. semantic parser, vision,
            navigation map, user input, or context resolution.

        aliases:
            Alternative surface forms associated with the entity.

        attributes:
            Additional structured metadata. This allows future modules
            to attach domain-specific information without modifying this
            core model.

        status:
            Current lifecycle status.

        created_at:
            Timestamp at which the entity entered contextual memory.

        last_seen_at:
            Timestamp at which the entity was most recently observed.

        metadata:
            Non-semantic implementation metadata useful for tracing,
            provenance, and diagnostics.
    """

    entity_type: EntityType
    name: str

    id: UUID = field(default_factory=uuid4)
    confidence: float = 1.0
    source: str = "unknown"

    aliases: tuple[str, ...] = field(default_factory=tuple)
    attributes: Mapping[str, Any] = field(default_factory=dict)

    status: EntityStatus = EntityStatus.ACTIVE

    created_at: datetime = field(
        default_factory=lambda: datetime.now(timezone.utc)
    )

    last_seen_at: datetime = field(
        default_factory=lambda: datetime.now(timezone.utc)
    )

    metadata: Mapping[str, Any] = field(default_factory=dict)

    def __post_init__(self) -> None:
        """Validate the entity after construction."""

        if not self.name or not self.name.strip():
            raise ValueError("Entity name cannot be empty.")

        if not 0.0 <= self.confidence <= 1.0:
            raise ValueError(
                f"Entity confidence must be between 0.0 and 1.0, "
                f"got {self.confidence}."
            )

        if self.created_at.tzinfo is None:
            raise ValueError("created_at must be timezone-aware.")

        if self.last_seen_at.tzinfo is None:
            raise ValueError("last_seen_at must be timezone-aware.")

        normalized_aliases = tuple(
            alias.strip()
            for alias in self.aliases
            if alias and alias.strip()
        )

        object.__setattr__(self, "aliases", normalized_aliases)

    def matches_name(self, value: str) -> bool:
        """
        Check whether a value matches the canonical name or an alias.

        Matching here is intentionally exact after normalization.
        Semantic similarity belongs in the resolver layer.
        """

        if not value or not value.strip():
            return False

        normalized = value.strip().casefold()

        return (
            normalized == self.name.strip().casefold()
            or normalized in {
                alias.casefold() for alias in self.aliases
            }
        )

    def with_status(self, status: EntityStatus) -> Entity:
        """Return a new entity with an updated lifecycle status."""

        return Entity(
            id=self.id,
            entity_type=self.entity_type,
            name=self.name,
            confidence=self.confidence,
            source=self.source,
            aliases=self.aliases,
            attributes=self.attributes,
            status=status,
            created_at=self.created_at,
            last_seen_at=self.last_seen_at,
            metadata=self.metadata,
        )

    def with_confidence(self, confidence: float) -> Entity:
        """Return a new entity with an updated confidence value."""

        if not 0.0 <= confidence <= 1.0:
            raise ValueError(
                f"Entity confidence must be between 0.0 and 1.0, "
                f"got {confidence}."
            )

        return Entity(
            id=self.id,
            entity_type=self.entity_type,
            name=self.name,
            confidence=confidence,
            source=self.source,
            aliases=self.aliases,
            attributes=self.attributes,
            status=self.status,
            created_at=self.created_at,
            last_seen_at=self.last_seen_at,
            metadata=self.metadata,
        )