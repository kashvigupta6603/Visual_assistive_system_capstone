"""
Reference models for the Context Understanding Module.

A reference represents a contextual expression whose intended meaning
may depend on previously observed entities, events, spatial state,
temporal state, or conversation history.

Resolution is deliberately kept outside this model.
"""

from __future__ import annotations

from dataclasses import dataclass, field
from datetime import datetime, timezone
from enum import Enum
from typing import Any, Mapping
from uuid import UUID, uuid4


class ReferenceType(str, Enum):
    """Semantic category of a contextual reference."""

    COREFERENCE = "coreference"
    ANAPHORA = "anaphora"
    DEIXIS = "deixis"
    SPATIAL = "spatial"
    TEMPORAL = "temporal"
    COMPARATIVE = "comparative"
    ELLIPSIS = "ellipsis"
    UNKNOWN = "unknown"


class ReferenceStatus(str, Enum):
    """Resolution state of a reference."""

    UNRESOLVED = "unresolved"
    RESOLVED = "resolved"
    AMBIGUOUS = "ambiguous"
    CONFLICTING = "conflicting"
    EXPIRED = "expired"


@dataclass(frozen=True, slots=True)
class Reference:
    """
    Immutable representation of a contextual reference.

    Attributes:
        text:
            Original expression extracted from the user's input.

        reference_type:
            Semantic category of the reference.

        confidence:
            Confidence that the expression has been correctly classified
            as a contextual reference.

        resolved_entity_id:
            ID of the entity selected by the resolver, if resolution
            has already occurred.

        resolution_confidence:
            Confidence that the selected entity is the intended target.

        candidate_entity_ids:
            Candidate entities considered during resolution.

        status:
            Current resolution status.

        source_turn_id:
            Conversation turn in which the reference appeared.

        created_at:
            Time at which the reference was created.

        metadata:
            Additional diagnostic or domain-specific information.
    """

    text: str
    reference_type: ReferenceType

    id: UUID = field(default_factory=uuid4)

    confidence: float = 1.0

    resolved_entity_id: UUID | None = None
    resolution_confidence: float | None = None

    candidate_entity_ids: tuple[UUID, ...] = field(default_factory=tuple)

    status: ReferenceStatus = ReferenceStatus.UNRESOLVED

    source_turn_id: UUID | None = None

    created_at: datetime = field(
        default_factory=lambda: datetime.now(timezone.utc)
    )

    metadata: Mapping[str, Any] = field(default_factory=dict)

    def __post_init__(self) -> None:
        """Validate reference state."""

        if not self.text or not self.text.strip():
            raise ValueError("Reference text cannot be empty.")

        if not 0.0 <= self.confidence <= 1.0:
            raise ValueError(
                "Reference confidence must be between 0.0 and 1.0."
            )

        if self.resolution_confidence is not None:
            if not 0.0 <= self.resolution_confidence <= 1.0:
                raise ValueError(
                    "Resolution confidence must be between 0.0 and 1.0."
                )

        if self.created_at.tzinfo is None:
            raise ValueError("created_at must be timezone-aware.")

        if self.status == ReferenceStatus.RESOLVED:
            if self.resolved_entity_id is None:
                raise ValueError(
                    "A resolved reference must contain "
                    "resolved_entity_id."
                )

            if self.resolution_confidence is None:
                raise ValueError(
                    "A resolved reference must contain "
                    "resolution_confidence."
                )

        if self.status != ReferenceStatus.RESOLVED:
            if self.resolved_entity_id is not None:
                raise ValueError(
                    "Only resolved references may contain "
                    "resolved_entity_id."
                )

        object.__setattr__(
            self,
            "candidate_entity_ids",
            tuple(self.candidate_entity_ids),
        )

    @property
    def is_resolved(self) -> bool:
        """Return True when the reference has been successfully resolved."""

        return self.status == ReferenceStatus.RESOLVED

    @property
    def is_ambiguous(self) -> bool:
        """Return True when multiple plausible interpretations remain."""

        return self.status == ReferenceStatus.AMBIGUOUS

    def resolve(
        self,
        entity_id: UUID,
        confidence: float,
    ) -> Reference:
        """
        Return a new reference resolved to the supplied entity.

        The original reference remains unchanged because the model is
        immutable.
        """

        if not 0.0 <= confidence <= 1.0:
            raise ValueError(
                "Resolution confidence must be between 0.0 and 1.0."
            )

        return Reference(
            id=self.id,
            text=self.text,
            reference_type=self.reference_type,
            confidence=self.confidence,
            resolved_entity_id=entity_id,
            resolution_confidence=confidence,
            candidate_entity_ids=self.candidate_entity_ids,
            status=ReferenceStatus.RESOLVED,
            source_turn_id=self.source_turn_id,
            created_at=self.created_at,
            metadata=self.metadata,
        )

    def mark_ambiguous(
        self,
        candidate_entity_ids: tuple[UUID, ...],
    ) -> Reference:
        """Return a new reference marked as ambiguous."""

        return Reference(
            id=self.id,
            text=self.text,
            reference_type=self.reference_type,
            confidence=self.confidence,
            resolved_entity_id=None,
            resolution_confidence=None,
            candidate_entity_ids=candidate_entity_ids,
            status=ReferenceStatus.AMBIGUOUS,
            source_turn_id=self.source_turn_id,
            created_at=self.created_at,
            metadata=self.metadata,
        )

    def mark_conflicting(self) -> Reference:
        """Return a new reference marked as conflicting."""

        return Reference(
            id=self.id,
            text=self.text,
            reference_type=self.reference_type,
            confidence=self.confidence,
            resolved_entity_id=None,
            resolution_confidence=None,
            candidate_entity_ids=self.candidate_entity_ids,
            status=ReferenceStatus.CONFLICTING,
            source_turn_id=self.source_turn_id,
            created_at=self.created_at,
            metadata=self.metadata,
        )