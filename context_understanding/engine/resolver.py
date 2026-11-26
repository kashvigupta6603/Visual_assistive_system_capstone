"""
Context resolution engine.

Resolves contextual references against entities already present in the
current context.

The resolver does not use hard-coded synonym dictionaries. It combines
multiple contextual signals and explicitly reports ambiguity when the
evidence is insufficient.
"""

from __future__ import annotations

from dataclasses import dataclass
from datetime import datetime, timezone
from enum import Enum
from typing import Iterable

from ..config.settings import (
    ContextSettings,
    DEFAULT_CONTEXT_SETTINGS,
)
from ..models.context import ContextState
from ..models.entity import Entity, EntityType
from ..models.reference import (
    Reference,
    ReferenceType,
)


class ResolutionDecision(str, Enum):
    """Outcome of a resolution attempt."""

    RESOLVED = "resolved"
    AMBIGUOUS = "ambiguous"
    UNRESOLVED = "unresolved"


@dataclass(frozen=True, slots=True)
class ResolutionCandidate:
    """Entity candidate considered during resolution."""

    entity: Entity
    score: float

    lexical_score: float
    recency_score: float
    type_score: float
    active_entity_score: float
    historical_score: float


@dataclass(frozen=True, slots=True)
class ResolutionResult:
    """Complete result of a reference-resolution operation."""

    reference: Reference

    decision: ResolutionDecision

    resolved_entity: Entity | None

    candidates: tuple[ResolutionCandidate, ...]

    confidence: float

    reason: str

    @property
    def is_resolved(self) -> bool:
        """Return True only when a unique resolution was found."""

        return (
            self.decision
            == ResolutionDecision.RESOLVED
        )


class ContextResolver:
    """
    Resolves contextual references against known entities.

    Resolution signals:

        - lexical compatibility
        - recency
        - entity-type compatibility
        - currently active entity
        - contextual history

    Resolution is deliberately conservative.

    If evidence is insufficient, the resolver returns AMBIGUOUS or
    UNRESOLVED instead of guessing.
    """

    def __init__(
        self,
        *,
        settings: ContextSettings | None = None,
    ) -> None:
        self._settings = (
            settings or DEFAULT_CONTEXT_SETTINGS
        )

    @property
    def settings(self) -> ContextSettings:
        """Return the active resolver configuration."""

        return self._settings

    def resolve(
        self,
        reference: Reference,
        context: ContextState,
    ) -> ResolutionResult:
        """
        Resolve a single contextual reference.
        """

        candidates = self._generate_candidates(
            reference,
            context,
        )

        ranked = tuple(
            sorted(
                candidates,
                key=lambda candidate: candidate.score,
                reverse=True,
            )
        )

        if not ranked:
            return ResolutionResult(
                reference=reference,
                decision=ResolutionDecision.UNRESOLVED,
                resolved_entity=None,
                candidates=(),
                confidence=0.0,
                reason=(
                    "No compatible contextual entities "
                    "were found."
                ),
            )

        best = ranked[0]

        resolution_settings = (
            self._settings.resolution
        )

        if (
            best.score
            < resolution_settings.minimum_resolution_score
        ):
            return ResolutionResult(
                reference=reference,
                decision=ResolutionDecision.UNRESOLVED,
                resolved_entity=None,
                candidates=ranked,
                confidence=best.score,
                reason=(
                    "Best candidate did not reach the "
                    "minimum resolution threshold."
                ),
            )

        if len(ranked) > 1:
            second = ranked[1]

            score_difference = (
                best.score - second.score
            )

            if (
                score_difference
                < resolution_settings.ambiguity_margin
            ):
                return ResolutionResult(
                    reference=reference,
                    decision=ResolutionDecision.AMBIGUOUS,
                    resolved_entity=None,
                    candidates=ranked,
                    confidence=best.score,
                    reason=(
                        "Top candidates are too close in "
                        "score to safely select one."
                    ),
                )

        resolved_reference = reference.resolve(
            entity_id=best.entity.id,
            confidence=best.score,
        )

        return ResolutionResult(
            reference=resolved_reference,
            decision=ResolutionDecision.RESOLVED,
            resolved_entity=best.entity,
            candidates=ranked,
            confidence=best.score,
            reason=(
                "Best candidate exceeded the resolution "
                "threshold with sufficient score separation."
            ),
        )

    def resolve_many(
        self,
        references: Iterable[Reference],
        context: ContextState,
    ) -> tuple[ResolutionResult, ...]:
        """Resolve multiple references independently."""

        return tuple(
            self.resolve(
                reference,
                context,
            )
            for reference in references
        )

    def _generate_candidates(
        self,
        reference: Reference,
        context: ContextState,
    ) -> list[ResolutionCandidate]:
        """Generate and score candidate entities."""

        candidates: list[ResolutionCandidate] = []

        deictic_texts = {
            "that",
            "it",
            "this",
            "there",
            "this place",
            "that place",
        }

        normalized_reference = (
            reference.text.strip().casefold()
        )

        is_deictic = (
            reference.reference_type
            == ReferenceType.DEIXIS
            and normalized_reference
            in deictic_texts
        )

        for entity in context.entities:

            lexical_score = (
                self._lexical_score(
                    reference.text,
                    entity,
                )
            )

            recency_score = (
                self._recency_score(entity)
            )

            type_score = (
                self._type_compatibility(
                    reference,
                    entity,
                )
            )

            active_score = (
                self._active_entity_score(
                    entity,
                    context,
                )
            )

            historical_score = (
                self._historical_score(
                    entity,
                    context,
                )
            )

            # For deictic references, the active navigation
            # goal's target is the strongest contextual candidate.
            deictic_score = 0.0

            if (
                is_deictic
                and context.active_goal is not None
                and context.active_goal.target_entity_id
                == entity.id
            ):
                deictic_score = 1.0

            contextual_active_score = max(
                active_score,
                deictic_score,
            )

            if lexical_score >= 1.0:
                score = 1.0

            elif deictic_score >= 1.0:
                # A deictic reference explicitly points to
                # the active contextual target.
                score = 1.0

            else:
                score = self._weighted_score(
                    lexical_score=lexical_score,
                    recency_score=recency_score,
                    type_score=type_score,
                    active_entity_score=(
                        contextual_active_score
                    ),
                    historical_score=historical_score,
                )

            if (
                score
                >= self._settings
                .resolution
                .minimum_candidate_score
            ):
                candidates.append(
                    ResolutionCandidate(
                        entity=entity,
                        score=score,
                        lexical_score=lexical_score,
                        recency_score=recency_score,
                        type_score=type_score,
                        active_entity_score=(
                            contextual_active_score
                        ),
                        historical_score=historical_score,
                    )
                )

        return candidates

    def _weighted_score(
        self,
        *,
        lexical_score: float,
        recency_score: float,
        type_score: float,
        active_entity_score: float,
        historical_score: float,
    ) -> float:
        """Calculate normalized candidate score."""

        config = self._settings.resolution

        total_weight = (
            config.lexical_weight
            + config.recency_weight
            + config.type_weight
            + config.active_entity_weight
            + config.historical_weight
        )

        score = (
            lexical_score
            * config.lexical_weight
            + recency_score
            * config.recency_weight
            + type_score
            * config.type_weight
            + active_entity_score
            * config.active_entity_weight
            + historical_score
            * config.historical_weight
        )

        return max(
            0.0,
            min(
                1.0,
                score / total_weight,
            ),
        )

    @staticmethod
        
    def _lexical_score(
        reference_text: str,
        entity: Entity,
    ) -> float:
        """
        Calculate lexical compatibility.

        Exact entity names and aliases receive the maximum lexical score.
        Partial token overlap receives a proportional score.
        """

        normalized_reference = (
            reference_text.strip().casefold()
        )

        if not normalized_reference:
            return 0.0

        names = {
            entity.name.strip().casefold(),
            *(
                alias.strip().casefold()
                for alias in entity.aliases
                if alias.strip()
            ),
        }

         # Strong deterministic match.
        if normalized_reference in names:
            return 1.0

        reference_tokens = {
            token
            for token in normalized_reference.split()
            if token
        }

        if not reference_tokens:
            return 0.0

        best_overlap = 0.0

        for name in names:
            name_tokens = {
                token
                for token in name.split()
                if token
            }

            if not name_tokens:
                continue

            overlap = (
                len(
                    reference_tokens
                    & name_tokens
                )
                / len(reference_tokens)
            )

            best_overlap = max(
                best_overlap,
                overlap,
            )

        return min(
            1.0,
            best_overlap,
        )
        
        
    @staticmethod
    def _recency_score(
        entity: Entity,
    ) -> float:
        """
        Calculate time-decay based on entity recency.

        Half-life: one hour.
        """

        age_seconds = max(
            0.0,
            (
                datetime.now(timezone.utc)
                - entity.last_seen_at
            ).total_seconds(),
        )

        return 2.0 ** (
            -age_seconds / 3600.0
        )

    @staticmethod
    def _type_compatibility(
        reference: Reference,
        entity: Entity,
    ) -> float:
        """Calculate reference/entity-type compatibility."""

        if (
            reference.reference_type
            == ReferenceType.SPATIAL
        ):
            spatial_types = {
                EntityType.LOCATION,
                EntityType.ROOM,
                EntityType.LANDMARK,
                EntityType.ROUTE,
            }

            return (
                1.0
                if entity.entity_type
                in spatial_types
                else 0.0
            )

        if (
            reference.reference_type
            == ReferenceType.TEMPORAL
        ):
            return (
                1.0
                if entity.entity_type
                == EntityType.EVENT
                else 0.0
            )

        return 0.75

    @staticmethod
    def _active_entity_score(
        entity: Entity,
        context: ContextState,
    ) -> float:
        """Prefer the currently active entity."""

        if context.active_entity_id is None:
            return 0.0

        return (
            1.0
            if entity.id
            == context.active_entity_id
            else 0.0
        )

    @staticmethod
    def _historical_score(
        entity: Entity,
        context: ContextState,
    ) -> float:
        """
        Calculate contextual historical relevance.

        Repeated participation in recent events increases relevance.
        """

        if not context.events:
            return 0.0

        related_events = sum(
            1
            for event in context.events
            if event.references_entity(
                entity.id
            )
        )

        if related_events == 0:
            return 0.0

        return min(
            1.0,
            related_events / 5.0,
        )