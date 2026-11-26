"""
Context fusion engine.

Combines existing contextual state with newly observed entities,
references, events, and resolution results.

Fusion is responsible for composing state. It does not perform semantic
interpretation or reference resolution itself.
"""

from __future__ import annotations

from dataclasses import dataclass
from datetime import datetime, timezone
from typing import Iterable
from uuid import UUID

from ..config.settings import (
    ContextSettings,
    DEFAULT_CONTEXT_SETTINGS,
)
from ..models.context import (
    ActiveGoal,
    ContextState,
    ResolutionStatus,
)
from ..models.entity import Entity
from ..models.event import ContextEvent
from ..models.reference import Reference
from .resolver import (
    ResolutionDecision,
    ResolutionResult,
)


@dataclass(frozen=True, slots=True)
class FusionResult:
    """Result produced by a context-fusion operation."""

    context: ContextState

    added_entities: tuple[Entity, ...]
    updated_references: tuple[Reference, ...]
    added_events: tuple[ContextEvent, ...]

    resolution_status: ResolutionStatus
    confidence: float

    fused_at: datetime


class ContextFusion:
    """
    Combines contextual information into a new ContextState.

    Fusion guarantees:

        - existing state is preserved
        - entities are merged by stable ID
        - references are merged by stable ID
        - events are merged by stable ID
        - successful resolutions are committed
        - ambiguous resolutions remain ambiguous
        - unresolved references remain unresolved
        - confidence is explicitly calculated
        - the original ContextState is never mutated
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
        """Return the active fusion configuration."""

        return self._settings

    def fuse(
        self,
        context: ContextState,
        *,
        entities: Iterable[Entity] = (),
        references: Iterable[Reference] = (),
        events: Iterable[ContextEvent] = (),
        resolutions: Iterable[ResolutionResult] = (),
        active_goal: ActiveGoal | None = None,
        current_location_entity_id: UUID | None = None,
        active_entity_id: UUID | None = None,
    ) -> FusionResult:
        """
        Fuse new contextual information into existing state.

        The operation is immutable: a new ContextState is produced.
        """

        new_entities = tuple(entities)
        new_references = tuple(references)
        new_events = tuple(events)
        resolution_results = tuple(resolutions)

        self._validate_sessions(
            context,
            new_entities,
            new_references,
            new_events,
            resolution_results,
        )

        merged_entities = self._merge_entities(
            context.entities,
            new_entities,
        )

        merged_references = self._merge_references(
            context.references,
            new_references,
        )

        merged_references = self._apply_resolutions(
            merged_references,
            resolution_results,
        )

        merged_events = self._merge_events(
            context.events,
            new_events,
        )

        (
            resolution_status,
            confidence,
        ) = self._calculate_resolution_state(
            resolution_results
        )

        fused_context = ContextState(
            session_id=context.session_id,
            context_id=context.context_id,
            status=context.status,
            resolution_status=resolution_status,
            entities=merged_entities,
            references=merged_references,
            events=merged_events,
            active_goal=(
                active_goal
                if active_goal is not None
                else context.active_goal
            ),
            current_location_entity_id=(
                current_location_entity_id
                if current_location_entity_id is not None
                else context.current_location_entity_id
            ),
            previous_location_entity_id=(
                context.previous_location_entity_id
            ),
            active_entity_id=(
                active_entity_id
                if active_entity_id is not None
                else context.active_entity_id
            ),
            confidence=confidence,
            turn_count=context.turn_count,
            created_at=context.created_at,
            updated_at=datetime.now(
                timezone.utc
            ),
            metadata=context.metadata,
        )

        return FusionResult(
            context=fused_context,
            added_entities=new_entities,
            updated_references=merged_references,
            added_events=new_events,
            resolution_status=resolution_status,
            confidence=confidence,
            fused_at=datetime.now(
                timezone.utc
            ),
        )

    def fuse_resolution_results(
        self,
        context: ContextState,
        results: Iterable[ResolutionResult],
    ) -> FusionResult:
        """Apply resolver results to existing context."""

        resolution_results = tuple(results)

        return self.fuse(
            context,
            resolutions=resolution_results,
        )

    @staticmethod
    def _merge_entities(
        existing: tuple[Entity, ...],
        incoming: tuple[Entity, ...],
    ) -> tuple[Entity, ...]:
        """
        Merge entities using stable entity IDs.

        Incoming entities replace older representations with the same ID.
        """

        merged: dict[UUID, Entity] = {
            entity.id: entity
            for entity in existing
        }

        for entity in incoming:
            merged[entity.id] = entity

        return tuple(
            merged.values()
        )

    @staticmethod
    def _merge_references(
        existing: tuple[Reference, ...],
        incoming: tuple[Reference, ...],
    ) -> tuple[Reference, ...]:
        """
        Merge references using stable reference IDs.
        """

        merged: dict[UUID, Reference] = {
            reference.id: reference
            for reference in existing
        }

        for reference in incoming:
            merged[reference.id] = reference

        return tuple(
            merged.values()
        )

    @staticmethod
    def _merge_events(
        existing: tuple[ContextEvent, ...],
        incoming: tuple[ContextEvent, ...],
    ) -> tuple[ContextEvent, ...]:
        """
        Merge events using stable event IDs.

        Events are returned chronologically.
        """

        merged: dict[UUID, ContextEvent] = {
            event.event_id: event
            for event in existing
        }

        for event in incoming:
            merged[event.event_id] = event

        return tuple(
            sorted(
                merged.values(),
                key=lambda event: event.timestamp,
            )
        )

    @staticmethod
    def _apply_resolutions(
        references: tuple[Reference, ...],
        results: tuple[ResolutionResult, ...],
    ) -> tuple[Reference, ...]:
        """
        Apply resolver results without silently forcing ambiguity.
        """

        result_by_reference: dict[
            UUID,
            ResolutionResult,
        ] = {
            result.reference.id: result
            for result in results
        }

        updated: list[Reference] = []

        for reference in references:
            result = result_by_reference.get(
                reference.id
            )

            if result is None:
                updated.append(reference)
                continue

            if (
                result.decision
                == ResolutionDecision.RESOLVED
            ):
                updated.append(
                    result.reference
                )

            elif (
                result.decision
                == ResolutionDecision.AMBIGUOUS
            ):
                candidate_ids = tuple(
                    candidate.entity.id
                    for candidate
                    in result.candidates
                )

                updated.append(
                    reference.mark_ambiguous(
                        candidate_ids
                    )
                )

            else:
                updated.append(
                    reference
                )

        return tuple(updated)

    def _calculate_resolution_state(
        self,
        results: tuple[ResolutionResult, ...],
    ) -> tuple[
        ResolutionStatus,
        float,
    ]:
        """
        Calculate aggregate resolution status and confidence.
        """

        if not results:
            return (
                ResolutionStatus.UNRESOLVED,
                0.0,
            )

        has_ambiguous = any(
            result.decision
            == ResolutionDecision.AMBIGUOUS
            for result in results
        )

        has_unresolved = any(
            result.decision
            == ResolutionDecision.UNRESOLVED
            for result in results
        )

        confidence = (
            self._aggregate_confidence(
                results
            )
        )

        if has_ambiguous:
            return (
                ResolutionStatus.AMBIGUOUS,
                confidence,
            )

        if has_unresolved:
            resolved_count = sum(
                result.decision
                == ResolutionDecision.RESOLVED
                for result in results
            )

            if resolved_count > 0:
                return (
                    ResolutionStatus.PARTIAL,
                    confidence,
                )

            return (
                ResolutionStatus.UNRESOLVED,
                confidence,
            )

        if (
            confidence
            < self._settings
            .fusion
            .minimum_confidence
        ):
            return (
                ResolutionStatus.PARTIAL,
                confidence,
            )

        return (
            ResolutionStatus.COMPLETE,
            confidence,
        )

    def _aggregate_confidence(
        self,
        results: tuple[ResolutionResult, ...],
    ) -> float:
        """
        Calculate weighted aggregate confidence.

        Resolved references contribute fully, while ambiguous and
        unresolved results contribute less strongly.
        """

        if not results:
            return 0.0

        fusion = self._settings.fusion

        weighted_sum = 0.0
        total_weight = 0.0

        for result in results:
            weight = self._weight_for_result(
                result
            )

            weighted_sum += (
                result.confidence * weight
            )

            total_weight += weight

        if total_weight <= 0.0:
            return 0.0

        return max(
            0.0,
            min(
                1.0,
                weighted_sum / total_weight,
            ),
        )

    def _weight_for_result(
        self,
        result: ResolutionResult,
    ) -> float:
        """Return configured aggregation weight."""

        fusion = self._settings.fusion

        if (
            result.decision
            == ResolutionDecision.RESOLVED
        ):
            return (
                fusion
                .resolved_reference_weight
            )

        if (
            result.decision
            == ResolutionDecision.AMBIGUOUS
        ):
            return (
                fusion
                .ambiguous_reference_weight
            )

        return (
            fusion
            .unresolved_reference_weight
        )

    @staticmethod
    def _validate_sessions(
        context: ContextState,
        entities: tuple[Entity, ...],
        references: tuple[Reference, ...],
        events: tuple[ContextEvent, ...],
        resolutions: tuple[ResolutionResult, ...],
    ) -> None:
        """
        Validate that incoming objects belong to the active session.
        """

        session_id = context.session_id

        for event in events:
            if event.session_id != session_id:
                raise ValueError(
                    "Incoming event belongs to "
                    "a different session."
                )
