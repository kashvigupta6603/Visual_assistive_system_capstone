"""
Public service interface for the Context Understanding Module.

This is the application-facing boundary of the module. Higher-level
components should interact with ContextUnderstandingService rather than
directly accessing memory, retrieval, resolution, or fusion internals.
"""

from __future__ import annotations

from dataclasses import dataclass
from datetime import timedelta
from typing import Iterable
from uuid import UUID

from .config.settings import (
    ContextSettings,
    DEFAULT_CONTEXT_SETTINGS,
)

from .engine.context_manager import ContextManager

from .engine.fusion import (
    ContextFusion,
    FusionResult,
)

from .engine.resolver import (
    ContextResolver,
    ResolutionDecision,
    ResolutionResult,
)

from .engine.retriever import (
    ContextRetriever,
    ContextRetrievalResult,
)

from .models.context import (
    ActiveGoal,
    ContextState,
    ContextStatus,
)

from .models.entity import Entity
from .models.event import ContextEvent
from .models.reference import Reference

from .observability.metrics import (
    ContextMetrics,
    MetricsSnapshot,
    Timer,
)

from .persistence.base import ContextPersistence

from .validation.validator import (
    ContextValidator,
    ValidationResult,
)


@dataclass(frozen=True, slots=True)
class ContextProcessingResult:
    """
    Complete result returned after contextual processing.
    """

    context: ContextState

    resolutions: tuple[
        ResolutionResult,
        ...
    ]

    fusion: FusionResult | None

    validation: ValidationResult


class ContextUnderstandingService:
    """
    Public application-facing API for Context Understanding.

    Responsibilities:

        - manage contextual sessions
        - accept contextual information
        - retrieve relevant context
        - resolve contextual references
        - fuse contextual information
        - validate resulting state
        - expose operational metrics

    This service does not perform:

        - speech recognition
        - perception
        - command understanding
        - navigation
        - safety reasoning
        - central-engine orchestration
    """

    def __init__(
        self,
        *,
        session_id: UUID | None = None,
        settings: ContextSettings | None = None,
        persistence: ContextPersistence | None = None,
        metrics: ContextMetrics | None = None,
    ) -> None:

        self._settings = (
            settings
            or DEFAULT_CONTEXT_SETTINGS
        )

        self._metrics = (
            metrics
            or ContextMetrics()
        )

        self._context_manager = ContextManager(
            session_id=session_id,
            settings=self._settings,
            persistence=persistence,
        )

        self._retriever = ContextRetriever(
            self._context_manager.working_memory,
            self._context_manager.episodic_memory,
            settings=self._settings,
        )

        self._resolver = ContextResolver(
            settings=self._settings,
        )

        self._fusion = ContextFusion(
            settings=self._settings,
        )

        self._validator = ContextValidator()

    # ------------------------------------------------------------------
    # Properties
    # ------------------------------------------------------------------

    @property
    def session_id(self) -> UUID:
        """Return the active session ID."""

        return self._context_manager.session_id

    @property
    def settings(self) -> ContextSettings:
        """Return active configuration."""

        return self._settings

    @property
    def context(self) -> ContextState:
        """Return current contextual state."""

        return self._context_manager.context

    @property
    def metrics(self) -> ContextMetrics:
        """Return the metrics collector."""

        return self._metrics

    # ------------------------------------------------------------------
    # Main processing API
    # ------------------------------------------------------------------

    def process(
        self,
        *,
        entities: Iterable[Entity] = (),
        references: Iterable[Reference] = (),
        events: Iterable[ContextEvent] = (),
        active_goal: ActiveGoal | None = None,
        current_location_entity_id: UUID | None = None,
        active_entity_id: UUID | None = None,
        resolve_references: bool = True,
        store_episodic_events: bool = True,
    ) -> ContextProcessingResult:
        """
        Process a contextual update.

        Pipeline:

            validate input
                ↓
            update context
                ↓
            resolve references
                ↓
            fuse resolutions
                ↓
            validate final state
                ↓
            record metrics
                ↓
            return result
        """

        timer = Timer()

        try:
            entity_items = tuple(entities)
            reference_items = tuple(references)
            event_items = tuple(events)

            incoming_validation = (
                self._validate_incoming(
                    entity_items,
                    reference_items,
                    event_items,
                )
            )

            incoming_validation.raise_if_invalid()

            for entity in entity_items:
                self._context_manager.add_entity(
                    entity
                )

            for reference in reference_items:
                self._context_manager.add_reference(
                    reference
                )

            if event_items:
                self._context_manager.record_events(
                    event_items,
                    episodic=store_episodic_events,
                )

            self._apply_state_updates(
                active_goal=active_goal,
                current_location_entity_id=(
                    current_location_entity_id
                ),
                active_entity_id=active_entity_id,
            )

            self._context_manager.next_turn()

            current_context = (
                self._context_manager.context
            )

            resolutions: tuple[
                ResolutionResult,
                ...
            ] = ()

            fusion_result: FusionResult | None = None

            if (
                resolve_references
                and reference_items
            ):

                resolutions = (
                    self._resolver.resolve_many(
                        reference_items,
                        current_context,
                    )
                )

                self._record_resolution_metrics(
                    resolutions
                )

                fusion_result = (
                    self._fusion
                    .fuse_resolution_results(
                        current_context,
                        resolutions,
                    )
                )

                self._context_manager \
                    .working_memory \
                    .update_context(
                        fusion_result.context
                    )

                self._context_manager.update_resolution(
                    fusion_result.resolution_status,
                    fusion_result.confidence,
                )

            final_context = (
                self._context_manager.context
            )

            validation = self._validator.validate(
                final_context
            )

            if not validation.valid:
                self._metrics.record_validation_failure()

            self._metrics.record_request(
                success=validation.valid,
                duration_seconds=timer.elapsed(),
            )

            return ContextProcessingResult(
                context=final_context,
                resolutions=resolutions,
                fusion=fusion_result,
                validation=validation,
            )

        except Exception:
            self._metrics.record_request(
                success=False,
                duration_seconds=timer.elapsed(),
            )

            raise

    # ------------------------------------------------------------------
    # Retrieval
    # ------------------------------------------------------------------

    def retrieve(
        self,
        query: str,
        *,
        limit: int | None = None,
        entity_type: str | None = None,
        entity_id: UUID | None = None,
        max_age: timedelta | None = None,
    ) -> ContextRetrievalResult:
        """
        Retrieve context relevant to a query.
        """

        timer = Timer()

        try:
            result = self._retriever.retrieve(
                query,
                limit=limit,
                entity_type=entity_type,
                entity_id=entity_id,
                max_age=max_age,
            )

            self._metrics.record_retrieval(
                duration_seconds=timer.elapsed()
            )

            return result

        except Exception:
            self._metrics.record_retrieval(
                duration_seconds=timer.elapsed()
            )

            raise

    def retrieve_for_entity(
        self,
        entity_id: UUID,
        *,
        limit: int | None = None,
    ) -> ContextRetrievalResult:
        """
        Retrieve contextual history associated with an entity.
        """

        timer = Timer()

        try:
            result = (
                self._retriever
                .retrieve_for_entity(
                    entity_id,
                    limit=limit,
                )
            )

            self._metrics.record_retrieval(
                duration_seconds=timer.elapsed()
            )

            return result

        except Exception:
            self._metrics.record_retrieval(
                duration_seconds=timer.elapsed()
            )

            raise

    def recent_context(
        self,
        *,
        limit: int | None = None,
    ) -> ContextRetrievalResult:
        """
        Retrieve the most recent contextual information.
        """

        timer = Timer()

        try:
            result = (
                self._retriever
                .recent_context(
                    event_limit=limit,
                    entity_limit=limit,
                    reference_limit=limit,
                )
            )

            self._metrics.record_retrieval(
                duration_seconds=timer.elapsed()
            )

            return result

        except Exception:
            self._metrics.record_retrieval(
                duration_seconds=timer.elapsed()
            )

            raise

    # ------------------------------------------------------------------
    # Resolution
    # ------------------------------------------------------------------

    def resolve(
        self,
        reference: Reference,
    ) -> ResolutionResult:
        """
        Resolve one contextual reference.
        """

        result = self._resolver.resolve(
            reference,
            self._context_manager.context,
        )

        self._record_resolution_metrics(
            (result,)
        )

        return result

    def resolve_many(
        self,
        references: Iterable[Reference],
    ) -> tuple[
        ResolutionResult,
        ...
    ]:
        """
        Resolve multiple contextual references.
        """

        results = self._resolver.resolve_many(
            tuple(references),
            self._context_manager.context,
        )

        self._record_resolution_metrics(
            results
        )

        return results

    # ------------------------------------------------------------------
    # Validation
    # ------------------------------------------------------------------

    def validate(self) -> ValidationResult:
        """
        Validate the current context.
        """

        result = self._validator.validate(
            self._context_manager.context
        )

        if not result.valid:
            self._metrics.record_validation_failure()

        return result

    # ------------------------------------------------------------------
    # Lifecycle
    # ------------------------------------------------------------------

    def refresh(self) -> ContextStatus:
        """
        Refresh context lifecycle state.
        """

        return self._context_manager.refresh()

    def clear_working_memory(self) -> None:
        """
        Clear short-term contextual memory.

        Episodic memory remains intact.
        """

        self._context_manager.clear_working_memory()

    def clear_session(self) -> None:
        """
        Clear all in-process contextual memory.
        """

        self._context_manager.clear_session()

    # ------------------------------------------------------------------
    # Context access
    # ------------------------------------------------------------------

    def get_recent_events(
        self,
        limit: int | None = None,
    ) -> tuple[ContextEvent, ...]:
        """Return recent contextual events."""

        return (
            self._context_manager
            .get_recent_events(limit)
        )

    def get_entity(
        self,
        entity_id: UUID,
    ) -> Entity | None:
        """Retrieve an entity by ID."""

        return (
            self._context_manager
            .get_entity(entity_id)
        )

    def get_reference(
        self,
        reference_id: UUID,
    ) -> Reference | None:
        """Retrieve a reference by ID."""

        return (
            self._context_manager
            .get_reference(reference_id)
        )

    def get_entity_history(
        self,
        entity_id: UUID,
    ) -> tuple[ContextEvent, ...]:
        """
        Retrieve episodic history for an entity.
        """

        return (
            self._context_manager
            .get_entity_history(entity_id)
        )

    # ------------------------------------------------------------------
    # Metrics
    # ------------------------------------------------------------------

    def get_metrics(self) -> MetricsSnapshot:
        """
        Return an immutable metrics snapshot.
        """

        return self._metrics.snapshot()

    def reset_metrics(self) -> None:
        """
        Reset service metrics.

        This should normally only be used during testing or controlled
        operational resets.
        """

        self._metrics.reset()

    # ------------------------------------------------------------------
    # Internal helpers
    # ------------------------------------------------------------------

    def _apply_state_updates(
        self,
        *,
        active_goal: ActiveGoal | None,
        current_location_entity_id: UUID | None,
        active_entity_id: UUID | None,
    ) -> None:
        """
        Apply optional contextual state updates.
        """

        if active_goal is not None:
            self._context_manager.set_goal(
                active_goal
            )

        if current_location_entity_id is not None:
            self._context_manager.set_current_location(
                current_location_entity_id
            )

        if active_entity_id is not None:
            self._context_manager.set_active_entity(
                active_entity_id
            )

    def _validate_incoming(
        self,
        entities: tuple[Entity, ...],
        references: tuple[Reference, ...],
        events: tuple[ContextEvent, ...],
    ) -> ValidationResult:
        """
        Validate incoming objects before they enter the context.

        This prevents malformed objects from contaminating the active
        context state.
        """

        from .validation.validator import (
            ValidationIssue,
        )

        issues: list[ValidationIssue] = []

        for entity in entities:
            result = (
                self._validator
                .validate_entity(
                    entity,
                    session_id=self.session_id,
                )
            )

            issues.extend(
                result.issues
            )

        for reference in references:
            result = (
                self._validator
                .validate_reference(
                    reference,
                    session_id=self.session_id,
                )
            )

            issues.extend(
                result.issues
            )

        for event in events:
            result = (
                self._validator
                .validate_event(
                    event,
                    session_id=self.session_id,
                )
            )

            issues.extend(
                result.issues
            )

        return ValidationResult(
            valid=not any(
                issue.severity == "error"
                for issue in issues
            ),
            issues=tuple(issues),
        )

    def _record_resolution_metrics(
        self,
        results: Iterable[ResolutionResult],
    ) -> None:
        """
        Convert resolution outcomes into aggregate metrics.
        """

        resolved = 0
        ambiguous = 0
        unresolved = 0

        for result in results:
            if (
                result.decision
                == ResolutionDecision.RESOLVED
            ):
                resolved += 1

            elif (
                result.decision
                == ResolutionDecision.AMBIGUOUS
            ):
                ambiguous += 1

            else:
                unresolved += 1

        if (
            resolved
            or ambiguous
            or unresolved
        ):
            self._metrics.record_resolution(
                resolved=resolved,
                ambiguous=ambiguous,
                unresolved=unresolved,
            )