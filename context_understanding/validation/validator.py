"""
Validation utilities for the Context Understanding Module.

The validator checks structural and semantic consistency of contextual
state before it is accepted by the processing pipeline.

Validation is intentionally separated from business logic.
"""

from __future__ import annotations

from dataclasses import dataclass
from datetime import datetime, timezone
from uuid import UUID

from ..exceptions import ContextValidationError
from ..models.context import ContextState
from ..models.entity import Entity
from ..models.event import ContextEvent
from ..models.reference import Reference


@dataclass(frozen=True, slots=True)
class ValidationIssue:
    """
    Represents a single validation problem.
    """

    code: str
    message: str
    severity: str = "error"


@dataclass(frozen=True, slots=True)
class ValidationResult:
    """
    Result of context validation.
    """

    valid: bool
    issues: tuple[ValidationIssue, ...]

    @property
    def errors(self) -> tuple[ValidationIssue, ...]:
        """Return error-level validation issues."""

        return tuple(
            issue
            for issue in self.issues
            if issue.severity == "error"
        )

    @property
    def warnings(self) -> tuple[ValidationIssue, ...]:
        """Return warning-level validation issues."""

        return tuple(
            issue
            for issue in self.issues
            if issue.severity == "warning"
        )

    def raise_if_invalid(self) -> None:
        """
        Raise ContextValidationError if validation failed.
        """

        if not self.valid:
            messages = "; ".join(
                issue.message
                for issue in self.errors
            )

            raise ContextValidationError(messages)


class ContextValidator:
    """
    Validates ContextState and its associated objects.

    Validation categories:

        1. session consistency
        2. entity consistency
        3. reference consistency
        4. event consistency
        5. timestamp consistency
        6. active-state consistency
        7. duplicate identity detection

    The validator does not mutate the supplied objects.
    """

    def validate(
        self,
        context: ContextState,
    ) -> ValidationResult:
        """Validate an entire ContextState."""

        issues: list[ValidationIssue] = []

        issues.extend(
            self._validate_context_structure(context)
        )

        issues.extend(
            self._validate_entities(context)
        )

        issues.extend(
            self._validate_references(context)
        )

        issues.extend(
            self._validate_events(context)
        )

        issues.extend(
            self._validate_goals(context)
        )

        return ValidationResult(
            valid=not any(
                issue.severity == "error"
                for issue in issues
            ),
            issues=tuple(issues),
        )

    def validate_entity(
        self,
        entity: Entity,
        *,
        session_id: UUID | None = None,
    ) -> ValidationResult:
        """Validate a single entity."""

        issues: list[ValidationIssue] = []

        if not entity.name.strip():
            issues.append(
                ValidationIssue(
                    code="EMPTY_ENTITY_NAME",
                    message="Entity name cannot be empty.",
                )
            )

        if not 0.0 <= entity.confidence <= 1.0:
            issues.append(
                ValidationIssue(
                    code="INVALID_ENTITY_CONFIDENCE",
                    message=(
                        "Entity confidence must be "
                        "between 0.0 and 1.0."
                    ),
                )
            )

        if session_id is not None:
            entity_session = entity.metadata.get(
                "session_id"
            )

            if (
                entity_session is not None
                and str(entity_session) != str(session_id)
            ):
                issues.append(
                    ValidationIssue(
                        code="ENTITY_SESSION_MISMATCH",
                        message=(
                            "Entity metadata references a "
                            "different session."
                        ),
                    )
                )

        return ValidationResult(
            valid=not any(
                issue.severity == "error"
                for issue in issues
            ),
            issues=tuple(issues),
        )

    def validate_reference(
        self,
        reference: Reference,
        *,
        session_id: UUID | None = None,
    ) -> ValidationResult:
        """Validate a single contextual reference."""

        issues: list[ValidationIssue] = []

        if not reference.text.strip():
            issues.append(
                ValidationIssue(
                    code="EMPTY_REFERENCE_TEXT",
                    message="Reference text cannot be empty.",
                )
            )

        if not 0.0 <= reference.confidence <= 1.0:
            issues.append(
                ValidationIssue(
                    code="INVALID_REFERENCE_CONFIDENCE",
                    message=(
                        "Reference confidence must be "
                        "between 0.0 and 1.0."
                    ),
                )
            )

        if reference.resolution_confidence is not None:
            if not (
                0.0
                <= reference.resolution_confidence
                <= 1.0
            ):
                issues.append(
                    ValidationIssue(
                        code="INVALID_RESOLUTION_CONFIDENCE",
                        message=(
                            "Resolution confidence must be "
                            "between 0.0 and 1.0."
                        ),
                    )
                )

        if session_id is not None:
            reference_session = reference.metadata.get(
                "session_id"
            )

            if (
                reference_session is not None
                and str(reference_session) != str(session_id)
            ):
                issues.append(
                    ValidationIssue(
                        code="REFERENCE_SESSION_MISMATCH",
                        message=(
                            "Reference metadata references a "
                            "different session."
                        ),
                    )
                )

        return ValidationResult(
            valid=not any(
                issue.severity == "error"
                for issue in issues
            ),
            issues=tuple(issues),
        )

    def validate_event(
        self,
        event: ContextEvent,
        *,
        session_id: UUID | None = None,
    ) -> ValidationResult:
        """Validate a single contextual event."""

        issues: list[ValidationIssue] = []

        if event.timestamp.tzinfo is None:
            issues.append(
                ValidationIssue(
                    code="NAIVE_EVENT_TIMESTAMP",
                    message=(
                        "Event timestamp must be "
                        "timezone-aware."
                    ),
                )
            )

        if session_id is not None:
            if event.session_id != session_id:
                issues.append(
                    ValidationIssue(
                        code="EVENT_SESSION_MISMATCH",
                        message=(
                            "Event belongs to a different "
                            "session."
                        ),
                    )
                )

        if not isinstance(event.payload, dict) and not hasattr(
            event.payload,
            "items",
        ):
            issues.append(
                ValidationIssue(
                    code="INVALID_EVENT_PAYLOAD",
                    message=(
                        "Event payload must be a mapping."
                    ),
                )
            )

        return ValidationResult(
            valid=not any(
                issue.severity == "error"
                for issue in issues
            ),
            issues=tuple(issues),
        )

    def _validate_context_structure(
        self,
        context: ContextState,
    ) -> list[ValidationIssue]:
        """Validate basic ContextState invariants."""

        issues: list[ValidationIssue] = []

        if context.created_at.tzinfo is None:
            issues.append(
                ValidationIssue(
                    code="NAIVE_CREATED_AT",
                    message=(
                        "Context created_at must be "
                        "timezone-aware."
                    ),
                )
            )

        if context.updated_at.tzinfo is None:
            issues.append(
                ValidationIssue(
                    code="NAIVE_UPDATED_AT",
                    message=(
                        "Context updated_at must be "
                        "timezone-aware."
                    ),
                )
            )

        if context.updated_at < context.created_at:
            issues.append(
                ValidationIssue(
                    code="INVALID_CONTEXT_TIMESTAMPS",
                    message=(
                        "Context updated_at cannot be "
                        "earlier than created_at."
                    ),
                )
            )

        if not 0.0 <= context.confidence <= 1.0:
            issues.append(
                ValidationIssue(
                    code="INVALID_CONTEXT_CONFIDENCE",
                    message=(
                        "Context confidence must be "
                        "between 0.0 and 1.0."
                    ),
                )
            )

        if context.turn_count < 0:
            issues.append(
                ValidationIssue(
                    code="INVALID_TURN_COUNT",
                    message="Context turn_count cannot be negative.",
                )
            )

        return issues

    def _validate_entities(
        self,
        context: ContextState,
    ) -> list[ValidationIssue]:
        """Validate all entities within a context."""

        issues: list[ValidationIssue] = []

        entity_ids: set[UUID] = set()

        for entity in context.entities:
            if entity.id in entity_ids:
                issues.append(
                    ValidationIssue(
                        code="DUPLICATE_ENTITY_ID",
                        message=(
                            f"Duplicate entity ID detected: "
                            f"{entity.id}."
                        ),
                    )
                )

            entity_ids.add(entity.id)

            result = self.validate_entity(
                entity,
                session_id=context.session_id,
            )

            issues.extend(result.issues)

        if (
            context.active_entity_id is not None
            and context.active_entity_id not in entity_ids
        ):
            issues.append(
                ValidationIssue(
                    code="INVALID_ACTIVE_ENTITY",
                    message=(
                        "active_entity_id does not reference "
                        "an entity in the current context."
                    ),
                )
            )

        if (
            context.current_location_entity_id is not None
            and context.current_location_entity_id
            not in entity_ids
        ):
            issues.append(
                ValidationIssue(
                    code="INVALID_CURRENT_LOCATION",
                    message=(
                        "current_location_entity_id does not "
                        "reference an entity in the context."
                    ),
                )
            )

        return issues

    def _validate_references(
        self,
        context: ContextState,
    ) -> list[ValidationIssue]:
        """Validate references and their entity links."""

        issues: list[ValidationIssue] = []

        reference_ids: set[UUID] = set()

        entity_ids = {
            entity.id
            for entity in context.entities
        }

        for reference in context.references:
            if reference.id in reference_ids:
                issues.append(
                    ValidationIssue(
                        code="DUPLICATE_REFERENCE_ID",
                        message=(
                            f"Duplicate reference ID detected: "
                            f"{reference.id}."
                        ),
                    )
                )

            reference_ids.add(reference.id)

            result = self.validate_reference(
                reference,
                session_id=context.session_id,
            )

            issues.extend(result.issues)

            if (
                reference.resolved_entity_id is not None
                and reference.resolved_entity_id
                not in entity_ids
            ):
                issues.append(
                    ValidationIssue(
                        code="INVALID_REFERENCE_TARGET",
                        message=(
                            "Reference resolves to an entity "
                            "that is not present in context."
                        ),
                    )
                )

            for candidate_id in (
                reference.candidate_entity_ids
            ):
                if candidate_id not in entity_ids:
                    issues.append(
                        ValidationIssue(
                            code="INVALID_REFERENCE_CANDIDATE",
                            message=(
                                "Reference contains a candidate "
                                "entity that is not present "
                                "in context."
                            ),
                            severity="warning",
                        )
                    )

        return issues

    def _validate_events(
        self,
        context: ContextState,
    ) -> list[ValidationIssue]:
        """Validate contextual events."""

        issues: list[ValidationIssue] = []

        event_ids: set[UUID] = set()

        for event in context.events:
            if event.event_id in event_ids:
                issues.append(
                    ValidationIssue(
                        code="DUPLICATE_EVENT_ID",
                        message=(
                            f"Duplicate event ID detected: "
                            f"{event.event_id}."
                        ),
                    )
                )

            event_ids.add(event.event_id)

            result = self.validate_event(
                event,
                session_id=context.session_id,
            )

            issues.extend(result.issues)

            context_entity_ids = {
                entity.id
                for entity in context.entities
            }

            for entity_id in event.related_entity_ids:
                if entity_id not in context_entity_ids:
                    issues.append(
                        ValidationIssue(
                            code="EVENT_ENTITY_NOT_IN_CONTEXT",
                            message=(
                                "Event references an entity "
                                "that is not present in "
                                "ContextState."
                            ),
                            severity="warning",
                        )
                    )

        return issues

    def _validate_goals(
        self,
        context: ContextState,
    ) -> list[ValidationIssue]:
        """Validate active goal references."""

        issues: list[ValidationIssue] = []

        goal = context.active_goal

        if goal is None:
            return issues

        if not goal.goal_type.strip():
            issues.append(
                ValidationIssue(
                    code="EMPTY_GOAL_TYPE",
                    message="Active goal type cannot be empty.",
                )
            )

        if not goal.description.strip():
            issues.append(
                ValidationIssue(
                    code="EMPTY_GOAL_DESCRIPTION",
                    message=(
                        "Active goal description cannot be empty."
                    ),
                )
            )

        if not 0.0 <= goal.confidence <= 1.0:
            issues.append(
                ValidationIssue(
                    code="INVALID_GOAL_CONFIDENCE",
                    message=(
                        "Active goal confidence must be "
                        "between 0.0 and 1.0."
                    ),
                )
            )

        if goal.target_entity_id is not None:
            entity_ids = {
                entity.id
                for entity in context.entities
            }

            if goal.target_entity_id not in entity_ids:
                issues.append(
                    ValidationIssue(
                        code="INVALID_GOAL_TARGET",
                        message=(
                            "Active goal references an entity "
                            "that does not exist in context."
                        ),
                    )
                )

        return issues


def validate_context(
    context: ContextState,
) -> ValidationResult:
    """
    Convenience function for one-shot validation.
    """

    return ContextValidator().validate(context)