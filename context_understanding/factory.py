"""
Factory functions for Context Understanding.
"""

from __future__ import annotations

from uuid import UUID

from .config.settings import (
    ContextSettings,
    DEFAULT_CONTEXT_SETTINGS,
)

from .observability.metrics import ContextMetrics

from .persistence.base import ContextPersistence

from .service import (
    ContextUnderstandingService,
)


def create_context_service(
    *,
    session_id: UUID | None = None,
    settings: ContextSettings | None = None,
    persistence: ContextPersistence | None = None,
    metrics: ContextMetrics | None = None,
) -> ContextUnderstandingService:
    """
    Create a fully configured ContextUnderstandingService.
    """

    resolved_settings = (
        settings
        if settings is not None
        else DEFAULT_CONTEXT_SETTINGS
    )

    return ContextUnderstandingService(
        session_id=session_id,
        settings=resolved_settings,
        persistence=persistence,
        metrics=metrics,
    )


def create_session(
    *,
    settings: ContextSettings | None = None,
    persistence: ContextPersistence | None = None,
    metrics: ContextMetrics | None = None,
) -> ContextUnderstandingService:
    """
    Create a new isolated Context Understanding session.
    """

    return create_context_service(
        settings=settings,
        persistence=persistence,
        metrics=metrics,
    )


def restore_session(
    session_id: UUID,
    *,
    settings: ContextSettings | None = None,
    persistence: ContextPersistence | None = None,
    metrics: ContextMetrics | None = None,
) -> ContextUnderstandingService:
    """
    Create a Context Understanding service for an existing session ID.

    Actual historical restoration depends on the injected persistence
    backend.
    """

    if not isinstance(session_id, UUID):
        raise TypeError(
            "session_id must be a UUID."
        )

    return create_context_service(
        session_id=session_id,
        settings=settings,
        persistence=persistence,
        metrics=metrics,
    )