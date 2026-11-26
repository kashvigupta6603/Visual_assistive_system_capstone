"""
Context manager for the Context Understanding Module.

Coordinates contextual state, working memory, and episodic memory.

The manager is responsible for context lifecycle and memory coordination.
Semantic interpretation and contextual resolution remain separate concerns.
"""

from __future__ import annotations

from datetime import datetime, timezone
from threading import RLock
from uuid import UUID, uuid4

from ..config.settings import (
    ContextSettings,
    DEFAULT_CONTEXT_SETTINGS,
)
from ..memory.episodic_memory import EpisodicMemory
from ..memory.working_memory import WorkingMemory
from ..models.context import (
    ContextState,
    ContextStatus,
    ResolutionStatus,
)
from ..models.entity import Entity
from ..models.event import ContextEvent
from ..models.reference import Reference
from ..persistence.base import ContextPersistence

class ContextManager:
    """
    Coordinates the complete lifecycle of contextual state.

    Responsibilities:
        - Create and manage a session.
        - Maintain ContextState.
        - Coordinate working memory.
        - Coordinate episodic memory.
        - Add entities and references.
        - Record contextual events.
        - Track activity.
        - Manage stale/expired context.

    The manager does NOT:
        - infer user intent
        - resolve entities
        - resolve coreferences
        - perform semantic similarity
        - perform navigation
        - perform safety reasoning
    """

    def __init__(
        self,
        session_id: UUID | None = None,
        *,
        settings: ContextSettings | None = None,
        persistence: ContextPersistence | None = None,
    ) -> None:
        self._session_id = session_id or uuid4()

        self._settings = (
            settings or DEFAULT_CONTEXT_SETTINGS
        )

        self._working_memory = WorkingMemory(
            self._session_id,
            max_events=(
                self._settings
                .memory
                .max_working_events
            ),
            event_ttl=(
                self._settings
                .memory
                .working_event_ttl
            ),
        )

        self._episodic_memory = EpisodicMemory(
            self._session_id,
            max_events=(
                self._settings
                .memory
                .max_episodic_events
            ),
            persistence=persistence,
        )

        self._lock = RLock()

        self._last_activity = (
            datetime.now(timezone.utc)
        )

    @property
    def session_id(self) -> UUID:
        """Return the current session ID."""

        return self._session_id

    @property
    def settings(self) -> ContextSettings:
        """Return the configuration used by this manager."""

        return self._settings

    @property
    def context(self) -> ContextState:
        """Return the current immutable context state."""

        return self._working_memory.context

    @property
    def working_memory(self) -> WorkingMemory:
        """
        Return working memory.

        Higher-level components should generally prefer ContextManager
        methods rather than modifying memory directly.
        """

        return self._working_memory

    @property
    def episodic_memory(self) -> EpisodicMemory:
        """
        Return episodic memory.

        Higher-level components should generally prefer ContextManager
        methods rather than modifying memory directly.
        """

        return self._episodic_memory

    @property
    def last_activity(self) -> datetime:
        """Return the most recent activity timestamp."""

        with self._lock:
            return self._last_activity

    def record_event(
        self,
        event: ContextEvent,
        *,
        episodic: bool = True,
    ) -> ContextState:
        """
        Record an event in working memory.

        Args:
            event:
                Event to record.

            episodic:
                Whether the event should also be stored in episodic
                memory.
        """

        self._validate_session(
            event.session_id
        )

        with self._lock:
            self._working_memory.append_event(
                event
            )

            if episodic:
                self._episodic_memory.store(
                    event
                )

            self._touch()

            return self._working_memory.context

    def record_events(
        self,
        events: tuple[ContextEvent, ...],
        *,
        episodic: bool = True,
    ) -> ContextState:
        """Record multiple events."""

        if not events:
            return self._working_memory.context
        
        for event in events:
            self._validate_session(
                event.session_id
            )

        with self._lock:
            new_events = tuple(
                event
                for event in events
                if self._episodic_memory.get(
                    event.event_id
                )
                is None
            )

            if not new_events:
                return self._working_memory.context

            self._working_memory.append_events(
                new_events
            )
        
            if episodic:
                self._episodic_memory.store_many(
                    new_events
                )

            self._touch()

            return self._working_memory.context

    def add_entity(
        self,
        entity: Entity,
    ) -> ContextState:
        """Add or replace an entity in the active context."""

        with self._lock:
            context = (
                self._working_memory
                .context
                .add_entity(entity)
            )

            self._working_memory.update_context(
                context
            )

            self._touch()

            return context

    def add_reference(
        self,
        reference: Reference,
    ) -> ContextState:
        """Add or replace a reference in the active context."""

        with self._lock:
            context = (
                self._working_memory
                .context
                .add_reference(reference)
            )

            self._working_memory.update_context(
                context
            )

            self._touch()

            return context

    def set_goal(
        self,
        goal,
    ) -> ContextState:
        """Set or clear the active user goal."""

        with self._lock:
            context = (
                self._working_memory
                .context
                .set_goal(goal)
            )

            self._working_memory.update_context(
                context
            )

            self._touch()

            return context

    def set_current_location(
        self,
        entity_id: UUID | None,
    ) -> ContextState:
        """
        Update current location.

        The previous current location is automatically retained.
        """

        with self._lock:
            context = (
                self._working_memory
                .context
                .set_current_location(entity_id)
            )

            self._working_memory.update_context(
                context
            )

            self._touch()

            return context

    def set_active_entity(
        self,
        entity_id: UUID | None,
    ) -> ContextState:
        """Set the currently active contextual entity."""

        with self._lock:
            context = (
                self._working_memory
                .context
                .set_active_entity(entity_id)
            )

            self._working_memory.update_context(
                context
            )

            self._touch()

            return context

    def update_resolution(
        self,
        status: ResolutionStatus,
        confidence: float,
    ) -> ContextState:
        """Update the global contextual resolution state."""

        with self._lock:
            context = (
                self._working_memory
                .context
                .update_resolution(
                    status,
                    confidence,
                )
            )

            self._working_memory.update_context(
                context
            )

            self._touch()

            return context

    def next_turn(self) -> ContextState:
        """Advance the conversation turn."""

        with self._lock:
            context = (
                self._working_memory
                .context
                .increment_turn()
            )

            self._working_memory.update_context(
                context
            )

            self._touch()

            return context

    def get_recent_events(
        self,
        limit: int | None = None,
    ) -> tuple[ContextEvent, ...]:
        """
        Return recent events.

        If no limit is supplied, the configured retrieval limit is used.
        """

        if limit is None:
            limit = (
                self._settings
                .retrieval
                .result_limit
            )

        return (
            self._working_memory
            .get_recent_events(limit)
        )

    def get_entity(
        self,
        entity_id: UUID,
    ) -> Entity | None:
        """Retrieve an entity from active context."""

        return (
            self._working_memory
            .context
            .get_entity(entity_id)
        )

    def get_reference(
        self,
        reference_id: UUID,
    ) -> Reference | None:
        """Retrieve a reference from active context."""

        return (
            self._working_memory
            .context
            .get_reference(reference_id)
        )

    def get_entity_history(
        self,
        entity_id: UUID,
    ) -> tuple[ContextEvent, ...]:
        """Retrieve episodic history associated with an entity."""

        return (
            self._episodic_memory
            .get_by_entity(entity_id)
        )

    def get_snapshot(self):
        """
        Return immutable snapshots of both memory layers.
        """

        with self._lock:
            return (
                self._working_memory.snapshot(),
                self._episodic_memory.snapshot(),
            )

    def refresh(self) -> ContextStatus:
        """
        Evaluate context lifecycle using configured inactivity limits.

        Returns:
            Current context status.
        """

        now = datetime.now(timezone.utc)

        with self._lock:
            inactivity = (
                now - self._last_activity
            )

            lifecycle = self._settings.lifecycle

            current_context = (
                self._working_memory.context
            )

            if inactivity >= lifecycle.expire_after:
                context = (
                    current_context
                    .mark_expired()
                )

            elif inactivity >= lifecycle.stale_after:
                context = (
                    current_context
                    .mark_stale()
                )

            else:
                context = current_context

            self._working_memory.update_context(
                context
            )

            self._working_memory.expire_old_events()

            return context.status

    def clear_working_memory(self) -> None:
        """
        Clear short-term memory while preserving episodic memory.
        """

        with self._lock:
            self._working_memory.clear()
            self._touch()

    def clear_session(self) -> None:
        """
        Clear all in-process memory for the current session.
        """

        with self._lock:
            self._working_memory.clear()
            self._episodic_memory.clear()

            self._touch()

    def _touch(self) -> None:
        """Update activity timestamp."""

        self._last_activity = (
            datetime.now(timezone.utc)
        )

    def _validate_session(
        self,
        session_id: UUID,
    ) -> None:
        """Ensure an object belongs to this manager's session."""

        if session_id != self._session_id:
            raise ValueError(
                "Object session_id does not match "
                "ContextManager session."
            )