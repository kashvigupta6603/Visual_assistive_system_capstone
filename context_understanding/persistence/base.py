"""
Persistence interfaces for the Context Understanding Module.

This module defines the persistence contract without tying the system
to a particular database or storage technology.

Concrete implementations can later provide:
    - in-memory persistence
    - SQLite
    - PostgreSQL
    - another production database
"""

from __future__ import annotations

from abc import ABC, abstractmethod
from datetime import datetime
from uuid import UUID

from ..models.context import ContextState
from ..models.event import ContextEvent


class ContextPersistence(ABC):
    """
    Abstract persistence interface for contextual state.

    Implementations must be:
        - session-aware
        - deterministic
        - safe to call repeatedly
        - independent of ContextManager internals
    """

    @abstractmethod
    def save_context(
        self,
        context: ContextState,
    ) -> None:
        """
        Persist the current context state.
        """
        raise NotImplementedError

    @abstractmethod
    def load_context(
        self,
        session_id: UUID,
    ) -> ContextState | None:
        """
        Load the latest context for a session.
        """
        raise NotImplementedError

    @abstractmethod
    def delete_context(
        self,
        session_id: UUID,
    ) -> bool:
        """
        Delete persisted context for a session.

        Returns:
            True if something was deleted.
            False if no persisted state existed.
        """
        raise NotImplementedError

    @abstractmethod
    def save_event(
        self,
        event: ContextEvent,
    ) -> None:
        """
        Persist one contextual event.
        """
        raise NotImplementedError

    @abstractmethod
    def save_events(
        self,
        events: tuple[ContextEvent, ...],
    ) -> None:
        """
        Persist multiple contextual events.
        """
        raise NotImplementedError

    @abstractmethod
    def get_event(
        self,
        event_id: UUID,
    ) -> ContextEvent | None:
        """
        Retrieve an event by ID.
        """
        raise NotImplementedError

    @abstractmethod
    def get_events(
        self,
        session_id: UUID,
        *,
        limit: int | None = None,
    ) -> tuple[ContextEvent, ...]:
        """
        Retrieve events belonging to a session.

        Events should be returned newest-first.
        """
        raise NotImplementedError

    @abstractmethod
    def get_events_since(
        self,
        session_id: UUID,
        timestamp: datetime,
    ) -> tuple[ContextEvent, ...]:
        """
        Retrieve events occurring at or after a timestamp.
        """
        raise NotImplementedError

    @abstractmethod
    def delete_session(
        self,
        session_id: UUID,
    ) -> bool:
        """
        Delete all persisted data associated with a session.
        """
        raise NotImplementedError

    @abstractmethod
    def health_check(self) -> bool:
        """
        Check whether the persistence backend is operational.

        Returns:
            True when the backend is available.
            False otherwise.
        """
        raise NotImplementedError