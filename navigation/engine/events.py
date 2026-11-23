"""
events.py

Simple event system for the navigation engine.
"""

from __future__ import annotations

from collections.abc import Callable
from typing import Any


class Event:
    """
    Simple event dispatcher.

    Multiple listeners may subscribe to an event.
    """

    def __init__(self) -> None:

        self._listeners: list[Callable[..., Any]] = []

    # ---------------------------------------------------------

    def subscribe(
        self,
        listener: Callable[..., Any],
    ) -> None:
        """
        Register a listener.
        """

        if listener not in self._listeners:
            self._listeners.append(listener)

    # ---------------------------------------------------------

    def unsubscribe(
        self,
        listener: Callable[..., Any],
    ) -> None:
        """
        Remove a listener.
        """

        if listener in self._listeners:
            self._listeners.remove(listener)

    # ---------------------------------------------------------

    def emit(
        self,
        *args,
        **kwargs,
    ) -> None:
        """
        Notify every listener.
        """

        for listener in self._listeners:
            listener(*args, **kwargs)