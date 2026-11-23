"""
event_manager.py

Collection of all navigation events.
"""

from __future__ import annotations

from navigation.engine.events import Event


class NavigationEvents:
    """
    Navigation event collection.
    """

    def __init__(self) -> None:

        self.navigation_started = Event()

        self.instruction_changed = Event()

        self.rerouted = Event()

        self.arrived = Event()

        self.navigation_stopped = Event()

        self.navigation_reset = Event()