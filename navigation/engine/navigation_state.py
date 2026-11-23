"""
navigation_state.py

Defines the lifecycle states of a navigation session.
"""

from __future__ import annotations

from enum import Enum


class NavigationState(str, Enum):
    """
    Navigation session states.
    """

    # No active navigation session.
    IDLE = "idle"

    # Computing a route.
    PLANNING = "planning"

    # Following a planned route.
    NAVIGATING = "navigating"

    # Computing a replacement route.
    REROUTING = "rerouting"

    # Destination reached.
    ARRIVED = "arrived"

    # Navigation cancelled by the user.
    CANCELLED = "cancelled"

    # Navigation failed due to an unrecoverable error.
    ERROR = "error"

    @property
    def active(self) -> bool:
        """
        Returns True if navigation is currently active.
        """

        return self in {
            NavigationState.PLANNING,
            NavigationState.NAVIGATING,
            NavigationState.REROUTING,
        }

    @property
    def finished(self) -> bool:
        """
        Returns True if the navigation session has ended.
        """

        return self in {
            NavigationState.ARRIVED,
            NavigationState.CANCELLED,
            NavigationState.ERROR,
        }

    @property
    def can_reroute(self) -> bool:
        """
        Returns True if rerouting is currently allowed.
        """

        return self == NavigationState.NAVIGATING