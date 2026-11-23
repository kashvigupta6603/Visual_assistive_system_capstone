"""
engine

High-level indoor navigation engine.

This package coordinates all navigation subsystems:

- Path planning
- Localization
- Guidance
- Navigation session management
- Route monitoring
- Automatic rerouting

The engine itself does not implement planning,
localization or guidance algorithms.
Instead, it orchestrates those components to provide
a complete indoor navigation experience.
"""

from navigation.engine.navigation_state import NavigationState
from navigation.engine.session import NavigationSession
from navigation.engine.reroute_manager import RerouteManager
from navigation.engine.navigation_engine import NavigationEngine

__all__ = [
    "NavigationState",
    "NavigationSession",
    "RerouteManager",
    "NavigationEngine",
]