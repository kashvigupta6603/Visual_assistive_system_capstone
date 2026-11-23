"""
session.py

Represents an active navigation session.
"""

from __future__ import annotations

from dataclasses import dataclass, field

from navigation.engine.navigation_state import NavigationState
from navigation.models import Node
from navigation.models import Pose
from navigation.models import Route


@dataclass(slots=True)
class NavigationSession:
    """
    Stores the state of an active navigation session.
    """

    # ---------------------------------------------------------
    # Navigation Goal
    # ---------------------------------------------------------

    destination: str

    # ---------------------------------------------------------
    # Current Navigation Data
    # ---------------------------------------------------------

    route: Route | None = None

    pose: Pose | None = None

    # ---------------------------------------------------------
    # Session State
    # ---------------------------------------------------------

    state: NavigationState = NavigationState.IDLE

    # ---------------------------------------------------------
    # Runtime Information
    # ---------------------------------------------------------

    reroute_count: int = 0

    visited_nodes: list[Node] = field(default_factory=list)

    # ---------------------------------------------------------

    @property
    def has_route(self) -> bool:
        """
        Check whether a route exists.
        """

        return self.route is not None

    # ---------------------------------------------------------

    @property
    def is_localized(self) -> bool:
        """
        Check whether the user's pose is known.
        """

        return self.pose is not None

    # ---------------------------------------------------------

    @property
    def finished(self) -> bool:
        """
        Check whether navigation has completed.
        """

        return self.state.finished

    # ---------------------------------------------------------

    def reset(self) -> None:
        """
        Reset the session while preserving
        the destination.
        """

        self.route = None
        self.pose = None
        self.state = NavigationState.IDLE
        self.reroute_count = 0
        self.visited_nodes.clear()

    # ---------------------------------------------------------

    def mark_visited(
        self,
        node: Node,
    ) -> None:
        """
        Record a visited node.
        """

        if node not in self.visited_nodes:
            self.visited_nodes.append(node)

    # ---------------------------------------------------------

    def increment_reroute(self) -> None:
        """
        Record a reroute event.
        """

        self.reroute_count += 1