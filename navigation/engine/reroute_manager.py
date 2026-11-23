"""
reroute_manager.py

Utilities for monitoring navigation progress and determining
whether rerouting is required.
"""

from __future__ import annotations

from navigation.models import Pose
from navigation.models import Route
from navigation.config import NavigationConfig

class RerouteManager:
    """
    Determines whether the user has deviated from
    the planned navigation route.
    """

    def __init__(
        self,
        config: NavigationConfig | None = None,
    ) -> None:
        """
        Parameters
        ----------
        config
            Navigation configuration.
        """

        self._config = config or NavigationConfig()

    # ---------------------------------------------------------

    def should_reroute(
        self,
        route: Route,
        pose: Pose,
    ) -> bool:
        """
        Determine whether rerouting is required.

        Parameters
        ----------
        route
            Current planned route.

        pose
            Current user pose.

        Returns
        -------
        bool
        """

        if not route.nodes:
            return True

        current_node = pose.node

        # User is still on the planned route
        if current_node in route.nodes:
            return False

        return True

    # ---------------------------------------------------------

    def current_route_index(
        self,
        route: Route,
        pose: Pose,
    ) -> int:
        """
        Return the index of the current node within the route.

        Returns
        -------
        int

        -1 indicates that the user is not on the route.
        """

        current = pose.node

        try:
            return route.nodes.index(current)
        except ValueError:
            return -1

    # ---------------------------------------------------------

    def next_node(
        self,
        route: Route,
        pose: Pose,
    ):
        """
        Return the next node on the route.

        Returns
        -------
        Node | None
        """

        index = self.current_route_index(
            route,
            pose,
        )

        if index == -1:
            return None

        if index + 1 >= len(route.nodes):
            return None

        return route.nodes[index + 1]

    # ---------------------------------------------------------

    def destination_reached(
        self,
        route: Route,
        pose: Pose,
    ) -> bool:
        """
        Check whether the destination has been reached.
        """

        if not route.nodes:
            return False

        return pose.node == route.nodes[-1]

    # ---------------------------------------------------------

    def remaining_nodes(
        self,
        route: Route,
        pose: Pose,
    ):
        """
        Return the remaining route nodes.
        """

        index = self.current_route_index(
            route,
            pose,
        )

        if index == -1:
            return route.nodes

        return route.nodes[index:]

    # ---------------------------------------------------------

    @property
    def max_node_deviation(self) -> int:
        """
        Maximum allowed node deviation.
        """

        return self._config.max_node_deviation