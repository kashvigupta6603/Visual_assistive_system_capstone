"""
navigation_engine.py

High-level navigation engine.

Coordinates:

- Path planning
- Localization
- Guidance
- Session management
- Automatic rerouting
"""

from __future__ import annotations

from navigation.config import NavigationConfig
from navigation.engine.navigation_state import NavigationState
from navigation.engine.reroute_manager import RerouteManager
from navigation.engine.session import NavigationSession
from navigation.engine.event_manager import NavigationEvents

from navigation.guidance import GuidanceEngine
from navigation.localization import LocalizationEngine

from navigation.models import Instruction
from navigation.models import Pose
from navigation.models import Route

from navigation.planner.base_planner import BasePlanner
from navigation.models import Graph


class NavigationEngine:
    """
    High-level indoor navigation engine.
    """

    def __init__(
        self,
        graph: Graph,
        planner: BasePlanner,
        localization: LocalizationEngine,
        config: NavigationConfig | None = None,
    ) -> None:
        self._config = config or NavigationConfig()
        self._planner = planner
        self._localization = localization

        self._guidance = GuidanceEngine()
        
        self._events = NavigationEvents()

        self._reroute = RerouteManager(
            config=self._config,
        )

        self._graph = graph

        self._session: NavigationSession | None = None

    # ---------------------------------------------------------

    @property
    def session(self) -> NavigationSession | None:
        return self._session

    # ---------------------------------------------------------
    
    @property
    def events(self) -> NavigationEvents:
        """
        Navigation event collection.
        """

        return self._events

    # ---------------------------------------------------------

    @property
    def state(self) -> NavigationState:

        if self._session is None:
            return NavigationState.IDLE

        return self._session.state

    # ---------------------------------------------------------

    def start_navigation(
        self,
        start: str,
        destination: str,
    ) -> Route:
        """
        Compute a route and start navigation.
        """

        graph = self._graph

        self._session = NavigationSession(
            destination=destination,
        )

        self._session.state = NavigationState.PLANNING

        route = self._planner.find_path(
            graph,
            start,
            destination,
        )

        self._session.route = route

        self._guidance.load_route(
            graph,
            route,
        )

        self._session.state = NavigationState.NAVIGATING
        
        # Notify listeners.
        self._events.navigation_started.emit(route)

        return route

    # ---------------------------------------------------------
    def _update_guidance(self) -> None:
        """
        Synchronize guidance with the user's
        current position on the route.
        """

        if self._session is None:
            return

        if self._session.route is None:
            return

        if self._session.pose is None:
            return

        route_index = self._reroute.current_route_index(
            self._session.route,
            self._session.pose,
        )

        if route_index == -1:
            return

        previous_instruction = (
            self._guidance.current_instruction
        )

        current_instruction = (
            self._guidance.advance_to_route_index(
                route_index
            )
        )
        if (
            previous_instruction is not current_instruction
            and current_instruction is not None
        ):
            self._events.instruction_changed.emit(
                current_instruction
            )
        # ---------------------------------------------------------
        # Check whether the destination has been reached.
        # ---------------------------------------------------------

        # ---------------------------------------------------------
        # Destination reached.
        # Emit the event only once.
        # ---------------------------------------------------------

        if (
            self._session.state != NavigationState.ARRIVED
            and self._reroute.destination_reached(
                self._session.route,
                self._session.pose,
            )
        ):
            self._session.state = NavigationState.ARRIVED

            self._events.arrived.emit(
                self._session.route
            )
    # ---------------------------------------------------------        
        
    def update_localization(
        self,
        detected_tags: list[int],
        heading: float = 0.0,
    ) -> Pose | None:
        """
        Update the current user pose.
        """

        if self._session is None:
            return None

        pose = self._localization.localize(
            detected_tags,
            heading,
        )

        if pose is None:
            return None

        self._session.pose = pose

        self._session.mark_visited(
            pose.node
        )
        self._update_guidance()

        return pose

    # ---------------------------------------------------------

    def current_instruction(
        self,
    ) -> Instruction | None:
        """
        Return the current spoken instruction.
        """

        return self._guidance.current_instruction

    # ---------------------------------------------------------

    def next_instruction(
        self,
    ) -> Instruction | None:
        """
        Advance to the next navigation instruction.
        """

        return self._guidance.next_instruction()

    # ---------------------------------------------------------

    def should_reroute(
        self,
    ) -> bool:
        """
        Check whether rerouting is required.
        """

        if self._session is None:
            return False

        if self._session.route is None:
            return False

        if self._session.pose is None:
            return False

        return self._reroute.should_reroute(
            self._session.route,
            self._session.pose,
        )

    # ---------------------------------------------------------

    def reroute(
        self,
    ) -> Route | None:
        """
        Compute a replacement route.
        """

        if not self.should_reroute():
            return None

        assert self._session is not None
        assert self._session.pose is not None
        assert self._session.route is not None

        self._session.state = NavigationState.REROUTING

        graph = self._graph

        route = self._planner.find_path(
            graph,
            self._session.pose.node.id,
            self._session.destination,
        )

        self._session.route = route

        self._session.increment_reroute()

        self._guidance.reroute(
            graph,
            route,
        )

        self._session.state = NavigationState.NAVIGATING
        
        # Notify listeners that a new route
        # has been computed.
        self._events.rerouted.emit(
            route
        )

        return route

    # ---------------------------------------------------------

    def destination_reached(
        self,
    ) -> bool:
        """
        Check whether the destination has been reached.
        """

        if self._session is None:
            return False

        if self._session.route is None:
            return False

        if self._session.pose is None:
            return False

        reached = self._reroute.destination_reached(
            self._session.route,
            self._session.pose,
        )

        return reached

    # ---------------------------------------------------------

    def stop_navigation(
        self,
        reset_localization: bool = True,
    ) -> None:
        """
        Cancel the current navigation session.

        Parameters
        ----------
        reset_localization
            Forget the tracked pose as well (default, original
            behaviour).  Pass ``False`` to keep the user's last known
            position so a new destination can be started immediately.
        """

        if self._session is not None:
            self._session.state = NavigationState.CANCELLED
            
            # Notify listeners that navigation has been cancelled
            self._events.navigation_stopped.emit()

        self._guidance.reset()

        if reset_localization:
            self._localization.reset()

    # ---------------------------------------------------------

    def reset(
        self,
    ) -> None:
        """
        Completely reset the engine.
        """

        self.stop_navigation()

        self._session = None
        
        # Notify listeners that the engine has been reset
        self._events.navigation_reset.emit()