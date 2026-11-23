"""
guidance_engine.py

Runtime guidance engine for indoor navigation.

The GuidanceEngine manages the current navigation session,
tracks progress through the generated instructions,
and provides the next instruction when requested.
"""

from __future__ import annotations

from navigation.models import Graph
from navigation.models import Instruction
from navigation.models import Route

from navigation.guidance.instruction_generator import (
    InstructionGenerator,
)


class GuidanceEngine:
    """
    Runtime navigation guidance engine.
    """

    def __init__(self) -> None:

        self._graph: Graph | None = None

        self._route: Route | None = None

        self._instructions: list[Instruction] = []

        self._current_index: int = 0

    # ---------------------------------------------------------

    def load_route(
        self,
        graph: Graph,
        route: Route,
    ) -> None:
        """
        Load a new navigation route.
        """

        self._graph = graph

        self._route = route

        self._instructions = InstructionGenerator.generate(
            graph,
            route,
        )

        self._current_index = 0

    # ---------------------------------------------------------

    @property
    def route(self) -> Route | None:
        """
        Current active route.
        """

        return self._route

    # ---------------------------------------------------------

    @property
    def current_instruction(self) -> Instruction | None:
        """
        Return the current navigation instruction.
        """

        if not self._instructions:
            return None

        if self._current_index >= len(self._instructions):
            return None

        return self._instructions[self._current_index]

    # ---------------------------------------------------------
    @property
    def target_node(self):
        """
        Returns the node that the current instruction
        is guiding the user towards.
        """

        instruction = self.current_instruction

        if instruction is None:
            return None

        return instruction.next_node
    
    @property
    def current_index(self) -> int:
       """
       Current instruction index.
       """

       return self._current_index
    # ---------------------------------------------------------

    def next_instruction(self) -> Instruction | None:
        """
        Advance to the next instruction.

        Returns
        -------
        Instruction | None
        """

        if self.finished():
            return None

        self._instructions[self._current_index].completed = True

        self._current_index += 1

        return self.current_instruction
    
    def advance_to_route_index(
        self,
        route_index: int,
    ) -> Instruction | None:
        """
        Synchronize the active instruction with the user's position.

        Instruction ``i`` is the guidance given while standing at route
        node ``i`` (walk to node ``i + 1``; the last instruction is the
        arrival message).  So when the user is at route node ``k`` the
        active instruction is ``k``.  Seeking (rather than only moving
        forward) also handles a user who steps back to an earlier node.

        Parameters
        ----------
        route_index
            Index of the user's current node within the route.
        """

        if not self._instructions:
            return None

        target = max(0, min(route_index, len(self._instructions) - 1))

        for index, instruction in enumerate(self._instructions):
            instruction.completed = index < target

        self._current_index = target

        return self.current_instruction

    # ---------------------------------------------------------

    def repeat_instruction(self) -> Instruction | None:
        """
        Repeat the current instruction.
        """

        return self.current_instruction

    # ---------------------------------------------------------

    def remaining_instructions(self) -> list[Instruction]:
        """
        Return remaining navigation instructions.
        """

        if self.finished():
            return []

        return self._instructions[self._current_index :]

    # ---------------------------------------------------------

    def progress(self) -> float:
        """
  m     Return navigation progress as a percentage
        of the route completed.
        """

        if (
            self.current_instruction is None
            or self._route is None
        ):
            return 0.0

        total_nodes = len(self._route.nodes)

        if total_nodes <= 1:
            return 100.0

        return (
            self.current_instruction.route_index
            / (total_nodes - 1)
        ) * 100.0

    # ---------------------------------------------------------

    def finished(self) -> bool:
        """
        Check whether navigation has completed.
        """

        return self._current_index >= len(
            self._instructions
        )

    # ---------------------------------------------------------

    def reset(self) -> None:
        """
        Reset the navigation session.
        """

        self._graph = None

        self._route = None

        self._instructions.clear()

        self._current_index = 0

    # ---------------------------------------------------------

    def reroute(
        self,
        graph: Graph,
        route: Route,
    ) -> None:
        """
        Replace the current route.

        This is used when the planner computes
        a new route because the user deviated
        from the planned path.
        """

        self.load_route(
            graph,
            route,
        )

    # ---------------------------------------------------------

    def has_route(self) -> bool:
        """
        Check whether a route is currently loaded.
        """

        return self._route is not None