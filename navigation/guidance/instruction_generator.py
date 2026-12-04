"""
instruction_generator.py

Generates navigation instructions from a planned route.
"""

from __future__ import annotations

from navigation.models import Graph
from navigation.models import Instruction
from navigation.models import Route
from navigation.models import EdgeType
from navigation.planner.graph_utils import GraphUtils
from navigation.guidance.corridor_text import corridor_text

from navigation.guidance.direction import (
    Direction,
    DirectionCalculator,
)
from navigation.guidance.landmark_generator import LandmarkGenerator
from navigation.guidance.context_generator import ContextGenerator


class InstructionGenerator:
    """
    Generates human-readable navigation instructions.
    """

    @staticmethod
    def generate(
        graph: Graph,
        route: Route,
    ) -> list[Instruction]:

        instructions: list[Instruction] = []

        nodes = route.nodes

        if len(nodes) < 2:
            return instructions

        for index in range(len(nodes) - 1):

            current = nodes[index]
            next_node = nodes[index + 1]

            previous = None

            if index > 0:
                previous = nodes[index - 1]

            direction = DirectionCalculator.compute(
                previous,
                current,
                next_node,
            )

            distance = GraphUtils.edge_distance(
                graph,
                current.id,
                next_node.id,
            )
            
            edge = GraphUtils.get_edge(
                graph,
                current.id,
                next_node.id,
            )

            landmark = LandmarkGenerator.primary(
                next_node
            )

            context = ContextGenerator.primary(
                next_node
            )

            text = InstructionGenerator._instruction_text(
                direction,
                next_node.name,
                distance,
                edge.edge_type,
                current.floor,
                next_node.floor,
            )
            alt = corridor_text(previous, current, next_node, distance)
            if alt:
                text = alt
                
            instructions.append(

                Instruction(
                    text=text,
                    current_node=current,
                    next_node=next_node,
                    route_index=index + 1,
                    distance=distance,
                    direction=direction.value,
                    landmark=landmark,
                    context=context,
                )

            )

        destination = nodes[-1]

        instructions.append(

            Instruction(
                text=f"You have arrived at {destination.name}.",
                current_node=destination,
                next_node=destination,
                route_index=len(nodes) - 1,
                distance=0.0,
                direction=Direction.ARRIVED.value,
                landmark=LandmarkGenerator.primary(destination),
                context=ContextGenerator.primary(destination),
            )

        )

        route.instructions = instructions

        return instructions

    @staticmethod
    def _instruction_text(
        direction: Direction,
        destination: str,
        distance: float,
        edge_type: EdgeType,
        current_floor: int,
        next_floor: int,
    ) -> str:

        meters = round(distance)

        # ---------------------------------------------------------
        # Vertical movement instructions
        #
        # Only when the floor actually changes.  The maps also use the
        # "lift"/"stairs" edge type for the short same-floor walk to the
        # lift door or staircase; those must be ordinary walking
        # instructions ("Take the lift to Floor 0" while still on
        # Floor 0 would be wrong and confusing).
        # ---------------------------------------------------------

        vertical = current_floor != next_floor

        if not vertical and edge_type in (
            EdgeType.LIFT,
            EdgeType.STAIRS,
            EdgeType.ESCALATOR,
        ):
            return InstructionGenerator._walking_text(
                direction, destination, meters
            )

        if edge_type == EdgeType.LIFT:
            return (
                f"Take the lift to Floor "
                f"{next_floor}."
            )

        if edge_type == EdgeType.STAIRS:

            if next_floor > current_floor:
                return (
                    f"Go upstairs to Floor "
                    f"{next_floor}."
                )

            return (
                f"Go downstairs to Floor "
                f"{next_floor}."
            )

        if edge_type == EdgeType.ESCALATOR:
            
            if next_floor > current_floor:
                return (
                    f"Take the escalator up to "
                    f"Floor {next_floor}."
                )

            return (
                f"Take the escalator down to "
                f"Floor {next_floor}."
            )

        return InstructionGenerator._walking_text(
            direction, destination, meters
        )

    @staticmethod
    def _walking_text(
        direction: Direction,
        destination: str,
        meters: int,
    ) -> str:
        """
        Instruction for an ordinary walk along one edge.
        """

        if direction == Direction.START:
            return (
                f"Start and walk {meters} meters "
                f"towards {destination}."
            )

        if direction == Direction.STRAIGHT:
            return (
                f"Continue straight for {meters} meters "
                f"towards {destination}."
            )

        if direction == Direction.LEFT:
            return (
                f"Turn left and walk {meters} meters "
                f"towards {destination}."
            )

        if direction == Direction.RIGHT:
            return (
                f"Turn right and walk {meters} meters "
                f"towards {destination}."
            )

        if direction == Direction.SLIGHT_LEFT:
            return (
                f"Keep slightly left and continue "
                f"{meters} meters towards {destination}."
            )

        if direction == Direction.SLIGHT_RIGHT:
            return (
                f"Keep slightly right and continue "
                f"{meters} meters towards {destination}."
            )

        if direction == Direction.SHARP_LEFT:
            return (
                f"Take a sharp left and continue "
                f"{meters} meters towards {destination}."
            )

        if direction == Direction.SHARP_RIGHT:
            return (
                f"Take a sharp right and continue "
                f"{meters} meters towards {destination}."
            )

        if direction == Direction.UTURN:
            return (
                f"Make a U-turn and continue "
                f"{meters} meters towards {destination}."
            )

        return "Continue."