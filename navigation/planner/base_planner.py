"""
base_planner.py

Abstract base class for all path planners.

Responsibilities
----------------
- Input validation
- Route reconstruction
- Route creation
- Estimated walking time calculation
- Common planner interface
"""

from __future__ import annotations

from abc import ABC, abstractmethod
from typing import Dict, List
from navigation.config import NavigationConfig

from navigation.models import Graph
from navigation.models import Node
from navigation.models import Route
from navigation.planner.cost_functions import CostFunction
from navigation.planner.graph_utils import GraphUtils


class BasePlanner(ABC):
    """
    Abstract base class for all path planning algorithms.
    """
    
    def __init__(
        self,
        config: NavigationConfig | None = None,
    ) -> None:
        """
        Initialize the planner.
        """

        self._config = config or NavigationConfig()

    @abstractmethod
    def find_path(
        self,
        graph: Graph,
        start: str,
        goal: str,
    ) -> Route:
        """
        Compute the optimal path.
        """
        raise NotImplementedError

    # ------------------------------------------------------------------

    def validate(
        self,
        graph: Graph,
        start: str,
        goal: str,
    ) -> None:
        """
        Validate planner inputs.
        """

        if not self.node_exists(graph, start):
            raise ValueError(f"Unknown start node '{start}'")

        if not self.node_exists(graph, goal):
            raise ValueError(f"Unknown destination node '{goal}'")

    # ------------------------------------------------------------------

    def node_exists(
        self,
        graph: Graph,
        node: str,
    ) -> bool:
        """
        Check whether a node exists.
        """

        return node in graph.nodes

    # ------------------------------------------------------------------

    def reconstruct_path(
        self,
        previous: Dict[str, str | None],
        start: str,
        goal: str,
    ) -> List[str]:
        """
        Reconstruct the shortest path from predecessor mapping.
        """

        path: List[str] = []

        current = goal

        while current is not None:
            path.append(current)
            current = previous.get(current)

        path.reverse()

        if not path:
            raise ValueError("Empty path.")

        if path[0] != start:
            raise ValueError("No valid path found.")

        return path

    # ------------------------------------------------------------------

    def build_route(
        self,
        graph: Graph,
        node_ids: List[str],
        distance: float,
    ) -> Route:
        """
        Build a Route object from a list of node IDs.

        The planner internally works with node IDs for efficiency,
        but the resulting Route stores full Node objects.
        """

        # Convert node IDs to Node objects
        nodes: List[Node] = [
            GraphUtils.get_node(graph, node_id)
            for node_id in node_ids
        ]

        route = Route(
            nodes=nodes,
            total_distance=distance,
        )

        estimated_time = 0.0

        # Calculate walking time between consecutive nodes
        for source, destination in zip(nodes[:-1], nodes[1:]):

            for edge in GraphUtils.neighbors(graph, source.id):

                if edge.destination == destination.id:
                    estimated_time += CostFunction.walking_time(
                        edge,
                        self._config.walking_speed,
                    )
                    break

        route.estimated_time = estimated_time

        return route