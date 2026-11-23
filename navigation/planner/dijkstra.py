"""
dijkstra.py

Dijkstra shortest path planner.
"""

from __future__ import annotations

import heapq
from typing import Dict

from navigation.models import Graph
from navigation.models import Route
from navigation.config import NavigationConfig
from navigation.planner.base_planner import BasePlanner
from navigation.planner.cost_functions import CostFunction
from navigation.planner.graph_utils import GraphUtils


class DijkstraPlanner(BasePlanner):
    """
    Dijkstra shortest path algorithm.
    """

    def __init__(
        self,
        config: NavigationConfig | None = None,
    ) -> None:

        super().__init__(config)
        
    def find_path(
        self,
        graph: Graph,
        start: str,
        goal: str,
    ) -> Route:

        self.validate(graph, start, goal)

        distances: Dict[str, float] = {
            node: float("inf")
            for node in graph.nodes
        }

        previous: Dict[str, str | None] = {
            node: None
            for node in graph.nodes
        }

        distances[start] = 0.0

        queue = [(0.0, start)]

        while queue:

            current_distance, current = heapq.heappop(queue)

            if current == goal:
                break

            if current_distance > distances[current]:
                continue

            for edge in GraphUtils.neighbors(graph, current):

                if edge.is_blocked:
                    continue

                new_distance = (
                    current_distance
                    + CostFunction.cost(edge)
                )

                if new_distance < distances[edge.destination]:

                    distances[edge.destination] = new_distance

                    previous[edge.destination] = current

                    heapq.heappush(
                        queue,
                        (
                            new_distance,
                            edge.destination,
                        ),
                    )

        if distances[goal] == float("inf"):
            raise ValueError(
                f"No path found between '{start}' and '{goal}'."
            )

        path = self.reconstruct_path(
            previous,
            start,
            goal,
        )

        return self.build_route(
            graph,
            path,
            distances[goal],
        )
