"""
astar.py

A* shortest path planner.
"""

from __future__ import annotations

import heapq
import math
from typing import Dict

from navigation.models import Graph
from navigation.models import Route
from navigation.config import NavigationConfig
from navigation.planner.base_planner import BasePlanner
from navigation.planner.cost_functions import CostFunction
from navigation.planner.graph_utils import GraphUtils


class AStarPlanner(BasePlanner):
    """
    A* shortest path planner.
    """

    def __init__(
        self,
        config: NavigationConfig | None = None,
    ) -> None:

        super().__init__(config)
        
    @staticmethod
    def heuristic(
        graph: Graph,
        node_a: str,
        node_b: str,
    ) -> float:

        a = GraphUtils.get_node(graph, node_a)
        b = GraphUtils.get_node(graph, node_b)

        return math.hypot(
            a.x - b.x,
            a.y - b.y,
        )

    def find_path(
        self,
        graph: Graph,
        start: str,
        goal: str,
    ) -> Route:

        self.validate(graph, start, goal)

        open_set = []

        heapq.heappush(
            open_set,
            (
                0,
                start,
            ),
        )

        came_from: Dict[str, str | None] = {
            start: None
        }

        g_score = {
            node: float("inf")
            for node in graph.nodes
        }

        f_score = {
            node: float("inf")
            for node in graph.nodes
        }

        g_score[start] = 0.0

        f_score[start] = self.heuristic(
            graph,
            start,
            goal,
        )

        while open_set:

            _, current = heapq.heappop(open_set)

            if current == goal:
                break

            for edge in GraphUtils.neighbors(graph, current):

                if edge.is_blocked:
                    continue

                tentative = (
                    g_score[current]
                    + CostFunction.cost(edge)
                )

                if tentative < g_score[edge.destination]:

                    came_from[edge.destination] = current

                    g_score[edge.destination] = tentative

                    f_score[edge.destination] = (
                        tentative
                        + self.heuristic(
                            graph,
                            edge.destination,
                            goal,
                        )
                    )

                    heapq.heappush(
                        open_set,
                        (
                            f_score[edge.destination],
                            edge.destination,
                        ),
                    )

        if g_score[goal] == float("inf"):
            raise ValueError(
                f"No path found between '{start}' and '{goal}'."
            )

        path = self.reconstruct_path(
            came_from,
            start,
            goal,
        )

        return self.build_route(
            graph,
            path,
            g_score[goal],
        )