"""
cost_functions.py

Centralized edge cost computation.

Currently uses geometric distance.

Future versions can include

- obstacle penalties
- crowd density
- stairs penalty
- wheelchair routing
- temporary closures
"""

from __future__ import annotations

from navigation.models import Edge


class CostFunction:

    @staticmethod
    def cost(edge: Edge) -> float:
        """
        Compute traversal cost.
        """

        return float(edge.distance)

    @staticmethod
    def walking_time(edge: Edge,
                     walking_speed: float = 1.2) -> float:
        """
        Estimate walking time in seconds.

        walking_speed
        -------------
        meters/second
        """

        return edge.distance / walking_speed