"""
direction.py

Utilities for computing navigation directions between nodes.
"""

from __future__ import annotations

import math
from enum import Enum

from navigation.models import Node


class Direction(str, Enum):
    """
    Supported navigation directions.
    """

    START = "start"
    STRAIGHT = "straight"

    SLIGHT_LEFT = "slight_left"
    LEFT = "left"
    SHARP_LEFT = "sharp_left"

    SLIGHT_RIGHT = "slight_right"
    RIGHT = "right"
    SHARP_RIGHT = "sharp_right"

    UTURN = "u_turn"

    ARRIVED = "arrived"


class DirectionCalculator:
    """
    Computes turn directions using node coordinates.
    """

    @staticmethod
    def _bearing(
        source: Node,
        destination: Node,
    ) -> float:
        """
        Compute the bearing angle from one node to another.
        """

        dx = destination.x - source.x
        dy = destination.y - source.y

        return math.degrees(math.atan2(dy, dx))

    @staticmethod
    def compute(
        previous_node: Node | None,
        current_node: Node,
        next_node: Node | None,
    ) -> Direction:
        """
        Compute navigation direction.
        """

        if previous_node is None:
            return Direction.START

        if next_node is None:
            return Direction.ARRIVED

        incoming = DirectionCalculator._bearing(
            previous_node,
            current_node,
        )

        outgoing = DirectionCalculator._bearing(
            current_node,
            next_node,
        )

        angle = outgoing - incoming

        while angle > 180:
            angle -= 360

        while angle < -180:
            angle += 360

        if -20 <= angle <= 20:
            return Direction.STRAIGHT

        if 20 < angle <= 60:
            return Direction.SLIGHT_RIGHT

        if 60 < angle <= 120:
            return Direction.RIGHT

        if 120 < angle < 170:
            return Direction.SHARP_RIGHT

        if -60 <= angle < -20:
            return Direction.SLIGHT_LEFT

        if -120 <= angle < -60:
            return Direction.LEFT

        if -170 < angle < -120:
            return Direction.SHARP_LEFT

        return Direction.UTURN