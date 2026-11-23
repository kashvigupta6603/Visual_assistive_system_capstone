from dataclasses import dataclass

from navigation.models import Node


@dataclass(slots=True)
class Pose:
    """
    Represents the user's current position inside a building.
    """

    node: Node

    floor: int

    x: float

    y: float

    heading: float = 0.0

    confidence: float = 1.0

    # Wall-clock time (``time.time()``) of the tag observation this pose
    # was derived from.  0.0 means "unknown".
    timestamp: float = 0.0