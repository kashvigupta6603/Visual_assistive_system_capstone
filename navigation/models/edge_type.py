from enum import Enum


class EdgeType(Enum):
    """
    Types of connections between navigation nodes.
    """

    CORRIDOR = "corridor"
    STAIRS = "stairs"
    LIFT = "lift"
    ESCALATOR = "escalator"
    RAMP = "ramp"