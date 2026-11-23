from dataclasses import dataclass, field
from typing import Dict, List

from .edge import Edge
from .node import Node


@dataclass
class Graph:
    """
    Navigation graph representing an entire building.

    The graph may contain nodes from multiple floors.
    Floor changes are represented using normal edges
    (e.g. lift, stairs, escalator).
    """

    building: str

    nodes: Dict[str, Node] = field(default_factory=dict)

    edges: List[Edge] = field(default_factory=list)

    # NEW
    adjacency: Dict[str, List[Edge]] = field(default_factory=dict)