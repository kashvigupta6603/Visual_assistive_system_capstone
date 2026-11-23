from dataclasses import dataclass, field
from typing import Dict
from navigation.models.edge_type import EdgeType


@dataclass(slots=True)
class Edge:
    """
    Represents a connection between two nodes.
    """

    source: str
    destination: str

    distance: float

    bidirectional: bool = True

    accessible: bool = True

    edge_type: EdgeType = EdgeType.CORRIDOR

    metadata: Dict[str, str] = field(default_factory=dict)
    
    is_blocked: bool = False

    risk: float = 0.0