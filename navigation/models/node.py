from dataclasses import dataclass, field
from typing import Dict, List


@dataclass(slots=True)
class Node:
    """
    Represents a physical location inside a building.
    """

    id: str
    name: str
    floor: int

    x: float
    y: float

    node_type: str

    context: List[str] = field(default_factory=list)

    landmarks: List[str] = field(default_factory=list)

    metadata: Dict[str, str] = field(default_factory=dict)
    
    aliases: List[str] = field(default_factory=list)
    
    accessible: bool = True