from dataclasses import dataclass
from navigation.models.node import Node

@dataclass(slots=True)
class Instruction:
    text: str
    current_node: Node
    next_node: Node
    distance: float
    
    route_index: int = 0
    direction: str | None = None

    landmark: str = ""
    context: str = ""

    completed: bool = False