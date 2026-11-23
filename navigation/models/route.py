from dataclasses import dataclass, field
from typing import List
from .instruction import Instruction
from navigation.models.node import Node

@dataclass
class Route:

    nodes: List[Node]

    total_distance: float

    estimated_time: float = 0.0

    instructions: List[Instruction] = field(default_factory=list)
    
    