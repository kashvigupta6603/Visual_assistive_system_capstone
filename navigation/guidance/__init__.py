"""
Guidance package for the Indoor Navigation System.

This package converts a planned route into human-friendly
navigation instructions.

Responsibilities
----------------
- Direction computation
- Landmark-based guidance
- Context-aware safety messages
- Spoken instruction generation
- Navigation session management
"""

from .direction import Direction
from .landmark_generator import LandmarkGenerator
from .context_generator import ContextGenerator
from .instruction_generator import InstructionGenerator
from .guidance_engine import GuidanceEngine

__all__ = [
    "Direction",
    "LandmarkGenerator",
    "ContextGenerator",
    "InstructionGenerator",
    "GuidanceEngine",
]