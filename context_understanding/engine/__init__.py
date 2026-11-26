"""
Engine components for the Context Understanding Module.
"""

from .context_manager import ContextManager

from .fusion import (
    ContextFusion,
    FusionResult,
)

from .resolver import (
    ContextResolver,
    ResolutionCandidate,
    ResolutionDecision,
    ResolutionResult,
)

from .retriever import (
    ContextRetriever,
    ContextRetrievalResult,
    RetrievedEntity,
    RetrievedEvent,
    RetrievedReference,
)

__all__ = [
    "ContextManager",
    "ContextFusion",
    "FusionResult",
    "ContextResolver",
    "ResolutionCandidate",
    "ResolutionDecision",
    "ResolutionResult",
    "ContextRetriever",
    "ContextRetrievalResult",
    "RetrievedEntity",
    "RetrievedEvent",
    "RetrievedReference",
]