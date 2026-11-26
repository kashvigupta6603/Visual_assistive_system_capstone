"""
Context Understanding Module.

Public package interface.
"""

from .config.settings import (
    ContextSettings,
    DEFAULT_CONTEXT_SETTINGS,
)

from .factory import (
    create_context_service,
    create_session,
    restore_session,
)

from .service import (
    ContextProcessingResult,
    ContextUnderstandingService,
)

__all__ = [
    "ContextSettings",
    "DEFAULT_CONTEXT_SETTINGS",
    "ContextProcessingResult",
    "ContextUnderstandingService",
    "create_context_service",
    "create_session",
    "restore_session",
]