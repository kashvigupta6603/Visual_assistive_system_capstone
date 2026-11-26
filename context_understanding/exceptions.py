"""
Exception hierarchy for the Context Understanding Module.

All module-specific exceptions inherit from ContextUnderstandingError,
allowing callers to catch either a specific failure or the complete
module-level exception family.
"""

from __future__ import annotations


class ContextUnderstandingError(Exception):
    """
    Base exception for all Context Understanding failures.
    """


class ConfigurationError(ContextUnderstandingError):
    """
    Raised when module configuration is invalid or inconsistent.
    """


class ContextValidationError(ContextUnderstandingError):
    """
    Raised when contextual state or contextual input fails validation.
    """


class SessionError(ContextUnderstandingError):
    """
    Raised when session-related state is invalid.
    """


class MemoryError(ContextUnderstandingError):
    """
    Raised when a memory operation fails.
    """


class MemoryCapacityError(MemoryError):
    """
    Raised when a memory backend cannot accept additional data.
    """


class MemoryAccessError(MemoryError):
    """
    Raised when contextual memory cannot be accessed.
    """


class ResolutionError(ContextUnderstandingError):
    """
    Base exception for contextual resolution failures.
    """


class EntityResolutionError(ResolutionError):
    """
    Raised when entity resolution encounters an operational failure.
    """


class ReferenceResolutionError(ResolutionError):
    """
    Raised when reference resolution encounters an operational failure.
    """


class AmbiguousResolutionError(ResolutionError):
    """
    Raised when a caller explicitly requires a unique resolution but
    multiple candidates remain equally plausible.
    """


class ContextFusionError(ContextUnderstandingError):
    """
    Raised when contextual information cannot be safely fused.
    """


class RetrievalError(ContextUnderstandingError):
    """
    Raised when contextual retrieval encounters an operational failure.
    """


class UnsupportedOperationError(ContextUnderstandingError):
    """
    Raised when an operation is not supported by the current backend
    or implementation.
    """