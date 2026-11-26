"""
Configuration for the Context Understanding Module.

All operational thresholds and limits are centralized here so that
runtime behavior can be tuned without modifying core algorithms.
"""

from __future__ import annotations

from dataclasses import dataclass, field
from datetime import timedelta


@dataclass(frozen=True, slots=True)
class MemorySettings:
    """Memory-related configuration."""

    max_working_events: int = 50

    working_event_ttl: timedelta = field(
        default_factory=lambda: timedelta(minutes=30)
    )

    max_episodic_events: int = 1000

    def __post_init__(self) -> None:
        if self.max_working_events <= 0:
            raise ValueError(
                "max_working_events must be greater than zero."
            )

        if self.max_episodic_events <= 0:
            raise ValueError(
                "max_episodic_events must be greater than zero."
            )

        if self.working_event_ttl <= timedelta(0):
            raise ValueError(
                "working_event_ttl must be positive."
            )


@dataclass(frozen=True, slots=True)
class LifecycleSettings:
    """Context lifecycle configuration."""

    stale_after: timedelta = field(
        default_factory=lambda: timedelta(minutes=10)
    )

    expire_after: timedelta = field(
        default_factory=lambda: timedelta(minutes=30)
    )

    def __post_init__(self) -> None:
        if self.stale_after <= timedelta(0):
            raise ValueError(
                "stale_after must be positive."
            )

        if self.expire_after <= timedelta(0):
            raise ValueError(
                "expire_after must be positive."
            )

        if self.expire_after <= self.stale_after:
            raise ValueError(
                "expire_after must be greater than stale_after."
            )


@dataclass(frozen=True, slots=True)
class RetrievalSettings:
    """Context retrieval configuration."""

    result_limit: int = 10

    recency_weight: float = 0.35

    entity_match_weight: float = 0.30

    event_importance_weight: float = 0.20

    reference_relevance_weight: float = 0.15

    event_half_life_seconds: float = 3600.0

    reference_half_life_seconds: float = 1800.0

    entity_half_life_seconds: float = 3600.0

    def __post_init__(self) -> None:
        if self.result_limit <= 0:
            raise ValueError(
                "result_limit must be greater than zero."
            )

        weights = (
            self.recency_weight,
            self.entity_match_weight,
            self.event_importance_weight,
            self.reference_relevance_weight,
        )

        if any(weight < 0.0 for weight in weights):
            raise ValueError(
                "Retrieval weights cannot be negative."
            )

        if sum(weights) <= 0.0:
            raise ValueError(
                "At least one retrieval weight must be positive."
            )

        half_lives = (
            self.event_half_life_seconds,
            self.reference_half_life_seconds,
            self.entity_half_life_seconds,
        )

        if any(value <= 0.0 for value in half_lives):
            raise ValueError(
                "All half-life values must be positive."
            )


@dataclass(frozen=True, slots=True)
class ResolutionSettings:
    """Entity/reference resolution configuration."""

    minimum_resolution_score: float = 0.70

    ambiguity_margin: float = 0.08

    minimum_candidate_score: float = 0.20

    lexical_weight: float = 0.30

    recency_weight: float = 0.20

    type_weight: float = 0.15

    active_entity_weight: float = 0.20

    historical_weight: float = 0.15

    def __post_init__(self) -> None:
        thresholds = (
            self.minimum_resolution_score,
            self.ambiguity_margin,
            self.minimum_candidate_score,
        )

        if any(
            value < 0.0 or value > 1.0
            for value in thresholds
        ):
            raise ValueError(
                "Resolution thresholds must be between "
                "0.0 and 1.0."
            )

        weights = (
            self.lexical_weight,
            self.recency_weight,
            self.type_weight,
            self.active_entity_weight,
            self.historical_weight,
        )

        if any(weight < 0.0 for weight in weights):
            raise ValueError(
                "Resolution weights cannot be negative."
            )

        if sum(weights) <= 0.0:
            raise ValueError(
                "At least one resolution weight must be positive."
            )


@dataclass(frozen=True, slots=True)
class FusionSettings:
    """Context-fusion configuration."""

    minimum_confidence: float = 0.50

    resolved_reference_weight: float = 1.0

    ambiguous_reference_weight: float = 0.50

    unresolved_reference_weight: float = 0.20

    def __post_init__(self) -> None:
        values = (
            self.minimum_confidence,
            self.resolved_reference_weight,
            self.ambiguous_reference_weight,
            self.unresolved_reference_weight,
        )

        if any(
            value < 0.0 or value > 1.0
            for value in values
        ):
            raise ValueError(
                "Fusion settings must be between 0.0 and 1.0."
            )


@dataclass(frozen=True, slots=True)
class ContextSettings:
    """
    Complete Context Understanding configuration.

    This object is the primary configuration contract used by the
    Context Understanding subsystem.
    """

    memory: MemorySettings = field(
        default_factory=MemorySettings
    )

    lifecycle: LifecycleSettings = field(
        default_factory=LifecycleSettings
    )

    retrieval: RetrievalSettings = field(
        default_factory=RetrievalSettings
    )

    resolution: ResolutionSettings = field(
        default_factory=ResolutionSettings
    )

    fusion: FusionSettings = field(
        default_factory=FusionSettings
    )

    environment_name: str = "development"

    enable_diagnostics: bool = True

    def __post_init__(self) -> None:
        if not self.environment_name.strip():
            raise ValueError(
                "environment_name cannot be empty."
            )


DEFAULT_CONTEXT_SETTINGS = ContextSettings()