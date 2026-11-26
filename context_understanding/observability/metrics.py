"""
Metrics and observability primitives for Context Understanding.

The module records operational metrics without depending on a specific
monitoring backend.

Metrics collected include:

    - processed requests
    - failed requests
    - resolved references
    - ambiguous references
    - unresolved references
    - retrieval operations
    - validation failures
    - processing latency

A monitoring adapter can later export these values to Prometheus,
OpenTelemetry, CloudWatch, etc.
"""

from __future__ import annotations

from dataclasses import dataclass
from threading import Lock
from time import monotonic


@dataclass(frozen=True, slots=True)
class MetricsSnapshot:
    """Immutable snapshot of current service metrics."""

    processed_requests: int
    failed_requests: int

    resolved_references: int
    ambiguous_references: int
    unresolved_references: int

    retrieval_operations: int
    validation_failures: int

    total_processing_time_seconds: float
    total_retrieval_time_seconds: float

    @property
    def resolution_attempts(self) -> int:
        """Return total reference resolution attempts."""

        return (
            self.resolved_references
            + self.ambiguous_references
            + self.unresolved_references
        )

    @property
    def resolution_success_rate(self) -> float:
        """Return fraction of references successfully resolved."""

        attempts = self.resolution_attempts

        if attempts == 0:
            return 0.0

        return (
            self.resolved_references
            / attempts
        )

    @property
    def request_failure_rate(self) -> float:
        """Return fraction of requests that failed."""

        if self.processed_requests == 0:
            return 0.0

        return (
            self.failed_requests
            / self.processed_requests
        )

    @property
    def average_processing_time_seconds(self) -> float:
        """Return average processing latency."""

        if self.processed_requests == 0:
            return 0.0

        return (
            self.total_processing_time_seconds
            / self.processed_requests
        )

    @property
    def average_retrieval_time_seconds(self) -> float:
        """Return average retrieval latency."""

        if self.retrieval_operations == 0:
            return 0.0

        return (
            self.total_retrieval_time_seconds
            / self.retrieval_operations
        )


class ContextMetrics:
    """
    Thread-safe metrics collector.

    The collector intentionally stores only aggregate counters.
    It does not retain user utterances, contextual payloads, or other
    potentially sensitive application data.
    """

    def __init__(self) -> None:
        self._processed_requests = 0
        self._failed_requests = 0

        self._resolved_references = 0
        self._ambiguous_references = 0
        self._unresolved_references = 0

        self._retrieval_operations = 0
        self._validation_failures = 0

        self._total_processing_time_seconds = 0.0
        self._total_retrieval_time_seconds = 0.0

        self._lock = Lock()

    def record_request(
        self,
        *,
        success: bool,
        duration_seconds: float,
    ) -> None:
        """
        Record one service processing request.
        """

        if duration_seconds < 0.0:
            raise ValueError(
                "duration_seconds cannot be negative."
            )

        with self._lock:
            self._processed_requests += 1

            if not success:
                self._failed_requests += 1

            self._total_processing_time_seconds += (
                duration_seconds
            )

    def record_resolution(
        self,
        *,
        resolved: int = 0,
        ambiguous: int = 0,
        unresolved: int = 0,
    ) -> None:
        """
        Record reference-resolution outcomes.
        """

        values = (
            resolved,
            ambiguous,
            unresolved,
        )

        if any(value < 0 for value in values):
            raise ValueError(
                "Resolution counters cannot be negative."
            )

        with self._lock:
            self._resolved_references += resolved
            self._ambiguous_references += ambiguous
            self._unresolved_references += unresolved

    def record_retrieval(
        self,
        *,
        duration_seconds: float,
    ) -> None:
        """
        Record a retrieval operation.
        """

        if duration_seconds < 0.0:
            raise ValueError(
                "duration_seconds cannot be negative."
            )

        with self._lock:
            self._retrieval_operations += 1

            self._total_retrieval_time_seconds += (
                duration_seconds
            )

    def record_validation_failure(self) -> None:
        """Record one validation failure."""

        with self._lock:
            self._validation_failures += 1

    def snapshot(self) -> MetricsSnapshot:
        """Return an immutable metrics snapshot."""

        with self._lock:
            return MetricsSnapshot(
                processed_requests=(
                    self._processed_requests
                ),
                failed_requests=(
                    self._failed_requests
                ),
                resolved_references=(
                    self._resolved_references
                ),
                ambiguous_references=(
                    self._ambiguous_references
                ),
                unresolved_references=(
                    self._unresolved_references
                ),
                retrieval_operations=(
                    self._retrieval_operations
                ),
                validation_failures=(
                    self._validation_failures
                ),
                total_processing_time_seconds=(
                    self._total_processing_time_seconds
                ),
                total_retrieval_time_seconds=(
                    self._total_retrieval_time_seconds
                ),
            )

    def reset(self) -> None:
        """Reset all metrics."""

        with self._lock:
            self._processed_requests = 0
            self._failed_requests = 0

            self._resolved_references = 0
            self._ambiguous_references = 0
            self._unresolved_references = 0

            self._retrieval_operations = 0
            self._validation_failures = 0

            self._total_processing_time_seconds = 0.0
            self._total_retrieval_time_seconds = 0.0


class Timer:
    """
    Small monotonic timer for measuring operation duration.

    Usage:

        timer = Timer()

        ...

        elapsed = timer.elapsed()
    """

    def __init__(self) -> None:
        self._started_at = monotonic()

    def elapsed(self) -> float:
        """Return elapsed time in seconds."""

        return max(
            0.0,
            monotonic() - self._started_at,
        )