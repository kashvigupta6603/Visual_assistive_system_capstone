"""
Performance benchmarks for the Context Understanding Module.

These tests collect timing information without imposing machine-specific
hard limits. They are intended to establish a production performance
baseline.
"""

from __future__ import annotations

import statistics
import time
from dataclasses import dataclass
from datetime import datetime, timezone
from uuid import uuid4

from context_understanding import create_session

from context_understanding.models.entity import (
    Entity,
    EntityType,
)

from context_understanding.models.event import (
    ContextEvent,
    EventImportance,
    EventType,
)

from context_understanding.models.reference import (
    Reference,
    ReferenceType,
)


@dataclass(frozen=True)
class BenchmarkResult:
    """Summary of a benchmark."""

    name: str
    iterations: int
    total_seconds: float
    average_ms: float
    median_ms: float
    p95_ms: float
    throughput_per_second: float


def percentile(
    values: list[float],
    percentage: float,
) -> float:
    """Calculate a simple percentile."""

    if not values:
        return 0.0

    ordered = sorted(values)

    index = (
        (len(ordered) - 1)
        * percentage
    )

    lower = int(index)
    upper = min(
        lower + 1,
        len(ordered) - 1,
    )

    fraction = index - lower

    return (
        ordered[lower]
        + (
            ordered[upper]
            - ordered[lower]
        )
        * fraction
    )


def benchmark(
    name: str,
    operation,
    *,
    iterations: int,
) -> BenchmarkResult:
    """Benchmark an operation repeatedly."""

    timings: list[float] = []

    started = time.perf_counter()

    for _ in range(iterations):
        operation_start = (
            time.perf_counter()
        )

        operation()

        elapsed = (
            time.perf_counter()
            - operation_start
        )

        timings.append(elapsed)

    total = (
        time.perf_counter()
        - started
    )

    return BenchmarkResult(
        name=name,
        iterations=iterations,
        total_seconds=total,
        average_ms=(
            statistics.mean(timings)
            * 1000
        ),
        median_ms=(
            statistics.median(timings)
            * 1000
        ),
        p95_ms=(
            percentile(
                timings,
                0.95,
            )
            * 1000
        ),
        throughput_per_second=(
            iterations / total
            if total > 0
            else 0.0
        ),
    )


def print_result(
    result: BenchmarkResult,
) -> None:
    """Print benchmark result."""

    print()
    print(
        f"[BENCHMARK] {result.name}"
    )
    print(
        f"  iterations: {result.iterations}"
    )
    print(
        f"  total:      "
        f"{result.total_seconds:.4f}s"
    )
    print(
        f"  average:    "
        f"{result.average_ms:.3f} ms"
    )
    print(
        f"  median:     "
        f"{result.median_ms:.3f} ms"
    )
    print(
        f"  p95:        "
        f"{result.p95_ms:.3f} ms"
    )
    print(
        f"  throughput:  "
        f"{result.throughput_per_second:.2f} ops/s"
    )


def create_entity(
    index: int,
) -> Entity:
    """Create a benchmark entity."""

    return Entity(
        id=uuid4(),
        name=f"Location {index}",
        entity_type=EntityType.LOCATION,
        confidence=0.95,
        aliases=(),
    )


def create_event(
    session_id,
    index: int,
) -> ContextEvent:
    """Create a benchmark event."""

    return ContextEvent(
        event_id=uuid4(),
        session_id=session_id,
        event_type=EventType.ENTITY_MENTIONED,
        timestamp=datetime.now(
            timezone.utc
        ),
        importance=EventImportance.NORMAL,
        payload={
            "index": index,
            "description": (
                f"Observation {index}"
            ),
        },
        related_entity_ids=(),
    )


def create_reference(
    text: str,
) -> Reference:
    """Create a benchmark reference."""

    return Reference(
        text=text,
        reference_type=(
            ReferenceType.COREFERENCE
        ),
        confidence=0.90,
    )


class TestPerformanceBaseline:
    """
    Performance measurements for the public context service.
    """

    def test_process_latency(
        self,
    ) -> None:
        service = create_session()

        counter = 0

        def operation() -> None:
            nonlocal counter

            counter += 1

            service.process(
                entities=(
                    create_entity(
                        counter
                    ),
                )
            )

        result = benchmark(
            "process/entity insertion",
            operation,
            iterations=100,
        )

        print_result(result)

        assert (
            result.iterations == 100
        )

        assert (
            result.average_ms >= 0
        )

    def test_event_processing_throughput(
        self,
    ) -> None:
        service = create_session()

        counter = 0

        def operation() -> None:
            nonlocal counter

            counter += 1

            service.process(
                events=(
                    create_event(
                        service.session_id,
                        counter,
                    ),
                )
            )

        result = benchmark(
            "event processing",
            operation,
            iterations=100,
        )

        print_result(result)

        assert (
            result.throughput_per_second
            > 0
        )

    def test_retrieval_latency(
        self,
    ) -> None:
        service = create_session()

        entities = tuple(
            create_entity(index)
            for index in range(100)
        )

        service.process(
            entities=entities
        )

        result = benchmark(
            "context retrieval",
            lambda: service.retrieve(
                "Location 50"
            ),
            iterations=100,
        )

        print_result(result)

        assert (
            result.average_ms >= 0
        )

    def test_reference_resolution_latency(
        self,
    ) -> None:
        service = create_session()

        entities = tuple(
            create_entity(index)
            for index in range(100)
        )

        service.process(
            entities=entities
        )

        reference = create_reference(
            "Location 50"
        )

        result = benchmark(
            "reference resolution",
            lambda: service.resolve(
                reference
            ),
            iterations=100,
        )

        print_result(result)

        assert (
            result.average_ms >= 0
        )

    def test_context_scaling(
        self,
    ) -> None:
        sizes = (
            10,
            100,
            500,
        )

        measurements: list[
            BenchmarkResult
        ] = []

        for size in sizes:
            service = create_session()

            entities = tuple(
                create_entity(index)
                for index in range(size)
            )

            service.process(
                entities=entities
            )

            result = benchmark(
                f"retrieval with {size} entities",
                lambda service=service: (
                    service.retrieve(
                        f"Location {size // 2}"
                    )
                ),
                iterations=50,
            )

            measurements.append(
                result
            )

            print_result(result)

        assert len(
            measurements
        ) == len(sizes)

        assert all(
            result.average_ms >= 0
            for result in measurements
        )

    def test_large_event_history(
        self,
    ) -> None:
        service = create_session()

        events = tuple(
            create_event(
                service.session_id,
                index,
            )
            for index in range(500)
        )

        service.process(
            events=events
        )

        result = benchmark(
            "recent event retrieval after 500 events",
            lambda: service.get_recent_events(
                limit=20
            ),
            iterations=100,
        )

        print_result(result)

        assert (
            result.average_ms >= 0
        )

    def test_batch_processing(
        self,
    ) -> None:
        service = create_session()

        entities = tuple(
            create_entity(index)
            for index in range(100)
        )

        result = benchmark(
            "batch entity processing",
            lambda: service.process(
                entities=entities
            ),
            iterations=20,
        )

        print_result(result)

        assert (
            result.average_ms >= 0
        )