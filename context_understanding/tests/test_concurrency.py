"""
Concurrency tests for the Context Understanding Module.

These tests verify that concurrent access to memory and persistence
does not corrupt state or create duplicate records.
"""

from __future__ import annotations

from concurrent.futures import (
    ThreadPoolExecutor,
    as_completed,
)
from datetime import datetime, timezone
from uuid import uuid4

from context_understanding.models.event import (
    ContextEvent,
    EventImportance,
    EventType,
)

from context_understanding.persistence import (
    InMemoryContextPersistence,
)

from context_understanding.memory.episodic_memory import (
    EpisodicMemory,
)


def create_event(
    session_id,
    *,
    index: int,
) -> ContextEvent:
    """Create a deterministic event for concurrency tests."""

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
        },
        related_entity_ids=(),
    )


class TestPersistenceConcurrency:
    """Concurrent persistence tests."""

    def test_concurrent_event_writes_are_safe(
        self,
    ) -> None:
        backend = (
            InMemoryContextPersistence()
        )

        session_id = uuid4()

        events = tuple(
            create_event(
                session_id,
                index=index,
            )
            for index in range(100)
        )

        def write_event(
            event: ContextEvent,
        ) -> None:
            backend.save_event(event)

        with ThreadPoolExecutor(
            max_workers=10
        ) as executor:

            futures = [
                executor.submit(
                    write_event,
                    event,
                )
                for event in events
            ]

            for future in as_completed(
                futures
            ):
                future.result()

        stored = backend.get_events(
            session_id
        )

        assert len(stored) == 100

        stored_ids = {
            event.event_id
            for event in stored
        }

        assert stored_ids == {
            event.event_id
            for event in events
        }

    def test_concurrent_duplicate_writes_are_idempotent(
        self,
    ) -> None:
        backend = (
            InMemoryContextPersistence()
        )

        session_id = uuid4()

        event = create_event(
            session_id,
            index=1,
        )

        def write_event() -> None:
            backend.save_event(event)

        with ThreadPoolExecutor(
            max_workers=20
        ) as executor:

            futures = [
                executor.submit(
                    write_event
                )
                for _ in range(20)
            ]

            for future in as_completed(
                futures
            ):
                future.result()

        stored = backend.get_events(
            session_id
        )

        assert len(stored) == 1

        assert (
            stored[0].event_id
            == event.event_id
        )

    def test_sessions_remain_isolated_under_concurrency(
        self,
    ) -> None:
        backend = (
            InMemoryContextPersistence()
        )

        session_a = uuid4()
        session_b = uuid4()

        events_a = tuple(
            create_event(
                session_a,
                index=index,
            )
            for index in range(50)
        )

        events_b = tuple(
            create_event(
                session_b,
                index=index,
            )
            for index in range(50)
        )

        all_events = (
            *events_a,
            *events_b,
        )

        with ThreadPoolExecutor(
            max_workers=10
        ) as executor:

            futures = [
                executor.submit(
                    backend.save_event,
                    event,
                )
                for event in all_events
            ]

            for future in as_completed(
                futures
            ):
                future.result()

        stored_a = backend.get_events(
            session_a
        )

        stored_b = backend.get_events(
            session_b
        )

        assert len(stored_a) == 50
        assert len(stored_b) == 50

        assert all(
            event.session_id == session_a
            for event in stored_a
        )

        assert all(
            event.session_id == session_b
            for event in stored_b
        )


class TestEpisodicMemoryConcurrency:
    """Concurrent episodic-memory tests."""

    def test_concurrent_memory_writes_are_safe(
        self,
    ) -> None:
        session_id = uuid4()

        memory = EpisodicMemory(
            session_id,
            max_events=1000,
        )

        events = tuple(
            create_event(
                session_id,
                index=index,
            )
            for index in range(100)
        )

        with ThreadPoolExecutor(
            max_workers=10
        ) as executor:

            futures = [
                executor.submit(
                    memory.store,
                    event,
                )
                for event in events
            ]

            for future in as_completed(
                futures
            ):
                future.result()

        assert memory.count() == 100

        stored = memory.get_recent(
            limit=100
        )

        assert len(stored) == 100

        stored_ids = {
            event.event_id
            for event in stored
        }

        assert stored_ids == {
            event.event_id
            for event in events
        }

    def test_concurrent_duplicate_memory_writes_are_safe(
        self,
    ) -> None:
        session_id = uuid4()

        memory = EpisodicMemory(
            session_id,
            max_events=1000,
        )

        event = create_event(
            session_id,
            index=1,
        )

        def store_event() -> None:
            memory.store(event)

        with ThreadPoolExecutor(
            max_workers=20
        ) as executor:

            futures = [
                executor.submit(
                    store_event
                )
                for _ in range(20)
            ]

            for future in as_completed(
                futures
            ):
                future.result()

        assert memory.count() == 1

        stored = memory.get_recent(
            limit=10
        )

        assert len(stored) == 1

        assert (
            stored[0].event_id
            == event.event_id
        )

    def test_concurrent_reads_and_writes_are_safe(
        self,
    ) -> None:
        session_id = uuid4()

        memory = EpisodicMemory(
            session_id,
            max_events=1000,
        )

        events = tuple(
            create_event(
                session_id,
                index=index,
            )
            for index in range(100)
        )

        def writer(
            event: ContextEvent,
        ) -> None:
            memory.store(event)

        def reader() -> tuple:
            return memory.get_recent(
                limit=100
            )

        with ThreadPoolExecutor(
            max_workers=20
        ) as executor:

            futures = []

            for event in events:
                futures.append(
                    executor.submit(
                        writer,
                        event,
                    )
                )

                futures.append(
                    executor.submit(
                        reader
                    )
                )

            for future in as_completed(
                futures
            ):
                result = future.result()

                if result is not None:
                    assert isinstance(
                        result,
                        tuple,
                    )

        assert memory.count() == 100

    def test_session_isolation_under_concurrent_memory_access(
        self,
    ) -> None:
        session_a = uuid4()
        session_b = uuid4()

        memory_a = EpisodicMemory(
            session_a,
            max_events=1000,
        )

        memory_b = EpisodicMemory(
            session_b,
            max_events=1000,
        )

        events_a = tuple(
            create_event(
                session_a,
                index=index,
            )
            for index in range(50)
        )

        events_b = tuple(
            create_event(
                session_b,
                index=index,
            )
            for index in range(50)
        )

        with ThreadPoolExecutor(
            max_workers=10
        ) as executor:

            futures = []

            for event in events_a:
                futures.append(
                    executor.submit(
                        memory_a.store,
                        event,
                    )
                )

            for event in events_b:
                futures.append(
                    executor.submit(
                        memory_b.store,
                        event,
                    )
                )

            for future in as_completed(
                futures
            ):
                future.result()

        assert memory_a.count() == 50
        assert memory_b.count() == 50

        assert all(
            event.session_id == session_a
            for event in memory_a.get_recent(
                limit=100
            )
        )

        assert all(
            event.session_id == session_b
            for event in memory_b.get_recent(
                limit=100
            )
        )