"""
Context retrieval engine.

Retrieves relevant contextual entities, references, and events from
working and episodic memory.

Retrieval is deterministic and configurable. Semantic understanding
remains outside this component.
"""

from __future__ import annotations

from dataclasses import dataclass
from datetime import datetime, timedelta, timezone
from typing import Iterable
from uuid import UUID

from ..config.settings import (
    ContextSettings,
    DEFAULT_CONTEXT_SETTINGS,
)
from ..memory.episodic_memory import EpisodicMemory
from ..memory.working_memory import WorkingMemory
from ..models.context import ContextState
from ..models.entity import Entity
from ..models.event import ContextEvent
from ..models.reference import Reference


@dataclass(frozen=True, slots=True)
class RetrievedEvent:
    """An event together with its relevance score."""

    event: ContextEvent
    score: float


@dataclass(frozen=True, slots=True)
class RetrievedEntity:
    """An entity together with its relevance score."""

    entity: Entity
    score: float


@dataclass(frozen=True, slots=True)
class RetrievedReference:
    """A reference together with its relevance score."""

    reference: Reference
    score: float


@dataclass(frozen=True, slots=True)
class ContextRetrievalResult:
    """Complete result produced by the retrieval engine."""

    query: str

    events: tuple[RetrievedEvent, ...]
    entities: tuple[RetrievedEntity, ...]
    references: tuple[RetrievedReference, ...]

    retrieved_at: datetime

    def top_event(self) -> RetrievedEvent | None:
        """Return the highest-ranked event."""

        return self.events[0] if self.events else None

    def top_entity(self) -> RetrievedEntity | None:
        """Return the highest-ranked entity."""

        return self.entities[0] if self.entities else None

    def top_reference(self) -> RetrievedReference | None:
        """Return the highest-ranked reference."""

        return (
            self.references[0]
            if self.references
            else None
        )


class ContextRetriever:
    """
    Retrieves relevant contextual information.

    Sources:
        - current ContextState
        - WorkingMemory
        - EpisodicMemory

    Ranking signals:
        - recency
        - lexical compatibility
        - event importance
        - reference resolution confidence

    The class does not resolve references or mutate context.
    """

    def __init__(
        self,
        working_memory: WorkingMemory,
        episodic_memory: EpisodicMemory,
        *,
        settings: ContextSettings | None = None,
    ) -> None:
        if (
            working_memory.session_id
            != episodic_memory.session_id
        ):
            raise ValueError(
                "Working and episodic memory must belong "
                "to the same session."
            )

        self._working_memory = working_memory
        self._episodic_memory = episodic_memory

        self._settings = (
            settings or DEFAULT_CONTEXT_SETTINGS
        )

    @property
    def settings(self) -> ContextSettings:
        """Return retrieval configuration."""

        return self._settings

    def retrieve(
        self,
        query: str,
        *,
        limit: int | None = None,
        entity_type: str | None = None,
        entity_id: UUID | None = None,
        max_age: timedelta | None = None,
    ) -> ContextRetrievalResult:
        """
        Retrieve context relevant to a query.
        """

        if not query or not query.strip():
            raise ValueError(
                "Retrieval query cannot be empty."
            )

        if limit is None:
            limit = (
                self._settings
                .retrieval
                .result_limit
            )

        if limit <= 0:
            raise ValueError(
                "limit must be greater than zero."
            )

        if (
            max_age is not None
            and max_age <= timedelta(0)
        ):
            raise ValueError(
                "max_age must be positive."
            )

        normalized_query = (
            query.strip().casefold()
        )

        context = (
            self._working_memory.context
        )

        events = self._collect_events(
            context=context,
            entity_id=entity_id,
            max_age=max_age,
        )

        entities = self._collect_entities(
            context=context,
            entity_type=entity_type,
            entity_id=entity_id,
        )

        references = self._collect_references(
            context=context,
            entity_id=entity_id,
        )

        ranked_events = tuple(
            sorted(
                (
                    RetrievedEvent(
                        event=event,
                        score=self._event_score(
                            event,
                            normalized_query,
                        ),
                    )
                    for event in events
                ),
                key=lambda result: result.score,
                reverse=True,
            )[:limit]
        )

        ranked_entities = tuple(
            sorted(
                (
                    RetrievedEntity(
                        entity=entity,
                        score=self._entity_score(
                            entity,
                            normalized_query,
                        ),
                    )
                    for entity in entities
                ),
                key=lambda result: result.score,
                reverse=True,
            )[:limit]
        )

        ranked_references = tuple(
            sorted(
                (
                    RetrievedReference(
                        reference=reference,
                        score=self._reference_score(
                            reference,
                            normalized_query,
                        ),
                    )
                    for reference in references
                ),
                key=lambda result: result.score,
                reverse=True,
            )[:limit]
        )

        return ContextRetrievalResult(
            query=query,
            events=ranked_events,
            entities=ranked_entities,
            references=ranked_references,
            retrieved_at=datetime.now(
                timezone.utc
            ),
        )

    def retrieve_for_entity(
        self,
        entity_id: UUID,
        *,
        limit: int | None = None,
    ) -> ContextRetrievalResult:
        """Retrieve context associated with an entity."""

        entity = (
            self._working_memory
            .context
            .get_entity(entity_id)
        )

        query = (
            entity.name
            if entity is not None
            else str(entity_id)
        )

        return self.retrieve(
            query,
            limit=limit,
            entity_id=entity_id,
        )

    def recent_context(
        self,
        *,
        event_limit: int | None = None,
        entity_limit: int | None = None,
        reference_limit: int | None = None,
    ) -> ContextRetrievalResult:
        """
        Retrieve the most recent contextual information.
        """

        default_limit = (
            self._settings
            .retrieval
            .result_limit
        )

        event_limit = (
            event_limit
            if event_limit is not None
            else default_limit
        )

        entity_limit = (
            entity_limit
            if entity_limit is not None
            else default_limit
        )

        reference_limit = (
            reference_limit
            if reference_limit is not None
            else default_limit
        )

        context = (
            self._working_memory.context
        )

        events = (
            self._working_memory
            .get_recent_events(event_limit)
        )

        entities = context.entities[
            :entity_limit
        ]

        references = context.references[
            :reference_limit
        ]

        return ContextRetrievalResult(
            query="",
            events=tuple(
                RetrievedEvent(
                    event=event,
                    score=self._event_recency_score(
                        event
                    ),
                )
                for event in events
            ),
            entities=tuple(
                RetrievedEntity(
                    entity=entity,
                    score=self._entity_recency_score(
                        entity
                    ),
                )
                for entity in entities
            ),
            references=tuple(
                RetrievedReference(
                    reference=reference,
                    score=self._reference_recency_score(
                        reference
                    ),
                )
                for reference in references
            ),
            retrieved_at=datetime.now(
                timezone.utc
            ),
        )

    def _collect_events(
        self,
        *,
        context: ContextState,
        entity_id: UUID | None,
        max_age: timedelta | None,
    ) -> tuple[ContextEvent, ...]:
        """Collect unique events from both memory layers."""

        working_events = (
            self._working_memory
            .get_recent_events()
        )

        if entity_id is not None:
            episodic_events = (
                self._episodic_memory
                .get_by_entity(entity_id)
            )
        elif max_age is not None:
            cutoff = (
                datetime.now(timezone.utc)
                - max_age
            )

            episodic_events = (
                self._episodic_memory
                .get_since(cutoff)
            )
        else:
            episodic_events = (
                self._episodic_memory
                .get_recent(100)
            )

        combined: dict[
            UUID,
            ContextEvent,
        ] = {}

        cutoff = None

        if max_age is not None:
            cutoff = (
                datetime.now(timezone.utc)
                - max_age
            )

        for event in (
            *working_events,
            *episodic_events,
        ):
            if (
                entity_id is not None
                and not event.references_entity(
                    entity_id
                )
            ):
                continue

            if (
                cutoff is not None
                and event.timestamp < cutoff
            ):
                continue

            combined[event.event_id] = event

        return tuple(
            combined.values()
        )

    @staticmethod
    def _collect_entities(
        *,
        context: ContextState,
        entity_type: str | None,
        entity_id: UUID | None,
    ) -> tuple[Entity, ...]:
        """Collect entities satisfying optional filters."""

        entities: Iterable[Entity] = (
            context.entities
        )

        if entity_id is not None:
            entities = (
                entity
                for entity in entities
                if entity.id == entity_id
            )

        if entity_type is not None:
            normalized_type = (
                entity_type.casefold()
            )

            entities = (
                entity
                for entity in entities
                if entity.entity_type.value.casefold()
                == normalized_type
            )

        return tuple(entities)

    @staticmethod
    def _collect_references(
        *,
        context: ContextState,
        entity_id: UUID | None,
    ) -> tuple[Reference, ...]:
        """Collect references relevant to an entity."""

        if entity_id is None:
            return context.references

        return tuple(
            reference
            for reference in context.references
            if (
                reference.resolved_entity_id
                == entity_id
                or entity_id
                in reference.candidate_entity_ids
            )
        )

    def _event_score(
        self,
        event: ContextEvent,
        query: str,
    ) -> float:
        """Calculate event relevance."""

        return self._weighted_score(
            recency=self._event_recency_score(
                event
            ),
            entity_match=self._text_match_score(
                query,
                self._event_text(event),
            ),
            event_importance=self._importance_score(
                event
            ),
            reference_relevance=0.0,
        )

    def _entity_score(
        self,
        entity: Entity,
        query: str,
    ) -> float:
        """Calculate entity relevance."""

        return self._weighted_score(
            recency=self._entity_recency_score(
                entity
            ),
            entity_match=self._text_match_score(
                query,
                self._entity_text(entity),
            ),
            event_importance=0.0,
            reference_relevance=0.0,
        )

    def _reference_score(
        self,
        reference: Reference,
        query: str,
    ) -> float:
        """Calculate reference relevance."""

        return self._weighted_score(
            recency=self._reference_recency_score(
                reference
            ),
            entity_match=self._text_match_score(
                query,
                reference.text,
            ),
            event_importance=0.0,
            reference_relevance=(
                reference.resolution_confidence
                or 0.0
            ),
        )

    def _weighted_score(
        self,
        *,
        recency: float,
        entity_match: float,
        event_importance: float,
        reference_relevance: float,
    ) -> float:
        """Calculate normalized weighted relevance."""

        config = self._settings.retrieval

        total_weight = (
            config.recency_weight
            + config.entity_match_weight
            + config.event_importance_weight
            + config.reference_relevance_weight
        )

        score = (
            recency
            * config.recency_weight
            + entity_match
            * config.entity_match_weight
            + event_importance
            * config.event_importance_weight
            + reference_relevance
            * config.reference_relevance_weight
        )

        return max(
            0.0,
            min(
                1.0,
                score / total_weight,
            ),
        )

    @staticmethod
    def _text_match_score(
        query: str,
        text: str,
    ) -> float:
        """Calculate lightweight lexical overlap."""

        if not query or not text:
            return 0.0

        query_tokens = {
            token
            for token in query.casefold().split()
            if token
        }

        text_tokens = {
            token
            for token in text.casefold().split()
            if token
        }

        if not query_tokens:
            return 0.0

        return len(
            query_tokens & text_tokens
        ) / len(query_tokens)

    @staticmethod
    def _event_text(
        event: ContextEvent,
    ) -> str:
        """Create searchable event text."""

        payload_text = " ".join(
            str(value)
            for value in event.payload.values()
        )

        return (
            f"{event.event_type.value} "
            f"{payload_text}"
        )

    @staticmethod
    def _entity_text(
        entity: Entity,
    ) -> str:
        """Create searchable entity text."""

        return " ".join(
            (
                entity.name,
                *entity.aliases,
                entity.entity_type.value,
            )
        )

    @staticmethod
    def _importance_score(
        event: ContextEvent,
    ) -> float:
        """Map event importance to a normalized score."""

        scores = {
            "low": 0.25,
            "normal": 0.50,
            "high": 0.75,
            "critical": 1.00,
        }

        return scores.get(
            event.importance.value,
            0.0,
        )

    def _event_recency_score(
        self,
        event: ContextEvent,
    ) -> float:
        """Calculate event time-decay."""

        half_life = (
            self._settings
            .retrieval
            .event_half_life_seconds
        )

        return self._decay(
            event.timestamp,
            half_life,
        )

    def _entity_recency_score(
        self,
        entity: Entity,
    ) -> float:
        """Calculate entity time-decay."""

        half_life = (
            self._settings
            .retrieval
            .entity_half_life_seconds
        )

        return self._decay(
            entity.last_seen_at,
            half_life,
        )

    def _reference_recency_score(
        self,
        reference: Reference,
    ) -> float:
        """Calculate reference time-decay."""

        half_life = (
            self._settings
            .retrieval
            .reference_half_life_seconds
        )

        return self._decay(
            reference.created_at,
            half_life,
        )

    @staticmethod
    def _decay(
        timestamp: datetime,
        half_life_seconds: float,
    ) -> float:
        """Calculate exponential time decay."""

        age_seconds = max(
            0.0,
            (
                datetime.now(timezone.utc)
                - timestamp
            ).total_seconds(),
        )

        return 2.0 ** (
            -age_seconds / half_life_seconds
        )