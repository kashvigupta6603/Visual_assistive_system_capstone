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

from uuid import uuid4
from datetime import datetime, timezone


def make_entity(name: str) -> Entity:
    return Entity(
        id=uuid4(),
        name=name,
        entity_type=EntityType.LOCATION,
        confidence=0.95,
        aliases=(),
    )


def make_event(
    session_id,
    description: str,
) -> ContextEvent:

    return ContextEvent(
        event_id=uuid4(),
        session_id=session_id,
        event_type=EventType.ENTITY_MENTIONED,
        timestamp=datetime.now(
            timezone.utc
        ),
        importance=EventImportance.NORMAL,
        payload={
            "description": description,
        },
        related_entity_ids=(),
    )


def make_reference(
    text: str,
) -> Reference:

    return Reference(
        text=text,
        reference_type=ReferenceType.COREFERENCE,
        confidence=0.90,
    )


def main():

    service = create_session()

    library = make_entity("Library")
    cafeteria = make_entity("Cafeteria")

    print("\n=== TURN 1 ===")

    result = service.process(
        entities=(library,),
        events=(
            make_event(
                service.session_id,
                "User entered Library",
            ),
        ),
    )

    print(
        "Context:",
        result.context,
    )

    print("\n=== TURN 2 ===")

    result = service.process(
        entities=(cafeteria,),
        events=(
            make_event(
                service.session_id,
                "User selected Cafeteria",
            ),
        ),
    )

    print(
        "Context:",
        result.context,
    )

    print("\n=== TURN 3 ===")

    reference = make_reference(
        "Cafeteria"
    )

    result = service.process(
        references=(reference,),
    )

    print(
        "Reference:",
        reference.text,
    )

    print(
        "Resolved:",
        result.resolutions[0].resolved_entity
        if result.resolutions
        else None,
    )

    print(
        "Confidence:",
        result.resolutions[0].confidence
        if result.resolutions
        else None,
    )

    print("\n=== RECENT EVENTS ===")

    for event in service.get_recent_events(
        limit=10
    ):
        print(
            event.event_type,
            event.payload,
        )


if __name__ == "__main__":
    main()