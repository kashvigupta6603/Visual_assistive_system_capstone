from uuid import uuid4
from datetime import datetime, timezone

from context_understanding import create_session

from context_understanding.models import (
    ActiveGoal,
    Entity,
    EntityType,
    ContextEvent,
    EventType,
    EventImportance,
    Reference,
    ReferenceType,
)


def make_location(name: str) -> Entity:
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
    related_entity_ids=(),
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
        related_entity_ids=tuple(
            related_entity_ids
        ),
    )


def make_reference(text: str) -> Reference:
    return Reference(
        text=text,
        reference_type=ReferenceType.COREFERENCE,
        confidence=0.90,
    )


def print_context(label, context):
    print(f"\n=== {label} ===")

    print(
        "Turn:",
        context.turn_count,
    )

    print(
        "Current location ID:",
        context.current_location_entity_id,
    )

    print(
        "Active entity ID:",
        context.active_entity_id,
    )

    print(
        "Active goal:",
        context.active_goal,
    )

    print(
        "Resolution status:",
        context.resolution_status,
    )

    print(
        "Confidence:",
        context.confidence,
    )


def main():

    service = create_session()

    library = make_location(
        "Library"
    )

    cafeteria = make_location(
        "Cafeteria"
    )

    print("\n================================")
    print("NAVIGATION CONTEXT EXPERIMENT")
    print("================================")

    # --------------------------------------------------
    # TURN 1
    # User is currently in the Library.
    # --------------------------------------------------

    result = service.process(
        entities=(library,),

        events=(
            make_event(
                service.session_id,
                "User entered Library",
                related_entity_ids=(
                    library.id,
                ),
            ),
        ),

        current_location_entity_id=(
            library.id
        ),
    )

    print_context(
        "TURN 1 - USER AT LIBRARY",
        result.context,
    )

    # --------------------------------------------------
    # TURN 2
    # User selects Cafeteria as destination.
    # --------------------------------------------------

    goal = ActiveGoal(
        goal_type="navigation",
        description=(
            "Navigate user to Cafeteria"
        ),
        target_entity_id=cafeteria.id,
        confidence=0.95,
    )

    result = service.process(
        entities=(cafeteria,),

        events=(
            make_event(
                service.session_id,
                "User selected Cafeteria",
                related_entity_ids=(
                    cafeteria.id,
                ),
            ),
        ),

        active_goal=goal,
    )

    print_context(
        "TURN 2 - CAFETERIA SELECTED",
        result.context,
    )

    # --------------------------------------------------
    # TURN 3
    # User encounters an obstacle.
    # --------------------------------------------------

    result = service.process(
        events=(
            make_event(
                service.session_id,
                "Obstacle detected ahead",
            ),
        ),
    )

    print_context(
        "TURN 3 - OBSTACLE DETECTED",
        result.context,
    )

    # --------------------------------------------------
    # TURN 4
    # User refers to Cafeteria.
    # --------------------------------------------------

    reference = make_reference(
        "Cafeteria"
    )

    result = service.process(
        references=(reference,),
    )

    print_context(
        "TURN 4 - REFERENCE RESOLUTION",
        result.context,
    )

    if result.resolutions:

        resolution = result.resolutions[0]

        print(
            "\nReference:",
            reference.text,
        )

        print(
            "Resolved entity:",
            resolution.resolved_entity,
        )

        print(
            "Resolution confidence:",
            resolution.confidence,
        )

    # --------------------------------------------------
    # FINAL EVENT HISTORY
    # --------------------------------------------------

    print(
        "\n=== RECENT CONTEXT EVENTS ==="
    )

    for event in service.get_recent_events(
        limit=10
    ):
        print(
            event.event_type.value,
            "->",
            event.payload,
        )


if __name__ == "__main__":
    main()