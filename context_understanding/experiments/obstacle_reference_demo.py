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


def make_entity(
    name: str,
    entity_type: EntityType,
) -> Entity:

    return Entity(
        id=uuid4(),
        name=name,
        entity_type=entity_type,
        confidence=0.95,
        aliases=(),
    )


def make_event(
    session_id,
    event_type,
    description,
    entity_ids=(),
):

    return ContextEvent(
        event_id=uuid4(),
        session_id=session_id,
        event_type=event_type,
        timestamp=datetime.now(
            timezone.utc
        ),
        importance=EventImportance.HIGH,
        source="perception",
        payload={
            "description": description,
        },
        related_entity_ids=tuple(
            entity_ids
        ),
    )


def make_reference(text: str) -> Reference:

    return Reference(
        text=text,
        reference_type=ReferenceType.DEIXIS,
        confidence=0.90,
    )


def main():

    service = create_session()

    cafeteria = make_entity(
        "Cafeteria",
        EntityType.LOCATION,
    )

    obstacle = make_entity(
        "Obstacle",
        EntityType.OBJECT,
    )

    print()
    print("=" * 70)
    print("       OBSTACLE CROSS-TURN CONTEXT DEMO")
    print("=" * 70)

    # ==========================================================
    # TURN 1
    # ==========================================================

    print()
    print("USER:")
    print('  "I need to go to the Cafeteria."')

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
                EventType.DESTINATION_SELECTED,
                "User selected Cafeteria",
                (cafeteria.id,),
            ),
        ),
        active_goal=goal,
    )

    print()
    print("CONTEXT:")
    print(
        "  Destination:",
        cafeteria.name,
    )

    print(
        "  Active goal:",
        result.context.active_goal.description,
    )

    # ==========================================================
    # TURN 2
    # ==========================================================

    print()
    print("SYSTEM / PERCEPTION:")
    print(
        "  Obstacle detected ahead."
    )

    result = service.process(
        entities=(obstacle,),
        events=(
            make_event(
                service.session_id,
                EventType.ENTITY_MENTIONED,
                "Obstacle detected ahead",
                (obstacle.id,),
            ),
        ),
    )

    print()
    print("CONTEXT:")
    print(
        "  Navigation goal:",
        result.context.active_goal.description,
    )

    print(
        "  New entity:",
        obstacle.name,
    )

    # ==========================================================
    # TURN 3
    # ==========================================================

    print()
    print("USER:")
    print(
        '  "Have I dodged that, '
        'or is it still there?"'
    )

    reference = make_reference(
        "that"
    )

    result = service.process(
        references=(reference,),
    )

    print()
    print("CONTEXT UNDERSTANDING:")
    print(
        "  Reference:",
        reference.text,
    )

    if result.resolutions:

        resolution = result.resolutions[0]

        if resolution.resolved_entity:

            print(
                "  Resolved entity:",
                resolution.resolved_entity.name,
            )

            print(
                "  Confidence:",
                f"{resolution.confidence:.2f}",
            )

            print(
                "  Status:",
                result.context.resolution_status.value,
            )

        else:

            print(
                "  Resolved entity: None"
            )

            print(
                "  Confidence:",
                f"{resolution.confidence:.2f}",
            )

            print(
                "  Status:",
                result.context.resolution_status.value,
            )

    else:

        print(
            "  No resolution result."
        )

    # ==========================================================
    # SIMULATED SAFETY RESPONSE
    # ==========================================================

    print()
    print("=" * 70)
    print("       SAFETY / NAVIGATION RESPONSE")
    print("=" * 70)

    if (
        result.resolutions
        and result.resolutions[0].resolved_entity
    ):

        resolved = (
            result.resolutions[0]
            .resolved_entity
        )

        if resolved.id == obstacle.id:

            obstacle_still_present = True

            if obstacle_still_present:

                print(
                    "SYSTEM:"
                )

                print(
                    "  The obstacle is still there."
                )

            else:

                print(
                    "SYSTEM:"
                )

                print(
                    "  Yes, you have passed the obstacle."
                )

    print()
    print("=" * 70)
    print("DEMO COMPLETE")
    print("=" * 70)


if __name__ == "__main__":
    main()