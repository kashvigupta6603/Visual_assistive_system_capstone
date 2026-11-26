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
    entity_ids=(),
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
            "description": description
        },
        related_entity_ids=tuple(
            entity_ids
        ),
    )


def make_reference(
    text: str,
) -> Reference:

    return Reference(
        text=text,
        reference_type=ReferenceType.DEIXIS,
        confidence=0.90,
    )


def main():

    service = create_session()

    hod_office = make_location(
        "HOD Office"
    )

    print()
    print("=" * 70)
    print("       CROSS-TURN CONTEXT UNDERSTANDING DEMO")
    print("=" * 70)

    # ==========================================================
    # TURN 1
    # ==========================================================

    print()
    print("USER:")
    print(
        '  "I need to go to the HOD Office."'
    )

    goal = ActiveGoal(
        goal_type="navigation",
        description=(
            "Navigate user to HOD Office"
        ),
        target_entity_id=hod_office.id,
        confidence=0.95,
    )

    result = service.process(
        entities=(hod_office,),

        events=(
            make_event(
                service.session_id,
                "User selected HOD Office "
                "as destination",
                (hod_office.id,),
            ),
        ),

        active_goal=goal,
    )

    print()
    print("CONTEXT UNDERSTANDING:")

    print(
        "  Active goal:",
        result.context.active_goal,
    )

    print(
        "  Destination entity ID:",
        result.context.active_goal.target_entity_id,
    )

    print(
        "  Destination:",
        hod_office.name,
    )

    # ==========================================================
    # TURN 2
    # ==========================================================

    print()
    print("USER:")
    print(
        '  "How far is that from here?"'
    )

    # IMPORTANT:
    # We intentionally DO NOT pass "HOD Office".
    #
    # Context Understanding receives only:
    #
    #     "that"
    #
    # and must resolve it using the previous context.

    reference = make_reference(
        "that"
    )

    result = service.process(
        references=(reference,),
    )

    print()
    print("SEMANTIC INPUT:")
    print(
        "  Reference:",
        reference.text,
    )

    print()
    print("CONTEXT UNDERSTANDING:")

    if result.resolutions:

        resolution = result.resolutions[0]

        print(
            "  Reference:",
            reference.text,
        )

        print(
            "  Resolved entity:",
            (
                resolution.resolved_entity.name
                if resolution.resolved_entity
                else None
            ),
        )

        print(
            "  Resolution confidence:",
            f"{resolution.confidence:.2f}",
        )

        print(
            "  Resolution status:",
            result.context.resolution_status.value,
        )

        if resolution.resolved_entity:

            resolved_entity = (
                resolution.resolved_entity
            )

            print()
            print(
                "  ✓ 'that' refers to:",
                resolved_entity.name,
            )

    else:

        print(
            "  No contextual resolution found."
        )

    # ==========================================================
    # SIMULATED NAVIGATION RESPONSE
    # ==========================================================

    print()
    print("=" * 70)
    print("       NAVIGATION MODULE")
    print("=" * 70)

    if (
        result.resolutions
        and result.resolutions[0].resolved_entity
    ):

        destination = (
            result.resolutions[0]
            .resolved_entity
        )

        # Simulated navigation output.
        #
        # In the actual system this number will come
        # from Team 2's navigation/path-planning module.

        simulated_distance = 85

        print(
            "  Destination:",
            destination.name,
        )

        print(
            "  Distance from current location:",
            f"{simulated_distance} metres",
        )

        print()
        print(
            "SYSTEM RESPONSE:"
        )

        print(
            f'  "The {destination.name} '
            f'is {simulated_distance} metres '
            f'from your current location."'
        )

    print()
    print("=" * 70)
    print("DEMO COMPLETE")
    print("=" * 70)


if __name__ == "__main__":
    main()