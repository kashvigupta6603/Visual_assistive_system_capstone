from pathlib import Path

from navigation.config import NavigationConfig
from navigation.engine.navigation_engine import NavigationEngine
from navigation.engine.navigation_state import NavigationState
from navigation.localization.localization_engine import LocalizationEngine
from navigation.planner.dijkstra import DijkstraPlanner
from navigation.planner.graph_loader import GraphLoader


MAPS_DIRECTORY = Path("navigation/maps")
APRILTAG_FILE = (
    MAPS_DIRECTORY
    / "TIET"
    / "csed"
    / "apriltags.json"
)


def build_engine() -> NavigationEngine:
    loader = GraphLoader(MAPS_DIRECTORY)

    graph = loader.load_building(
        campus="TIET",
        building="csed",
    )

    planner = DijkstraPlanner()

    localization = LocalizationEngine(
        apriltag_file=APRILTAG_FILE,
        graph=graph,
    )

    engine = NavigationEngine(
        graph=graph,
        planner=planner,
        localization=localization,
        config=NavigationConfig(),
    )

    return engine


# ---------------------------------------------------------------------
# Navigation Start
# ---------------------------------------------------------------------


def test_start_navigation():

    engine = build_engine()

    route = engine.start_navigation(
        start="entrance",
        destination="hod_office",
    )

    assert route is not None
    assert engine.session is not None
    assert engine.state == NavigationState.NAVIGATING
    assert engine.session.route == route
    assert engine.session.destination == "hod_office"
    assert len(route.nodes) > 0


# ---------------------------------------------------------------------
# Events
# ---------------------------------------------------------------------


def test_navigation_started_event():

    engine = build_engine()

    events = []

    engine.events.navigation_started.subscribe(
        lambda route: events.append(route)
    )

    route = engine.start_navigation(
        "entrance",
        "hod_office",
    )

    assert len(events) == 1
    assert events[0] == route


def test_navigation_stopped_event():

    engine = build_engine()

    fired = []

    engine.events.navigation_stopped.subscribe(
        lambda: fired.append(True)
    )

    engine.start_navigation(
        "entrance",
        "hod_office",
    )

    engine.stop_navigation()

    assert fired == [True]


def test_navigation_reset_event():

    engine = build_engine()

    fired = []

    engine.events.navigation_reset.subscribe(
        lambda: fired.append(True)
    )

    engine.start_navigation(
        "entrance",
        "hod_office",
    )

    engine.reset()

    assert fired == [True]


# ---------------------------------------------------------------------
# Stop Navigation
# ---------------------------------------------------------------------


def test_stop_navigation():

    engine = build_engine()

    engine.start_navigation(
        "entrance",
        "hod_office",
    )

    engine.stop_navigation()

    assert engine.state == NavigationState.CANCELLED


# ---------------------------------------------------------------------
# Reset Navigation
# ---------------------------------------------------------------------


def test_reset_navigation():

    engine = build_engine()

    engine.start_navigation(
        "entrance",
        "hod_office",
    )

    engine.reset()

    assert engine.session is None
    assert engine.state == NavigationState.IDLE


# ---------------------------------------------------------------------
# Current Instruction
# ---------------------------------------------------------------------


def test_current_instruction_exists():

    engine = build_engine()

    engine.start_navigation(
        "entrance",
        "hod_office",
    )

    instruction = engine.current_instruction()

    assert instruction is not None


# ---------------------------------------------------------------------
# Next Instruction
# ---------------------------------------------------------------------


def test_next_instruction():

    engine = build_engine()

    engine.start_navigation(
        "entrance",
        "hod_office",
    )

    first = engine.current_instruction()
    second = engine.next_instruction()

    assert first is not None
    assert second is not None