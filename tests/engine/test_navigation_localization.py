from pathlib import Path

from navigation.config import NavigationConfig
from navigation.engine.navigation_engine import NavigationEngine
from navigation.engine.navigation_state import NavigationState
from navigation.localization.localization_engine import LocalizationEngine
from navigation.planner.dijkstra import DijkstraPlanner
from navigation.planner.graph_loader import GraphLoader


MAPS = Path("navigation/maps")
APRILTAGS = MAPS / "TIET" / "csed" / "apriltags.json"


def build_engine():

    loader = GraphLoader(MAPS)

    graph = loader.load_building(
        campus="TIET",
        building="csed",
    )

    planner = DijkstraPlanner()

    localization = LocalizationEngine(
        apriltag_file=APRILTAGS,
        graph=graph,
    )

    return NavigationEngine(
        graph=graph,
        planner=planner,
        localization=localization,
        config=NavigationConfig(),
    )


def test_update_localization():

    engine = build_engine()

    engine.start_navigation(
        "entrance",
        "hod_office",
    )

    pose = engine.update_localization(
        [1]
    )

    assert pose is not None
    assert engine.session.pose == pose


def test_destination_not_reached_initially():

    engine = build_engine()

    engine.start_navigation(
        "entrance",
        "hod_office",
    )

    engine.update_localization([1])

    assert engine.destination_reached() is False


def test_should_not_reroute_on_route():

    engine = build_engine()

    engine.start_navigation(
        "entrance",
        "hod_office",
    )

    engine.update_localization([1])

    assert engine.should_reroute() is False


def test_instruction_available_after_localization():

    engine = build_engine()

    engine.start_navigation(
        "entrance",
        "hod_office",
    )

    engine.update_localization([1])

    assert engine.current_instruction() is not None