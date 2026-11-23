from pathlib import Path

import pytest

from navigation.planner.dijkstra import DijkstraPlanner
from navigation.planner.graph_loader import GraphLoader


MAPS = Path("navigation/maps")


def build_graph():

    loader = GraphLoader(MAPS)

    return loader.load_building(
        campus="TIET",
        building="csed",
    )


def test_same_start_and_destination():

    planner = DijkstraPlanner()

    graph = build_graph()

    route = planner.find_path(
        graph,
        "entrance",
        "entrance",
    )

    assert len(route.nodes) == 1
    assert route.nodes[0].id == "entrance"
    assert route.total_distance == 0


def test_invalid_start_node():

    planner = DijkstraPlanner()

    graph = build_graph()

    with pytest.raises(ValueError):

        planner.find_path(
            graph,
            "invalid_node",
            "hod_office",
        )


def test_invalid_destination_node():

    planner = DijkstraPlanner()

    graph = build_graph()

    with pytest.raises(ValueError):

        planner.find_path(
            graph,
            "entrance",
            "invalid_node",
        )


def test_route_exists():

    planner = DijkstraPlanner()

    graph = build_graph()

    route = planner.find_path(
        graph,
        "entrance",
        "hod_office",
    )

    assert route is not None
    assert len(route.nodes) > 0


def test_multifloor_route():

    planner = DijkstraPlanner()

    graph = build_graph()

    route = planner.find_path(
        graph,
        "entrance",
        "hod_office",
    )

    floors = {node.floor for node in route.nodes}

    assert 0 in floors
    assert 1 in floors


def test_route_starts_correctly():

    planner = DijkstraPlanner()

    graph = build_graph()

    route = planner.find_path(
        graph,
        "entrance",
        "hod_office",
    )

    assert route.nodes[0].id == "entrance"


def test_route_ends_correctly():

    planner = DijkstraPlanner()

    graph = build_graph()

    route = planner.find_path(
        graph,
        "entrance",
        "hod_office",
    )

    assert route.nodes[-1].id == "hod_office"


def test_route_has_positive_eta():

    planner = DijkstraPlanner()

    graph = build_graph()

    route = planner.find_path(
        graph,
        "entrance",
        "hod_office",
    )

    assert route.estimated_time > 0


def test_route_has_positive_distance():

    planner = DijkstraPlanner()

    graph = build_graph()

    route = planner.find_path(
        graph,
        "entrance",
        "hod_office",
    )

    assert route.total_distance > 0