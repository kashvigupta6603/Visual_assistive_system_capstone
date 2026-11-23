"""
Tests for multi-floor navigation.
"""

from pathlib import Path

from navigation.planner.graph_loader import GraphLoader
from navigation.planner.dijkstra import DijkstraPlanner


def test_load_multifloor_building():

    maps_directory = (
        Path(__file__).parents[2]
        / "navigation"
        / "maps"
    )

    loader = GraphLoader(maps_directory)

    graph = loader.load_building(
        campus="TIET",
        building="csed",
    )

    # -----------------------
    # Nodes from both floors
    # -----------------------

    assert "entrance" in graph.nodes
    assert "lift_g" in graph.nodes
    assert "lift_1" in graph.nodes
    assert "stairs_a_g" in graph.nodes
    assert "stairs_a_1" in graph.nodes
    assert "hod_office" in graph.nodes

    # -----------------------
    # Vertical edge exists
    # -----------------------

    lift_found = False

    for edge in graph.edges:
        if (
            edge.source == "lift_g"
            and edge.destination == "lift_1"
        ):
            lift_found = True

    assert lift_found


def test_dijkstra_route_across_floors():

    maps_directory = (
        Path(__file__).parents[2]
        / "navigation"
        / "maps"
    )

    loader = GraphLoader(maps_directory)

    graph = loader.load_building(
        campus="TIET",
        building="csed",
    )

    planner = DijkstraPlanner()

    route = planner.find_path(
        graph,
        start="entrance",
        goal="hod_office",
    )

    # -----------------------
    # Route validity
    # -----------------------

    assert route is not None
    assert len(route.nodes) > 0

    assert route.nodes[0].id == "entrance"
    assert route.nodes[-1].id == "hod_office"

    # -----------------------
    # Multi-floor traversal
    # -----------------------

    node_ids = [node.id for node in route.nodes]

    assert "lift_g" in node_ids
    assert "lift_1" in node_ids

    # -----------------------
    # Distance & ETA
    # -----------------------

    assert route.total_distance > 0
    assert route.estimated_time > 0