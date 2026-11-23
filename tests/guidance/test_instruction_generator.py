"""
Tests for instruction generation.
"""

from pathlib import Path

from navigation.guidance.instruction_generator import InstructionGenerator
from navigation.planner.dijkstra import DijkstraPlanner
from navigation.planner.graph_loader import GraphLoader


def test_generate_multifloor_instructions():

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

    instructions = InstructionGenerator.generate(
        graph,
        route,
    )

    # ------------------------------------
    # Basic validation
    # ------------------------------------

    assert instructions is not None
    assert len(instructions) > 0

    # ------------------------------------
    # Last instruction is arrival
    # ------------------------------------

    assert instructions[-1].text == "You have arrived at HOD Office."

    # ------------------------------------
    # Lift instruction exists
    # ------------------------------------

    texts = [instruction.text for instruction in instructions]

    assert any(
        "Take the lift to Floor 1." == text
        for text in texts
    )

    # ------------------------------------
    # Route stored instructions
    # ------------------------------------

    assert route.instructions == instructions