"""Static checks on the map data so bad edits are caught before a demo."""
import json
import math

import pytest
from collections import deque
from pathlib import Path

from navigation.planner.graph_loader import GraphLoader

MAP = Path("navigation/maps/tiet/csed")


def graph():
    return GraphLoader("navigation/maps").load_building("TIET", "csed")


def test_every_tag_points_to_an_existing_node_on_the_right_floor():
    g = graph()
    for t in json.loads((MAP / "apriltags.json").read_text())["tags"]:
        assert t["node"] in g.nodes, t
        assert g.nodes[t["node"]].floor == t["floor"], t


def test_tag_ids_are_unique():
    ids = [t["id"] for t in json.loads((MAP / "apriltags.json").read_text())["tags"]]
    assert len(ids) == len(set(ids))


def test_alias_entries_reference_real_nodes():
    g = graph()
    for node_id in json.loads((MAP / "aliases.json").read_text())["aliases"]:
        assert node_id in g.nodes, f"aliases.json: unknown node {node_id}"


def test_all_nodes_reachable_from_entrance():
    g = graph()
    seen, q = {"entrance"}, deque(["entrance"])
    while q:
        for e in g.adjacency.get(q.popleft(), []):
            if e.destination not in seen:
                seen.add(e.destination); q.append(e.destination)
    assert seen == set(g.nodes), f"unreachable: {set(g.nodes) - seen}"


@pytest.mark.xfail(
    strict=True,
    reason="KNOWN MAP DATA ISSUE: lift_1 -> corridor_ff is 3 m but the node "
           "coordinates are 6.3 m apart. Needs an on-site measurement; the "
           "planner uses the edge distance, direction uses coordinates.",
)
def test_edge_length_roughly_matches_coordinates():
    g = graph()
    for e in g.edges:
        a, b = g.nodes[e.source], g.nodes[e.destination]
        if a.floor != b.floor:
            continue
        euclid = math.hypot(a.x - b.x, a.y - b.y)
        assert 0.5 * euclid <= e.distance <= 1.5 * euclid, (e.source, e.destination, e.distance, euclid)


def test_aliases_loaded_on_nodes_and_accessibility_flag_honoured():
    g = graph()
    assert "programming lab" in g.nodes["lab1"].aliases
    assert g.nodes["stairs_a_g"].accessible is False
