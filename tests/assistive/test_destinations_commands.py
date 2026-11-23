import pytest

from assistive.commands import CommandRouter
from navigation.destinations import DestinationResolver
from navigation.planner.graph_loader import GraphLoader


@pytest.fixture(scope="module")
def resolver():
    return DestinationResolver(GraphLoader("navigation/maps").load_building("TIET", "csed"))


@pytest.mark.parametrize("query,node", [
    ("lab 1", "lab1"), ("computer lab one", "lab1"), ("the HOD's office", "hod_office"),
    ("coffee shop", "csed_cafe"), ("entrence", "entrance"), ("lift first floor", "lift_1"),
    ("boys washroom first floor", "boys_washroom_ff"), ("lab3", "lab3"), ("hod_office", "hod_office"),
])
def test_resolves(resolver, query, node):
    r = resolver.resolve(query)
    assert r.status == "resolved" and r.node_id == node


def test_ambiguous_returns_all_candidates(resolver):
    r = resolver.resolve("washroom")
    assert r.status == "ambiguous"
    assert {c.node_id for c in r.candidates} == {
        "boys_washroom_gf", "girls_washroom_gf", "boys_washroom_ff", "girls_washroom_ff"}


def test_current_floor_breaks_exact_ties_only(resolver):
    assert resolver.resolve("lift", current_floor=1).node_id == "lift_1"
    assert resolver.resolve("washroom", current_floor=1).status == "ambiguous"


def test_unknown_gives_suggestion_not_a_guess(resolver):
    r = resolver.resolve("principal office")
    assert r.status == "unknown" and r.node_id is None
    assert [c.node_id for c in r.suggestions] == ["hod_office"]
    assert resolver.resolve("library").status == "unknown"


def test_floor_with_no_match_is_unknown(resolver):
    assert resolver.resolve("hod office ground floor").status in {"unknown"}


@pytest.mark.parametrize("text,intent", [
    ("take me to lab 3", "navigate"), ("I want to go to the cafe", "navigate"),
    ("where is the lift", "navigate"), ("lab 1 le chalo", "navigate"),
    ("stop", "stop"), ("cancel navigation", "stop"), ("repeat", "repeat"),
    ("where am I", "where_am_i"), ("2", "choose"), ("hello there", "unknown"),
    ("what's around me", "scene"), ("is there a chair in front of me", "scene"),
])
def test_router_intents(text, intent):
    assert CommandRouter().parse(text).intent == intent


def test_router_extracts_destination_and_scene_target():
    r = CommandRouter()
    assert r.parse("Navigate to the HOD office please").destination == "the hod office"
    s = r.parse("is there a chair in front of me").scene
    assert s["intent"] == "object_presence" and s["target_object"] == "chair"
