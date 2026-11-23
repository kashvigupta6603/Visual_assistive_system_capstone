from pathlib import Path

import pytest

from navigation.localization.tag_database import TagDatabase
from navigation.planner.graph_loader import GraphLoader


MAPS = Path("navigation/maps")
APRILTAGS = MAPS / "TIET" / "csed" / "apriltags.json"


def build_database():

    loader = GraphLoader(MAPS)

    graph = loader.load_building(
        campus="TIET",
        building="csed",
    )

    return TagDatabase(
        apriltag_file=APRILTAGS,
        graph=graph,
    )


def test_load_database():

    db = build_database()

    assert db.tag_exists(1)
    assert db.tag_exists(20)


def test_unknown_tag():

    db = build_database()

    assert not db.tag_exists(999)


def test_get_tag():

    db = build_database()

    tag = db.get_tag(1)

    assert tag["id"] == 1
    assert tag["node"] == "entrance"


def test_get_node():

    db = build_database()

    node = db.get_node(1)

    assert node.id == "entrance"


def test_get_floor():

    db = build_database()

    assert db.get_floor(1) == 0
    assert db.get_floor(16) == 1


def test_unknown_tag_exception():

    db = build_database()

    with pytest.raises(KeyError):
        db.get_tag(999)