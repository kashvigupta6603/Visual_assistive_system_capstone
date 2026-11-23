from pathlib import Path

from navigation.localization.pose_estimator import PoseEstimator
from navigation.localization.tag_database import TagDatabase
from navigation.planner.graph_loader import GraphLoader


MAPS = Path("navigation/maps")
APRILTAGS = MAPS / "TIET" / "csed" / "apriltags.json"


def build_estimator():

    loader = GraphLoader(MAPS)

    graph = loader.load_building(
        campus="TIET",
        building="csed",
    )

    database = TagDatabase(
        apriltag_file=APRILTAGS,
        graph=graph,
    )

    return PoseEstimator(database)


def test_estimate_pose():

    estimator = build_estimator()

    pose = estimator.estimate(1)

    assert pose is not None
    assert pose.node.id == "entrance"
    assert pose.floor == 0


def test_heading_preserved():

    estimator = build_estimator()

    pose = estimator.estimate(
        tag_id=1,
        heading=90.0,
    )

    assert pose.heading == 90.0


def test_confidence_preserved():

    estimator = build_estimator()

    pose = estimator.estimate(
        tag_id=1,
        confidence=0.75,
    )

    assert pose.confidence == 0.75


def test_estimate_from_node():

    estimator = build_estimator()

    pose = estimator.estimate_from_node(
        node_id="entrance",
        heading=180.0,
    )

    assert pose.node.id == "entrance"
    assert pose.heading == 180.0