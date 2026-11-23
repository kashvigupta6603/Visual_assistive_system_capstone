from navigation.config import NavigationConfig
from navigation.localization.tracker import Tracker
from navigation.models import Node
from navigation.models import Pose


def build_pose(
    node_id: str = "entrance",
    floor: int = 0,
) -> Pose:

    node = Node(
        id=node_id,
        name=node_id,
        floor=floor,
        x=0.0,
        y=0.0,
        node_type="corridor",
    )

    return Pose(
        node=node,
        floor=floor,
        x=node.x,
        y=node.y,
        heading=90.0,
        confidence=1.0,
    )


def test_initial_state():

    tracker = Tracker()

    assert tracker.current_pose is None
    assert tracker.has_pose() is False


def test_first_update():

    tracker = Tracker()

    pose = build_pose()

    result = tracker.update(pose)

    assert result == pose
    assert tracker.current_pose == pose
    assert tracker.has_pose() is True


def test_multiple_updates():

    tracker = Tracker()

    pose1 = build_pose("entrance")
    pose2 = build_pose("reception")

    tracker.update(pose1)
    tracker.update(pose2)

    assert tracker.current_pose == pose2


def test_reset():

    tracker = Tracker()

    tracker.update(build_pose())

    tracker.reset()

    assert tracker.current_pose is None
    assert tracker.has_pose() is False


def test_update_returns_pose():

    tracker = Tracker()

    pose = build_pose()

    returned = tracker.update(pose)

    assert returned is pose