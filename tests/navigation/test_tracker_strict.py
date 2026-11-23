from types import SimpleNamespace

from navigation.config import NavigationConfig
from navigation.localization.tracker import Tracker


def pose(node_id, floor=0, x=0.0, y=0.0):
    return SimpleNamespace(
        node=SimpleNamespace(id=node_id), floor=floor, x=x, y=y
    )


def line_hops(a, b):
    """Fake graph: n0 - n1 - n2 ... n9 in a line. None if > 2 hops."""
    d = abs(int(a[1:]) - int(b[1:]))
    return d if d <= 2 else None


def make(strict=True):
    cfg = NavigationConfig(strict_jump_filter=strict)
    return Tracker(config=cfg, clock=lambda: 0.0, hop_distance=line_hops)


def test_neighbour_accepted_at_once():
    t = make()
    t.update(pose("n0"))
    t.update(pose("n2"))  # 2 hops
    assert t.current_pose.node.id == "n2"


def test_far_node_needs_three_sightings():
    t = make()
    t.update(pose("n0"))
    t.update(pose("n7"))
    assert t.current_pose.node.id == "n0"
    t.update(pose("n7"))
    assert t.current_pose.node.id == "n0"
    t.update(pose("n7"))
    assert t.current_pose.node.id == "n7"


def test_other_floor_not_accepted_at_once_when_strict():
    t = make()
    t.update(pose("n0", floor=0))
    t.update(pose("n8", floor=1))
    assert t.current_pose.node.id == "n0"


def test_close_in_metres_but_far_in_graph_rejected_when_strict():
    t = make()
    t.update(pose("n0", x=0, y=0))
    t.update(pose("n6", x=3, y=0))  # 3 m apart, 6 hops
    assert t.current_pose.node.id == "n0"


def test_old_rule_accepts_it_when_strict_off():
    t = make(strict=False)
    t.update(pose("n0", x=0, y=0))
    t.update(pose("n6", x=3, y=0))
    assert t.current_pose.node.id == "n6"


def test_single_misread_then_real_tag_keeps_pose():
    t = make()
    t.update(pose("n0"))
    t.update(pose("n7"))   # one misread
    t.update(pose("n0"))   # real tag again: candidate dropped
    t.update(pose("n7"))
    t.update(pose("n7"))   # only 2 in a row after the reset
    assert t.current_pose.node.id == "n0"