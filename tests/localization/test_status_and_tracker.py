from navigation.config import NavigationConfig
from navigation.localization.localization_engine import LocalizationEngine
from navigation.localization.status import LocalizationState
from navigation.planner.graph_loader import GraphLoader

TAGS = "navigation/maps/tiet/csed/apriltags.json"


class Clock:
    t = 0.0
    def __call__(self): return self.t


def engine(clock):
    g = GraphLoader("navigation/maps").load_building("TIET", "csed")
    return LocalizationEngine(TAGS, g, NavigationConfig(), clock=clock)


def test_pose_goes_none_fresh_stale_lost():
    c = Clock(); e = engine(c)
    assert e.status().state == LocalizationState.NONE
    e.localize([1])
    assert e.status().state == LocalizationState.FRESH
    c.t = 9
    assert e.status().state == LocalizationState.STALE
    c.t = 31
    assert e.status().state == LocalizationState.LOST
    e.localize([1])
    assert e.status().state == LocalizationState.FRESH


def test_unknown_tag_never_raises_and_gives_no_pose():
    c = Clock(); e = engine(c)
    assert e.localize([999]) is None
    assert e.status().state == LocalizationState.NONE


def test_known_tag_chosen_when_unknown_one_comes_first():
    e = engine(Clock())
    assert e.localize([999, 3]).node.id == "corridor"


def test_graph_neighbour_far_in_metres_is_accepted_immediately():
    e = engine(Clock())
    e.localize([2])                 # reception
    assert e.localize([3]).node.id == "corridor"      # 5.7 m, but adjacent


def test_distant_jump_needs_confirmation():
    e = engine(Clock())
    e.localize([1])                 # entrance (0,0)
    far = 4                         # csed_cafe: not within 2 hops, 14 m away
    assert e.localize([far]).node.id == "entrance"
    assert e.localize([far]).node.id == "entrance"
    assert e.localize([far]).node.id == "csed_cafe"   # 3rd sighting accepted


def test_one_off_misread_does_not_move_the_user():
    e = engine(Clock())
    e.localize([1]); e.localize([4]); e.localize([1]); e.localize([4])
    assert e.current_pose.node.id == "entrance"       # confirmations were not consecutive
