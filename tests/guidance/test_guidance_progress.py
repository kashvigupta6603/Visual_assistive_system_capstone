from navigation.engine.navigation_engine import NavigationEngine
from navigation.guidance.instruction_generator import InstructionGenerator
from navigation.localization.localization_engine import LocalizationEngine
from navigation.planner.dijkstra import DijkstraPlanner
from navigation.planner.graph_loader import GraphLoader

TAGS = "navigation/maps/tiet/csed/apriltags.json"
TAG_OF = {"entrance": 1, "reception": 2, "corridor": 3, "lab2": 6, "lift_g": 10,
          "lift_1": 13, "corridor_ff": 15, "hod_office": 16}


def build():
    g = GraphLoader("navigation/maps").load_building("TIET", "csed")
    return g, NavigationEngine(g, DijkstraPlanner(), LocalizationEngine(TAGS, g))


def test_instruction_follows_user_along_whole_route_and_arrives():
    g, eng = build()
    fired, arrived = [], []
    eng.events.instruction_changed.subscribe(fired.append)
    eng.events.arrived.subscribe(arrived.append)
    route = eng.start_navigation("entrance", "hod_office")
    texts = []
    for n in route.nodes:
        eng.update_localization([TAG_OF[n.id]])
        texts.append(eng.current_instruction().text)
    assert len(set(texts)) == len(texts), "each node must show a different instruction"
    assert texts[-1].startswith("You have arrived at HOD Office")
    assert len(arrived) == 1 and eng.state.value == "arrived"
    assert len(fired) == len(route.nodes) - 1


def test_stepping_back_to_an_earlier_node_goes_back_to_its_instruction():
    g, eng = build()
    route = eng.start_navigation("entrance", "hod_office")
    for n in route.nodes[:4]:
        eng.update_localization([TAG_OF[n.id]])
    after_four = eng.current_instruction().text
    eng.update_localization([TAG_OF["reception"]])
    assert eng.current_instruction().text != after_four


def test_same_floor_lift_and_stairs_edges_do_not_say_change_floor():
    g, eng = build()
    route = DijkstraPlanner().find_path(g, "lab2", "corridor_ff")
    ins = InstructionGenerator.generate(g, route)
    to_lift = next(i for i in ins if i.next_node.id == "lift_g")
    assert "Floor" not in to_lift.text and "lift" in to_lift.text.lower()
    ride = next(i for i in ins if i.current_node.id == "lift_g")
    assert ride.text == "Take the lift to Floor 1."
    out = next(i for i in ins if i.current_node.id == "lift_1")
    assert "lift to" not in out.text.lower()


def test_stop_can_keep_localization():
    g, eng = build()
    eng.start_navigation("entrance", "hod_office")
    eng.update_localization([1])
    eng.stop_navigation(reset_localization=False)
    assert eng._localization.current_pose is not None
    eng.stop_navigation()
    assert eng._localization.current_pose is None
