from navigation.planner.graph_loader import GraphLoader
from assistive.config import ROOT
import json


def _graph():
    return GraphLoader(ROOT / "navigation" / "maps").load_building("TIET", "hostel_g")


def test_loads_all_nodes():
    g = _graph()
    for n in ("a_mirror305", "a_305", "a_stairs", "a_p01", "a_p13",
              "a_water_cooler", "a_washroom"):
        assert n in g.nodes


def test_tags_point_to_real_nodes():
    g = _graph()
    d = ROOT / "navigation" / "maps" / "TIET" / "hostel_g" / "apriltags.json"
    if not d.exists():
        d = ROOT / "navigation" / "maps" / "tiet" / "hostel_g" / "apriltags.json"
    tags = json.loads(d.read_text(encoding="utf-8"))["tags"]
    assert len(tags) == 15
    assert all(t["node"] in g.nodes for t in tags)