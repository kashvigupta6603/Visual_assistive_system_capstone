from types import SimpleNamespace

from assistive.context_bridge import ContextBridge, norm


class Clock:
    def __init__(self): self.t = 0.0
    def __call__(self): return self.t


def make(**kw):
    c = Clock()
    b = ContextBridge(clock=c, **kw)
    b.register_place("lab3", "Computer Lab 3", ["lab three", "ਲੈਬ 3"], 1)
    b.register_place("reception", "Reception", ["front desk"], 0)
    b.register_place("hod", "HOD Office", [], 0)
    return b, c


def test_norm_keeps_indic_marks():
    assert norm("ਲੈਬ") == "ਲੈਬ" and norm("वापस") == "वापस"
    assert norm("  Take me, BACK! ") == "take me back"


def test_there_uses_active_goal_without_confirmation():
    b, _ = make()
    b.on_location("reception")
    b.on_destination("lab3", origin_node="reception")
    r = b.interpret("take me there")
    assert (r.kind, r.node_id, r.needs_confirmation, r.via) == ("place", "lab3", False, "context")


def test_there_after_arrival_asks_confirmation():
    b, _ = make()
    b.on_location("reception")
    b.on_destination("lab3", origin_node="reception")
    b.on_arrived()
    r = b.interpret("take me there again")
    assert r.node_id == "lab3" and r.needs_confirmation


def test_back_goes_to_origin_current_and_finished_trip():
    b, _ = make()
    b.on_location("reception")
    b.on_destination("lab3", origin_node="reception")
    assert b.interpret("take me back").node_id == "reception"
    b.on_arrived()
    assert b.interpret("go back").node_id == "reception"


def test_hindi_punjabi_references():
    b, _ = make()
    b.on_destination("lab3", origin_node="reception")
    assert b.interpret("वापस").node_id == "reception"
    assert b.interpret("ਵਾਪਸ").node_id == "reception"
    assert b.interpret("wapas").node_id == "reception"
    assert b.interpret("wahan").node_id == "lab3"
    assert b.interpret("ਉੱਥੇ").node_id == "lab3"


def test_nothing_remembered_returns_none_never_a_guess():
    b, _ = make()
    for t in ("take me there", "take me back", "my usual place"):
        assert b.interpret(t).kind == "none"


def test_usual_needs_three_visits_and_no_tie():
    b, _ = make()
    for _ in range(2):
        b.on_destination("lab3", origin_node="reception"); b.on_arrived()
    assert b.interpret("my usual place").kind == "none"
    b.on_destination("lab3", origin_node="reception"); b.on_arrived()
    r = b.interpret("my usual place")
    assert r.node_id == "lab3" and r.needs_confirmation
    for _ in range(3):
        b.on_destination("hod", origin_node="reception"); b.on_arrived()
    assert b.interpret("my usual place").kind == "none"      # 3 vs 3 tie


def test_existential_questions_are_never_hijacked():
    b, _ = make()
    b.on_destination("lab3", origin_node="reception")
    for t in ("is there a chair there", "is there a door", "is there anything back there",
              "take me to the library", "where is it going back"):
        assert b.interpret(t).kind == "none", t


def test_unknown_place_is_never_registered_or_returned():
    b, _ = make()
    b.on_destination("narnia", origin_node="reception")
    assert b.interpret("take me there").kind == "none"
    assert b.frequent_destinations() == []


def test_cancel_clears_goal_but_back_still_works():
    b, _ = make()
    b.on_location("reception")
    b.on_destination("lab3", origin_node="reception")
    b.on_cancelled()
    assert b.interpret("take me there").needs_confirmation
    assert b.interpret("take me back").node_id == "reception"


def test_object_reference_prefers_mentioned_then_nearest_with_ttl():
    b, c = make()
    d = lambda l, dist: SimpleNamespace(label=l, position="center", distance=dist,
                                        distance_m=None, confidence=0.9)
    b.on_detections([d("chair", "far"), d("person", "very close")])
    assert b.is_object_reference("how far is it")
    assert b.resolve_object() == ("person", False)
    b.on_object_mentioned("chair")
    assert b.resolve_object()[0] == "chair"
    c.t = 20.0
    assert b.resolve_object() == (None, False)


def test_object_tie_is_flagged_ambiguous():
    b, _ = make()
    d = lambda l: {"label": l, "confidence": 0.9, "distance": "close", "position": "left"}
    b.on_detections([d("chair"), d("bench")])
    assert b.resolve_object()[1] is True


def test_save_and_load_roundtrip(tmp_path):
    b, _ = make()
    for _ in range(3):
        b.on_destination("lab3", origin_node="reception"); b.on_arrived()
    p = tmp_path / "ctx.json"
    b.save(p)
    assert "reception" not in p.read_text()       # counts + last destination only
    b2, _ = make()
    b2.load(p)
    assert b2.interpret("my usual place").node_id == "lab3"


def test_works_without_context_module(monkeypatch):
    import assistive.context_bridge as cb
    monkeypatch.setattr(cb, "_HAVE_CTX", False)
    b = cb.ContextBridge(service=None)
    b.register_place("lab3", "Lab 3"); b.register_place("reception", "Reception")
    b.on_destination("lab3", origin_node="reception")
    assert b.interpret("take me back").node_id == "reception"