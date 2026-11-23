from application.navigation_controller import NavigationController


def make(monkeypatch, answers):
    # avoid touching a real camera / OpenCV window
    monkeypatch.setattr("application.navigation_controller.Camera", lambda: object())
    monkeypatch.setattr("application.navigation_controller.AprilTagDetector", lambda: object())
    it = iter(answers)
    monkeypatch.setattr("builtins.input", lambda *_: next(it))
    return NavigationController("TIET", "csed", maps_root="navigation/maps")


def test_typed_name_is_resolved_to_node_id(monkeypatch):
    c = make(monkeypatch, ["computer lab one"])
    c.ask_destination()
    assert c.destination == "lab1"


def test_unknown_then_ambiguous_then_pick(monkeypatch, capsys):
    c = make(monkeypatch, ["gymnasium", "washroom", "3"])
    c.ask_destination()
    assert c.destination == "boys_washroom_ff"
    assert "Unknown place" in capsys.readouterr().out
