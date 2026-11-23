"""End-to-end behaviour of AssistiveSystem (no camera, no models)."""
import pytest

from assistive.config import AssistiveConfig
from assistive.service import AssistiveSystem

HOD_TAGS = [1, 2, 3, 6, 10, 13, 15, 16]


def say(system, text):
    return system.handle_command(text)


def speeches(r):
    return [e["text"] for e in r["events"] if e["kind"] == "speech"]


def test_command_before_localization_waits_then_starts_on_first_tag(system):
    r = say(system, "take me to the HOD office")
    assert r["ok"] and r["data"]["awaiting_localization"]
    assert system.state()["navigation"]["pending_destination"] == "hod_office"

    r = system.simulate_tag(1)
    text = " ".join(e["text"] for e in r["events"])
    assert "(simulated)" in text and "Route to HOD Office" in text
    assert system.state()["navigation"]["state"] == "navigating"


def test_walk_whole_route_ends_in_arrival(system):
    system.simulate_tag(1)
    r = say(system, "take me to the hod office")
    assert r["ok"] and "Route to HOD Office" in r["message"] and "change floors" in r["message"]
    last = None
    for t in HOD_TAGS[1:]:
        last = system.simulate_tag(t)
    assert system.state()["navigation"]["state"] == "arrived"
    assert any("arrived at HOD Office" in e["text"] for e in last["events"])


def test_ambiguous_destination_asks_then_accepts_number(system):
    system.simulate_tag(2)
    r = say(system, "washroom")
    assert r["needs_clarification"] and len(r["candidates"]) == 4
    r = say(system, "2")
    assert r["ok"] and "Girls Washroom" in r["message"]
    assert system.state()["navigation"]["destination"]["id"] == "girls_washroom_gf"


def test_ambiguous_choice_by_name_and_bad_number(system):
    system.simulate_tag(2)
    say(system, "washroom")
    assert not say(system, "9")["ok"]
    r = say(system, "boys washroom first floor")
    assert r["ok"] and system.state()["navigation"]["destination"]["id"] == "boys_washroom_ff"


def test_unknown_destination_is_rejected_with_suggestion(system):
    system.simulate_tag(1)
    r = say(system, "take me to the principal office")
    assert not r["ok"] and "HOD Office" in r["message"]
    assert system.state()["navigation"]["state"] == "idle"


def test_unreachable_destination_reports_failure(system):
    for edges in system.graph.adjacency.values():
        for e in edges:
            if "hod_office" in (e.source, e.destination):
                e.is_blocked = True
    system.simulate_tag(1)
    r = say(system, "take me to hod office")
    assert not r["ok"] and "cannot find a route" in r["message"]


def test_already_there(system):
    system.simulate_tag(2)
    assert "already at Reception" in say(system, "take me to reception")["message"]


def test_leaving_the_route_triggers_reroute(system):
    system.simulate_tag(1)
    say(system, "take me to the hod office")
    system.simulate_tag(2)                      # reception: on the route
    r = system.simulate_tag(4)                  # cafe: 2 hops away, off the route
    assert any("left the planned route" in e["text"] for e in r["events"])
    assert system.state()["navigation"]["reroutes"] == 1


def test_stop_keeps_position_so_next_request_starts_at_once(system):
    system.simulate_tag(1)
    say(system, "take me to lab 3")
    assert say(system, "stop")["message"] == "Navigation stopped."
    assert system.state()["localization"]["state"] == "fresh"
    r = say(system, "take me to reception")
    assert r["ok"] and "Route to Reception" in r["message"]


def test_stop_with_nothing_running(system):
    assert say(system, "stop")["message"] == "Nothing is running."


def test_where_am_i_and_repeat(system):
    assert not say(system, "where am i")["ok"]
    system.simulate_tag(3)
    assert "Academic Corridor" in say(system, "where am i")["message"]
    assert not say(system, "repeat")["ok"]
    say(system, "take me to lab 2")
    assert "Computer Lab 2" in say(system, "repeat")["message"]


def test_stale_pose_is_flagged_and_lost_pose_blocks_directions(system, clock):
    system.simulate_tag(1)
    say(system, "take me to the hod office")

    clock.advance(12)                                       # > 8 s: stale
    r = say(system, "repeat")
    assert r["ok"] and "may be out of date" in r["message"]
    assert "last confirmed" in say(system, "where am i")["message"]

    clock.advance(30)                                       # > 30 s: lost
    r = say(system, "repeat")
    assert not r["ok"] and "lost your position" in r["message"]
    ev = system.events_since(0)
    urgent = [e for e in ev if e["priority"] == "urgent" and "lost your position" in e["text"]]
    assert len(urgent) == 1, "the loss must be announced exactly once"
    system.state(); system.state()
    assert len([e for e in system.events_since(0) if "lost your position" in e["text"] and e["priority"] == "urgent"]) == 1

    r = system.simulate_tag(2)                              # re-found
    assert system.state()["localization"]["state"] == "fresh"


def test_start_with_stale_pose_adds_caveat_and_lost_pose_waits(system, clock):
    system.simulate_tag(1)
    clock.advance(12)
    r = say(system, "take me to reception")
    assert "last confirmed" in r["message"]
    system.stop = None
    clock.advance(60)
    r = say(system, "take me to lab 1")
    assert r["data"].get("awaiting_localization") and "lost your position" in r["message"]


def test_simulation_can_be_disabled(clock):
    cfg = AssistiveConfig(); cfg.mode = "lite"; cfg.allow_simulation = False
    s = AssistiveSystem(cfg, clock=clock)
    r = s.simulate_tag(1)
    assert not r["ok"] and r["error"] == "simulation_disabled"


def test_unknown_simulated_tag_rejected(system):
    assert system.simulate_tag(999)["error"] == "unknown_tag"


def test_unrecognised_text_is_explicit(system):
    r = say(system, "blah blah")
    assert not r["ok"] and r["intent"] == "unknown"


def test_scene_question_without_models_says_so(system):
    r = say(system, "what is around me")
    assert "not running" in r["message"]
