from assistive.risk import STOP
from tests.assistive.conftest import jpeg, tag_image


def test_idle_then_awaiting_localization_then_navigating(system):
    assert system.engine_state() == "idle"
    system.handle_command("take me to lab 2")
    assert system.engine_state() == "awaiting_localization"
    system.process_frame(jpeg(tag_image(3)))
    assert system.engine_state() == "navigating"


def test_risk_stop_pauses_and_clears(system):
    system.process_frame(jpeg(tag_image(3)))
    system.handle_command("take me to lab 2")
    system.risk._level = STOP
    assert system.engine_state() == "paused_by_risk"
    system.risk.reset()
    assert system.engine_state() == "navigating"


def test_clarification_and_stop(system):
    system.process_frame(jpeg(tag_image(3)))
    system._pending_choice = {"candidates": [{"node_id": "corridor"}], "expires": 1e12}
    assert system.engine_state() == "awaiting_clarification"
    system.handle_command("stop")
    assert system.engine_state() == "idle"


def test_state_is_in_api_snapshot(system):
    assert system.state()["engine"] == "idle"