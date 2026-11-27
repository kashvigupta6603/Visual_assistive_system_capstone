from tests.assistive.conftest import jpeg, tag_image


def test_take_me_back_returns_to_start(system):
    system.process_frame(jpeg(tag_image(3)))               # at "corridor"
    system.handle_command("take me to lab 2")
    assert system.context.interpret("take me back").node_id == "corridor"
    r = system.handle_command("take me back")
    # the user has not moved, so "back" is correctly "already there"
    assert "already at" in r["message"].lower() and "corridor" in r["message"].lower()


def test_there_after_stop_asks_then_goes(system):
    system.process_frame(jpeg(tag_image(3)))
    system.handle_command("take me to lab 2")
    system.handle_command("stop")
    r = system.handle_command("take me there")
    assert r["needs_clarification"] is True
    system.handle_command("yes")
    assert system.state()["navigation"]["state"] == "navigating"


def test_there_with_no_history_is_not_a_route(system):
    r = system.handle_command("take me there")
    assert system.state()["navigation"]["state"] != "navigating"
    assert not r["data"].get("destination")


def test_existential_question_not_hijacked(system):
    system.process_frame(jpeg(tag_image(3)))
    system.handle_command("take me to lab 2")
    r = system.handle_command("is there a chair there")
    assert r["intent"] != "navigate"