import pytest

from assistive.commands import CommandRouter
from assistive.context_bridge import ContextBridge

R = CommandRouter()


@pytest.mark.parametrize("text,intent,dest", [
    ("ਮੈਨੂੰ ਲਿਫਟ ਤੱਕ ਲੈ ਚੱਲੋ।", "navigate", "lift"),
    ("Reception ਲੈ ਚੱਲੋ।", "navigate", "reception"),
    ("Lab 3 ਲੈ ਜਾਓ ਮੈਨੂੰ।", "navigate", "lab 3"),
    ("ਲੈਬ 3 ਲੈ ਜਾਓ ਮੈਨੂੰ।", "navigate", "lab 3"),
    ("Lab tinn lai jao mainu.", "navigate", "lab 3"),
    ("Mainu lift tak lai challo.", "navigate", "lift"),
    ("HOD ਦਾ ਦਫ਼ਤਰ ਕਿੱਥੇ ਆ?", "navigate", "hod office"),
    ("ਐੱਚ.ਓ.ਡੀ. ਦਾ ਦਫ਼ਤਰ ਕਿੱਥੇ ਆ?", "navigate", "hod office"),
    ("ਮੈਂ reception 'ਤੇ ਜਾਣਾ ਆ, ਕਿੱਥੋਂ ਜਾਵਾਂ?", "navigate", "reception"),
    ("ਮੈਂ ਕਿੱਥੇ ਹਾਂ?", "where_am_i", None),
    ("ਰੁਕੋ।", "stop", None),
    ("ਦੁਬਾਰਾ ਦੱਸੋ।", "repeat", None),
])
def test_real_sarvam_transcripts(text, intent, dest):
    p = R.parse(text)
    assert p.intent == intent and p.destination == dest


@pytest.mark.parametrize("text", [
    "ਮੇਰੇ ਅੱਗੇ ਕੋਈ ਖੜ੍ਹਾ ਹੈ।", "ਮੈਂ ਇੱਥੇ ਕਿਸੇ ਨੂੰ ਜਾਣਦੀ ਹਾਂ।", "ਅੱਗੇ ਜਾਣਾ safe ਹੈ?",
    "ਮੈਨੂੰ ਦੱਸ ਅੱਗੋਂ ਕਿੱਥੋਂ ਮੁੜਨਾ?", "ਇੱਥੇ ਕੀ ਹੋਣ ਡਿਆ?", "ਮੇਰੇ ਅੱਗੇ ਕੁਝ ਹੈ।",
])
def test_non_commands_are_never_navigation(text):
    assert R.parse(text).intent not in ("navigate", "stop", "repeat", "where_am_i")


def test_english_unchanged():
    assert R.parse("take me to lab 3").intent == "navigate"
    assert R.parse("stop").intent == "stop"


def test_back_and_there_variants_reach_the_bridge():
    b = ContextBridge()
    b.register_place("lab3", "Lab 3"); b.register_place("rec", "Reception")
    b.on_destination("lab3", origin_node="rec")
    assert b.interpret("ਵਾਪਿਸ ਲੈ ਚੱਲ।").node_id == "rec"
    assert b.interpret("ਮੈਨੂੰ ਉੱਥੇ ਲੈ ਜਾ।").node_id == "lab3"