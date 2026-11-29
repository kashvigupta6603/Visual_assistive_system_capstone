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
    "ਇੱਥੇ ਕੀ ਹੋਣ ਡਿਆ?", "ਮੇਰੇ ਅੱਗੇ ਕੁਝ ਹੈ।",
])
def test_non_commands_are_never_navigation(text):
    assert R.parse(text).intent not in ("navigate", "stop", "repeat", "where_am_i")

@pytest.mark.parametrize("text", [
    "ਮੈਂ ਸੱਜੇ ਮੁੜਨਾ ਜਾਂ ਖੱਬੇ?", "ਹੁਣ ਮੈਂ ਸੱਜੇ ਮੁੜਨਾ ਜਾਂ ਖੱਬੇ?", "ਮੈਨੂੰ ਦੱਸ ਅੱਗੋਂ ਕਿੱਥੋਂ ਮੁੜਨਾ?",
    "ਖੱਬੇ ਜਾਂ ਸੱਜੇ ਮੁੜਾਂ",
])
def test_direction_questions_ask_for_current_instruction(text):
    assert R.parse(text).intent == "repeat"

def test_english_unchanged():
    assert R.parse("take me to lab 3").intent == "navigate"
    assert R.parse("stop").intent == "stop"


def test_back_and_there_variants_reach_the_bridge():
    b = ContextBridge()
    b.register_place("lab3", "Lab 3"); b.register_place("rec", "Reception")
    b.on_destination("lab3", origin_node="rec")
    assert b.interpret("ਵਾਪਿਸ ਲੈ ਚੱਲ।").node_id == "rec"
    assert b.interpret("ਮੈਨੂੰ ਉੱਥੇ ਲੈ ਜਾ।").node_id == "lab3"

@pytest.mark.parametrize("text,scene_intent", [
    ("ਮੇਰੇ ਸਾਹਮਣੇ ਕੀ ਪਿਆ?", "scene_description"),
    ("ਮੈਨੂੰ ਦੱਸ ਅੱਗੇ ਕੀ ਹੋ ਰਿਹਾ?", "scene_description"),
    ("ਮੇਰੇ ਸਾਹਮਣੇ ਕੌਣ ਖੜਾ?", "face_query"),
    ("ਮੇਰੇ ਅੱਗੇ ਕੋਈ ਖੜ੍ਹਾ ਹੈ।", "face_query"),
    ("ਕੀ ਸਾਹਮਣੇ ਕੁਰਸੀ ਹੈ?", "object_presence"),
    ("ਕੁਰਸੀ ਕਿੰਨੀ ਦੂਰ ਹੈ?", "distance_query"),
    ("ਇਹ ਕੀ ਲਿਖਿਆ ਹੈ?", "text_read"),
])
def test_punjabi_scene_questions(text, scene_intent):
    p = R.parse(text)
    assert p.intent == "scene" and p.scene["intent"] == scene_intent


def test_self_correction_takes_last_place():
    p = R.parse("ਮੈਨੂੰ lab ਲੈ ਚੱਲ, ਮੈਨੂੰ lab 3 ਲੈ ਚੱਲ।")
    assert p.intent == "navigate" and p.destination == "lab 3"

def test_garbled_or_vague_lines_stay_unknown():
    for text in ("ਇੱਥੇ ਸਭ ਕੀ ਕਰ ਕਰਦੇ ਪਏ ਆ?", "ਮੇਰੇ ਅੱਗੇ ਕੁਝ ਹੈ।", "ਮੈਨੂੰ ਦੱਸ ਅੱਗੇ ਕਿੱਥੋਂ ਜਾਣਾ?"):
        assert R.parse(text).intent == "unknown", text


@pytest.mark.parametrize("text", [
    "ਮੈਂ ਕਿਸੇ ਚੀਜ਼ 'ਚ ਟਕਰਾਉਣ ਵਾਲਾ?", "ਅੱਗੇ ਸਭ safe ਤਾਂ ਹੈ ਨਾ?", "ਅੱਗੇ ਜਾਣਾ ਸੇਫ ਹੈ?",
    "is it safe to go ahead", "is the path clear", "am I going to hit something",
])
def test_safety_questions(text):
    assert R.parse(text).intent == "safety"


def test_new_real_lines():
    assert R.parse("ਮੈਂ bathroom ਜਾਣਾ, ਇੱਥੋਂ ਕਿੰਨੀ ਦੂਰ ਹੈ?").destination == "bathroom"
    assert R.parse("ਮੈਨੂੰ ਸਮਝ ਨਹੀਂ ਆ ਰਿਹਾ ਮੈਂ ਕੀ ਕਰਾਂ।").intent == "repeat"
    assert R.parse("ਮੇਰੇ ਅੱਗੇ ਕੋਈ ਚੀਜ਼ ਪਈ ਹੈ।").scene["intent"] == "scene_description"