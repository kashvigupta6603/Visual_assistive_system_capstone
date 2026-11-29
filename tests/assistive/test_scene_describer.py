from types import SimpleNamespace

from assistive.llm_intent import LLMIntent
from assistive.scene_describer import SceneDescriber, lang_of, violates

FACTS = {"objects": [{"label": "chair", "position": "left", "distance": "close"}], "text": "", "people": []}


def describer(reply=None, exc=None):
    calls = []

    def fn(**kw):
        calls.append(kw)
        if exc:
            raise exc
        return SimpleNamespace(choices=[SimpleNamespace(message=SimpleNamespace(content=reply))])

    llm = LLMIntent(client=SimpleNamespace(chat=SimpleNamespace(completions=fn)))
    d = SceneDescriber(llm)
    d.calls = calls
    return d


def test_grounded_answer_accepted_and_language_sent():
    d = describer("ਤੁਹਾਡੇ ਖੱਬੇ ਪਾਸੇ ਇੱਕ chair ਨੇੜੇ ਹੈ।")
    out = d.describe("ਮੇਰੇ ਸਾਹਮਣੇ ਕੀ ਪਿਆ?", "scene_description", None, FACTS)
    assert out and "chair" in out
    assert '"reply_language": "pa"' in d.calls[0]["messages"][1]["content"]


def test_invented_object_is_rejected():
    d = describer("There is a chair on your left and a door ahead.")
    assert d.describe("what is around me", "scene_description", None, FACTS, "en") is None
    assert d.last_error.startswith("guard:invented")


def test_claims_of_safety_are_rejected_in_english_and_punjabi():
    assert violates("The way ahead is clear.", FACTS)
    assert violates("Everything is safe.", FACTS)
    assert violates("ਰਸਤਾ ਖਾਲੀ ਹੈ", FACTS)
    assert violates("There is a chair on your left.", FACTS) is None


def test_people_fact_allows_person_word():
    f = {"objects": [], "text": "", "people": [{"name": "Amrit"}]}
    assert violates("Amrit, a person, is ahead.", f) is None


def test_failures_return_none():
    assert describer(exc=TimeoutError("t")).describe("x", "scene_description", None, FACTS) is None
    assert describer(reply="").describe("x", "scene_description", None, FACTS) is None
    assert SceneDescriber(LLMIntent(env={})).describe("x", "scene_description", None, FACTS) is None


def test_lang_of():
    assert lang_of("ਮੇਰੇ ਅੱਗੇ ਕੀ") == "pa" and lang_of("आगे क्या") == "hi" and lang_of("what") == "en"