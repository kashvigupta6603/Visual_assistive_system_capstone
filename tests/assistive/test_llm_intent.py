import json
from types import SimpleNamespace

from assistive.llm_intent import LLMIntent

CTX = {"places": [{"id": "lift_1", "name": "Lift", "aliases": []}, {"id": "reception", "name": "Reception", "aliases": []}],
       "location": "Corridor", "navigating": True, "instruction": "Turn left", "last_destination": None,
       "asking_confirmation": False}


class FakeClient:
    def __init__(self, content=None, exc=None):
        self.calls = []
        self._c, self._e = content, exc
        self.chat = SimpleNamespace(completions=self._call)

    def _call(self, **kw):
        self.calls.append(kw)
        if self._e:
            raise self._e
        return SimpleNamespace(choices=[SimpleNamespace(message=SimpleNamespace(content=self._c))])


def mk(d):
    return LLMIntent(client=FakeClient(json.dumps(d, ensure_ascii=False)))


def test_direction_question_becomes_repeat_and_sends_context():
    llm = mk({"intent": "repeat", "language": "pa", "confidence": 0.9})
    out = llm.interpret("ਮੈਂ ਸੱਜੇ ਮੁੜਨਾ ਜਾਂ ਖੱਬੇ", CTX)
    assert out["intent"] == "repeat" and out["language"] == "pa"
    sent = llm._client.calls[0]
    assert "ਮੈਂ ਸੱਜੇ ਮੁੜਨਾ ਜਾਂ ਖੱਬੇ" in sent["messages"][1]["content"]
    assert "lift_1" in sent["messages"][1]["content"] and sent["temperature"] == 0.0
    assert sent["request_options"]["max_retries"] == 0


def test_invented_place_id_is_dropped():
    out = mk({"intent": "navigate", "place_id": "narnia", "place": "narnia", "confidence": 0.9}).interpret("x", CTX)
    assert out["intent"] == "navigate" and out["place_id"] is None


def test_valid_place_id_kept_and_fenced_json_parsed():
    c = "```json\n" + json.dumps({"intent": "navigate", "place_id": "lift_1", "place": "ਲਿਫਟ", "confidence": 0.95}) + "\n```"
    out = LLMIntent(client=FakeClient(c)).interpret("ਲਿਫਟ ਲੈ ਚੱਲੋ", CTX)
    assert out["place_id"] == "lift_1"


def test_scene_fields_validated():
    out = mk({"intent": "scene", "scene_kind": "presence", "object": "Chair", "confidence": 0.8}).interpret("x", CTX)
    assert out["scene_kind"] == "presence" and out["object"] == "chair"
    out = mk({"intent": "scene", "scene_kind": "weird"}).interpret("x", CTX)
    assert out["scene_kind"] is None


def test_unknown_bad_intent_bad_json_and_errors_return_none():
    assert mk({"intent": "unknown"}).interpret("x", CTX) is None
    assert mk({"intent": "launch_missiles"}).interpret("x", CTX) is None
    assert LLMIntent(client=FakeClient("not json at all")).interpret("x", CTX) is None
    assert LLMIntent(client=FakeClient(exc=TimeoutError("t"))).interpret("x", CTX) is None


def test_disabled_without_key_or_by_env():
    assert not LLMIntent(env={}).available
    assert not LLMIntent(env={"SARVAM_API_KEY": "k", "ASSISTIVE_LLM": "0"}).available
    assert LLMIntent(env={}).interpret("x", CTX) is None

def test_retries_without_rejected_optional_params():
    class BadRequest(Exception):
        status_code = 400
        body = {"error": "reasoning_effort not supported"}

    calls = []

    def fn(**kw):
        calls.append(sorted(kw))
        if "reasoning_effort" in kw:
            raise BadRequest("bad")
        return SimpleNamespace(choices=[SimpleNamespace(message=SimpleNamespace(
            content=json.dumps({"intent": "repeat", "confidence": 0.9})))])

    llm = LLMIntent(client=SimpleNamespace(chat=SimpleNamespace(completions=fn)))
    assert llm.interpret("x", CTX)["intent"] == "repeat"
    assert len(calls) == 2 and "reasoning_effort" not in calls[1]


def test_non_400_error_is_reported_with_body_and_not_retried():
    class Boom(Exception):
        status_code = 403
        body = "forbidden"

    n = []

    def fn(**kw):
        n.append(1)
        raise Boom("x")

    llm = LLMIntent(client=SimpleNamespace(chat=SimpleNamespace(completions=fn)))
    assert llm.interpret("x", CTX) is None and len(n) == 1 and "forbidden" in llm.last_error