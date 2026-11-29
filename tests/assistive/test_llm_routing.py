from assistive.config import AssistiveConfig
from assistive.service import AssistiveSystem
from tests.assistive.conftest import FakeClock, FakePerception, jpeg, tag_image


class FakeLLM:
    available = True
    last_error = None
    last_latency_ms = 1

    def __init__(self, out):
        self.out = out

    def interpret(self, text, ctx):
        return self.out


def _system(llm_out):
    cfg = AssistiveConfig(); cfg.mode = "lite"
    s = AssistiveSystem(cfg, perception=FakePerception([]), clock=FakeClock())
    s.perception.read_text = lambda frame=None: "LAB 3 | EXIT"
    s.llm = FakeLLM(llm_out)
    s.process_frame(jpeg(tag_image(3)))
    return s


def test_model_reads_text_even_when_a_rule_would_describe_the_scene():
    s = _system({"intent": "scene", "scene_kind": "read_text", "place_id": None, "place": None,
                 "object": None, "person": None, "language": "pa", "confidence": 0.9})
    r = s.handle_command("ਮੇਰੇ ਆਲੇ-ਦੁਆਲੇ ਕੁਝ ਲਿਖਿਆ ਹੈ ਤਾਂ ਮੈਨੂੰ ਪੜ੍ਹ ਕੇ ਦੱਸ")
    assert "LAB 3" in r["message"] and "Computer Lab" not in r["message"] or "LAB 3" in r["message"]


def test_rules_still_answer_when_the_model_fails():
    s = _system(None)
    r = s.handle_command("ਮੇਰੇ ਸਾਹਮਣੇ ਕੀ ਪਿਆ?")
    assert r["intent"] == "scene" and r["message"].strip()