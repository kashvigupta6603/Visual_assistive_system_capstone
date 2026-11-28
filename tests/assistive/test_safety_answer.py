from assistive.config import AssistiveConfig
from assistive.service import AssistiveSystem
from tests.assistive.conftest import FakeClock, FakePerception

def test_safety_never_claims_safe_or_clear(system):
    r = system.handle_command("is it safe to go ahead")
    t = r["message"].lower()
    assert r["intent"] == "safety" and "cannot confirm" in t and "is clear" not in t


def test_safety_reports_current_risk():
    cfg = AssistiveConfig(); cfg.mode = "lite"
    clock = FakeClock()
    s = AssistiveSystem(cfg, perception=FakePerception([]), clock=clock)
    s.risk._level = "caution"
    s.risk._last_reasons = ["chair, very close, ahead"]
    s._perception = object()
    s._perception_at = clock()
    t = s.handle_command("is it safe to go ahead")["message"]
    assert "chair, very close, ahead" in t and "cannot confirm" in t