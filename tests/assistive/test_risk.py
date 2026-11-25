from types import SimpleNamespace

from assistive.risk import CAUTION, NONE, STOP, RiskAssessor


class Clock:
    def __init__(self): self.t = 0.0
    def __call__(self): return self.t


def det(label="person", dist="very close", pos="center", conf=0.9):
    return SimpleNamespace(label=label, distance=dist, position=pos, confidence=conf)


def make(**kw):
    c = Clock()
    return RiskAssessor(clock=c, **kw), c


def test_nothing_detected():
    r, _ = make()
    out = r.assess([])
    assert out.level == NONE and out.speak is None and out.score == 0.0


def test_stop_needs_two_frames_then_is_urgent():
    r, _ = make()
    assert r.assess([det()]).level == CAUTION
    b = r.assess([det()])
    assert b.level == STOP and b.urgent and b.speak.startswith("Stop")
    assert "person" in b.reasons[0] and "ahead" in b.reasons[0]


def test_single_flicker_never_stops():
    r, _ = make()
    r.assess([det()])
    assert r.assess([]).level == NONE


def test_stop_held_until_three_clear_frames():
    r, _ = make()
    r.assess([det()]); r.assess([det()])
    assert r.assess([]).level == STOP
    assert r.assess([]).level == STOP
    out = r.assess([])
    assert out.level == NONE and "no longer" in out.speak


def test_chair_close_is_caution_with_direction():
    r, _ = make()
    out = r.assess([det("chair", "close", "center")])
    assert out.level == CAUTION and "ahead" in out.speak


def test_far_objects_and_low_confidence_ignored():
    r, _ = make()
    assert r.assess([det(dist="far")]).level == NONE
    assert r.assess([det(conf=0.2)]).level == NONE


def test_repeat_cooldown():
    r, c = make()
    d = [det("chair", "close", "center")]
    assert r.assess(d).speak is not None
    c.t = 2.0
    assert r.assess(d).speak is None
    c.t = 6.0
    assert r.assess(d).speak is not None


def test_lost_position_raises_risk_only_with_an_object():
    r, _ = make()
    far = [det(dist="far")]
    assert r.assess(far, localization="fresh").level == NONE
    r.reset()
    assert r.assess(far, localization="lost").level == CAUTION
    r.reset()
    assert r.assess([], localization="lost").level == NONE


def test_dict_detections_work():
    r, _ = make()
    out = r.assess([{"label": "chair", "confidence": 0.9, "distance": "close", "position": "center"}])
    assert out.level == CAUTION


def test_wording_never_claims_clear():
    r, _ = make()
    texts = []
    for d in ([det()], [det()], [], [], [], [det("chair", "close", "left")]):
        o = r.assess(d)
        if o.speak:
            texts.append(o.speak.lower())
    assert texts and not any("clear" in t or "safe" in t for t in texts)