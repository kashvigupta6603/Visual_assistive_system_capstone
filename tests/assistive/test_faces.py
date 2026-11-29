import numpy as np

from assistive.faces import FaceService, clean_name, describe_people

FRAME = np.full((240, 320, 3), 120, np.uint8)


class Clock:
    def __init__(self): self.t = 0.0
    def __call__(self): return self.t


class FakeDet:
    def __init__(self, n=1): self.n = n
    def detect(self, frame):
        return [{"bbox": [100 + 10 * i, 60, 180 + 10 * i, 160], "position": "left" if i == 0 else "right",
                 "confidence": 1.0} for i in range(self.n)]


class FakeRec:
    """Stands in for LBPH: a person with >=1 saved photo is 'enrolled' and recognised."""
    def __init__(self, d):
        self.known_faces_dir = d
        from pathlib import Path
        self.label_map = {p.name: i for i, p in enumerate(sorted(Path(d).iterdir()))
                          if p.is_dir() and any(p.glob("*.jpg"))}

    def recognize(self, frame, bbox):
        return (sorted(self.label_map)[0], 40.0) if self.label_map else ("Unknown", 999.0)


def svc(tmp_path, n_faces=1):
    c = Clock()
    s = FaceService(known_dir=tmp_path, detector=FakeDet(n_faces), recognizer_factory=FakeRec, clock=c)
    return s, c


def enroll(s, c, name="Amrit"):
    assert s.start_enroll(name)
    res = None
    for _ in range(12):
        c.t += 0.6
        res = s.feed(FRAME) or res
    return res


def test_identify_with_nobody_enrolled_is_unknown(tmp_path):
    s, _ = svc(tmp_path)
    out = s.identify(FRAME)
    assert out == [{"name": None, "position": "left", "distance": 999.0}]
    assert "do not recognise" in describe_people(out)


def test_enrol_then_recognise_then_forget(tmp_path):
    s, c = svc(tmp_path)
    res = enroll(s, c)
    assert res["ok"] and "Amrit" in res["message"] and "only on this device" in res["message"]
    assert len(list((tmp_path / "Amrit").glob("*.jpg"))) == FaceService.MIN_SAMPLES
    assert s.identify(FRAME)[0]["name"] == "Amrit"
    assert "I think this is Amrit" in describe_people(s.identify(FRAME))
    assert s.forget("Amrit") and not (tmp_path / "Amrit").exists()
    assert s.identify(FRAME)[0]["name"] is None


def test_enrolment_refuses_when_several_faces(tmp_path):
    s, c = svc(tmp_path, n_faces=2)
    res = enroll(s, c)
    assert res is None or not res["ok"]
    assert not (tmp_path / "Amrit").exists()


def test_timeout_reports_and_saves_nothing(tmp_path):
    s, c = svc(tmp_path, n_faces=0)
    s.start_enroll("Amrit")
    c.t += 60
    res = s.feed(FRAME)
    assert res and not res["ok"] and "Nothing was saved" in res["message"] and not s.enrolling


def test_name_cleaning_blocks_path_tricks_and_keeps_gurmukhi(tmp_path):
    assert clean_name("../../etc") == "etc"
    assert clean_name("ਅੰਮ੍ਰਿਤ") == "ਅੰਮ੍ਰਿਤ"
    assert clean_name("..") is None and clean_name("   ") is None
    s, c = svc(tmp_path)
    assert s.forget("../") is False


def test_forget_all_and_unavailable(tmp_path):
    s, c = svc(tmp_path)
    enroll(s, c, "Amrit"); enroll(s, c, "Simran")
    assert s.forget_all() == 2 and s.known() == []
    bad = FaceService(known_dir=tmp_path, detector=object(), recognizer_factory=lambda d: 1 / 0)
    assert bad.available is False and bad.identify(FRAME) is None and bad.error