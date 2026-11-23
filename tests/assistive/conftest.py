import cv2
import numpy as np
import pytest

from assistive.config import AssistiveConfig
from assistive.contracts import Detection, PerceptionResult
from assistive.service import AssistiveSystem
from assistive.server import create_app


class FakeClock:
    """Controllable monotonic clock so staleness tests don't sleep."""
    def __init__(self): self.t = 1000.0
    def __call__(self): return self.t
    def advance(self, s): self.t += s


class FakePerception:
    """Deterministic stand-in for Team 1's models. Labelled as a fake."""
    name = "fake"
    available = True
    def __init__(self, detections=None): self.detections = detections or []; self.calls = 0
    def capabilities(self): return {"object_detection": {"ok": True, "detail": "FAKE (tests)"}}
    def analyze(self, frame):
        self.calls += 1
        return PerceptionResult(detections=list(self.detections), ran=["object_detection"])
    def read_text(self): return "EXIT"


def tag_image(tag_id: int, size=260, canvas=(480, 640), offset=(110, 190)):
    ad = cv2.aruco.getPredefinedDictionary(cv2.aruco.DICT_APRILTAG_36h11)
    img = np.full(canvas, 255, np.uint8)
    y, x = offset
    img[y:y + size, x:x + size] = cv2.aruco.generateImageMarker(ad, tag_id, size)
    return cv2.cvtColor(img, cv2.COLOR_GRAY2BGR)


def jpeg(img) -> bytes:
    ok, buf = cv2.imencode(".jpg", img)
    assert ok
    return buf.tobytes()


@pytest.fixture
def clock():
    return FakeClock()


@pytest.fixture
def system(clock):
    cfg = AssistiveConfig(); cfg.mode = "lite"; cfg.voice_enabled = False
    return AssistiveSystem(cfg, clock=clock)


@pytest.fixture
def client(system):
    return create_app(system).test_client()
