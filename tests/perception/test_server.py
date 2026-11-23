import io

import cv2
import numpy as np
import pytest

flask = pytest.importorskip("flask")

from perception_server import create_app                          # noqa: E402
from src.perception.config import PerceptionConfig               # noqa: E402
from src.perception.fake import FakePipeline                     # noqa: E402
from src.perception.pipeline import PerceptionPipeline           # noqa: E402
from tests.perception.test_pipeline import FakeDepth, FakeOcr, FakeYolo   # noqa: E402


def jpg(w=640, h=480, v=120):
    ok, buf = cv2.imencode(".jpg", np.full((h, w, 3), v, np.uint8))
    return buf.tobytes()


@pytest.fixture
def real_client():
    """Real PerceptionPipeline, fake neural components inside (no torch needed)."""
    cfg = PerceptionConfig(use_depth=True, use_ocr=True, depth_every=1, ocr_every=1)
    pipe = PerceptionPipeline(cfg, factories={"object_detection": lambda c: FakeYolo(),
                                              "depth": lambda c: FakeDepth(), "ocr": lambda c: FakeOcr()})
    return create_app(pipe).test_client()


def test_index_page_is_served(real_client):
    r = real_client.get("/")
    assert r.status_code == 200 and b"Perception Test Console" in r.data


def test_frame_multipart_and_raw_return_the_perception_contract(real_client):
    r = real_client.post("/frame", data={"frame": (io.BytesIO(jpg()), "f.jpg")})
    j = r.json
    assert r.status_code == 200 and j["ok"] and j["frame_id"] == 1 and j["fake"] is False
    d = j["detections"][0]
    assert {"label", "confidence", "box", "box_px", "position", "distance", "distance_m", "distance_source"} <= set(d)
    assert j["quality"]["ok"] in (True, False) and "object_detection" in j["ran"]
    assert real_client.post("/frame", data=jpg(), content_type="image/jpeg").json["frame_id"] == 2


def test_bad_input_is_rejected_explicitly(real_client):
    assert real_client.post("/frame").status_code == 400
    r = real_client.post("/frame", data={"frame": (io.BytesIO(b"junk"), "f.jpg")})
    assert r.status_code == 400 and r.json["error"] == "invalid_frame"


def test_read_text_uses_last_frame_or_an_uploaded_one(real_client):
    assert real_client.post("/api/read_text").status_code == 400          # nothing analysed yet
    real_client.post("/frame", data=jpg(), content_type="image/jpeg")
    r = real_client.post("/api/read_text").json
    assert r["ok"] and r["items"][0]["text"] == "ROOM 12" and r["text"] == "ROOM 12"
    r2 = real_client.post("/api/read_text", data={"frame": (io.BytesIO(jpg()), "f.jpg")})
    assert r2.json["items"]


def test_read_text_reports_unavailable_ocr_with_503():
    cfg = PerceptionConfig(use_depth=False, use_ocr=False)
    pipe = PerceptionPipeline(cfg, factories={"object_detection": lambda c: FakeYolo()})
    c = create_app(pipe).test_client()
    c.post("/frame", data=jpg(), content_type="image/jpeg")
    r = c.post("/api/read_text")
    assert r.status_code == 503 and r.json["error"] == "ocr_unavailable"


def test_health_lists_components_and_why_one_is_off():
    def boom(cfg):
        raise ModuleNotFoundError("No module named 'easyocr'", name="easyocr")
    cfg = PerceptionConfig(use_depth=False, use_ocr=True)
    pipe = PerceptionPipeline(cfg, factories={"object_detection": lambda c: FakeYolo(), "ocr": boom})
    h = create_app(pipe).test_client().get("/api/health").json
    assert h["available"] and h["capabilities"]["object_detection"]["ok"]
    assert not h["capabilities"]["ocr"]["ok"] and "pip install easyocr" in h["capabilities"]["ocr"]["detail"]
    assert h["capabilities"]["faces"]["detail"] == "disabled in configuration"


def test_fake_mode_is_always_labelled_fake():
    c = create_app(FakePipeline()).test_client()
    assert c.get("/api/health").json["fake"] is True
    j = c.post("/frame", data=jpg(), content_type="image/jpeg").json
    assert j["fake"] is True and j["ran"] == ["fake"] and j["detections"][0]["label"] == "person"


def test_concurrent_frames_are_safe(real_client):
    import threading
    errors = []
    def worker():
        try:
            for _ in range(10):
                assert real_client.post("/frame", data=jpg(), content_type="image/jpeg").json["ok"]
        except Exception as exc:                                  # noqa: BLE001
            errors.append(repr(exc))
    ts = [threading.Thread(target=worker) for _ in range(4)]
    [t.start() for t in ts]; [t.join() for t in ts]
    assert not errors
