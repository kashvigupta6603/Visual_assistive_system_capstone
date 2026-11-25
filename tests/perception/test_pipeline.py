"""Pipeline logic with FAKE components (no neural network runs here)."""
import numpy as np
import pytest

from src.perception.config import PerceptionConfig
from src.perception.pipeline import PerceptionPipeline, explain


class FakeYolo:
    def __init__(self, dets=None):
        self.dets, self.calls, self.last_shape = dets, 0, None
    def detect(self, frame, draw=False):
        self.calls += 1
        self.last_shape = frame.shape
        return (self.dets if self.dets is not None else [
            {"object": "person", "bbox": [100, 50, 180, 330], "confidence": 0.9, "position": "left"},
            {"object": "cup", "bbox": [400, 300, 430, 340], "confidence": 0.6, "position": "right"},
        ]), frame


class FakeDepth:
    def __init__(self): self.calls = 0
    def estimate(self, frame):
        self.calls += 1
        d = np.random.default_rng(1).uniform(100, 400, frame.shape[:2]).astype("float32")
        d[300:340, 400:430] = 1000.0
        return d


class FakeOcr:
    def __init__(self): self.calls = 0
    def extract_text(self, frame, dets, detection_frame_shape=None):
        self.calls += 1
        return "LAB 3"
    def read_full_frame(self, frame, min_confidence=0.5):
        return [{"text": "ROOM 12", "confidence": 0.9, "box": [0.1, 0.1, 0.3, 0.2]}]


def make(use_depth=True, use_ocr=False, factories=None, **cfg):
    cfg.setdefault("profile", "full")
    c = PerceptionConfig(use_depth=use_depth, use_ocr=use_ocr, depth_every=2, ocr_every=2, **cfg)
    f = {"object_detection": lambda c: FakeYolo(), "depth": lambda c: FakeDepth(),
         "ocr": lambda c: FakeOcr()}
    f.update(factories or {})
    return PerceptionPipeline(c, factories=f)


FRAME = np.full((480, 640, 3), 120, np.uint8)


def test_normalised_boxes_position_and_distance():
    o = make().analyze(FRAME)
    p = next(d for d in o.detections if d.label == "person")
    assert p.box == pytest.approx([100 / 640, 50 / 480, 180 / 640, 330 / 480])
    assert p.position == "left" and p.box_px == [100, 50, 180, 330]
    assert p.distance_source in ("size", "size+depth") and p.distance_m and p.distance_m < 6
    assert not p.distance_calibrated
    cup = next(d for d in o.detections if d.label == "cup")
    assert cup.distance_source == "depth" and cup.distance_m is None          # no known height


def test_frame_keeps_its_aspect_ratio_and_is_downscaled():
    pipe = make()
    big = np.full((1080, 1920, 3), 120, np.uint8)
    o = pipe.analyze(big)
    assert o.frame_size == (640, 360)                       # NOT squashed to 416x416
    assert pipe.components["object_detection"].last_shape[:2] == (360, 640)
    assert pipe.analyze(FRAME).frame_size == (640, 480)


def test_depth_runs_every_n_frames_and_is_reused():
    pipe = make()
    for _ in range(5):
        pipe.analyze(FRAME)
    assert pipe.components["depth"].calls == 3              # frames 1 (first), 2, 4


def test_depth_skipped_when_nothing_detected():
    pipe = make(factories={"object_detection": lambda c: FakeYolo(dets=[])})
    pipe.analyze(FRAME)
    assert pipe.components["depth"].calls == 0


def test_component_load_failure_is_isolated_and_explained():
    def boom(cfg):
        raise ModuleNotFoundError("No module named 'easyocr'", name="easyocr")
    pipe = make(use_ocr=True, factories={"ocr": boom})
    assert pipe.available
    st = pipe.capabilities()
    assert not st["ocr"]["ok"] and "pip install easyocr" in st["ocr"]["detail"]
    assert st["object_detection"]["ok"] and st["depth"]["ok"]
    o = pipe.analyze(FRAME)
    assert o.detections and "ocr_regions" not in o.ran


def test_detector_failure_does_not_raise_and_is_reported():
    class Broken:
        def detect(self, f, draw=False): raise RuntimeError("cuda error")
    pipe = make(factories={"object_detection": lambda c: Broken()})
    o = pipe.analyze(FRAME)
    assert o.detections == [] and "object_detection" in o.errors and "object_detection" not in o.ran


def test_missing_detector_is_reported_not_hidden():
    def boom(cfg): raise FileNotFoundError("yolov8n.pt")
    pipe = make(factories={"object_detection": boom})
    assert not pipe.available
    o = pipe.analyze(FRAME)
    assert o.detections == [] and "yolov8n.pt" in o.errors["object_detection"]


def test_invalid_frames_are_rejected_explicitly():
    pipe = make()
    for bad in (None, np.zeros((0, 0, 3), np.uint8), np.zeros((10, 10), np.uint8), "frame"):
        assert pipe.analyze(bad).errors["frame"]


def test_low_light_frames_are_flagged_and_enhanced():
    dark = np.full((480, 640, 3), 15, np.uint8)
    pipe = make(factories={"low_light": lambda c: __import__("src.shared.enhancement.low_light", fromlist=["x"]).LowLightEnhancer(70, 35)})
    o = pipe.analyze(dark)
    assert o.quality.low_light and o.enhanced and o.quality.blurry
    assert not pipe.analyze(FRAME).enhanced


def test_region_text_runs_every_n_frames_and_keeps_last_value():
    pipe = make(use_ocr=True)
    texts = [pipe.analyze(FRAME).text for _ in range(4)]
    assert pipe.components["ocr"].calls == 2 and texts == ["", "LAB 3", "LAB 3", "LAB 3"]


def test_read_text_on_demand_and_when_unavailable():
    pipe = make(use_ocr=True)
    items = pipe.read_text(FRAME)
    assert items[0].text == "ROOM 12" and items[0].box[2] == 0.3
    with pytest.raises(RuntimeError):
        make(use_ocr=False).read_text(FRAME)
    with pytest.raises(ValueError):
        pipe.read_text(np.zeros((0, 0, 3), np.uint8))


def test_obstacle_filter_ignores_irrelevant_classes():
    o = make().analyze(FRAME)
    assert [d.label for d in PerceptionPipeline.obstacles(o.detections)] == ["person"]


def test_every_stage_is_timed_and_output_serialises():
    o = make(use_ocr=True).analyze(FRAME)
    assert {"object_detection", "total"} <= set(o.timings_ms)
    d = o.to_dict()
    assert d["detections"][0]["box"] and d["quality"]["ok"] in (True, False) and "ran" in d


def test_explain_gives_actionable_hints():
    assert "needs internet" in explain(OSError("urlopen error [Errno -3] Temporary failure in name resolution"))
    assert "PERCEPTION_DEVICE=cpu" in explain(RuntimeError("CUDA out of memory"))
    assert "file not found" in explain(FileNotFoundError("x.pt"))
