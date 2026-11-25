from types import SimpleNamespace

import numpy as np

import integration.assistive_adapter as ad


class StubPipeline:
    available = True

    def __init__(self, config=None):
        pass

    def capabilities(self):
        return {"object_detection": {"ok": True}}

    def analyze(self, frame):
        det = SimpleNamespace(
            label="chair", confidence=0.9, box=[0.1, 0.2, 0.4, 0.9],
            position="center", distance="very close", distance_calibrated=False,
            distance_m=1.2, height_fraction=0.7, to_dict=lambda: {"label": "chair"},
        )
        return SimpleNamespace(
            detections=[det], faces=[], text="LAB 3", enhanced=False,
            timestamp=1.0, ran=["object_detection"], errors=[], quality=None,
            to_dict=lambda: {},
        )

    def read_text(self, frame):
        return []


def test_adapter_maps_pipeline_output(monkeypatch):
    monkeypatch.setattr(ad, "PerceptionPipeline", StubPipeline)
    p = ad.PipelinePerception()
    r = p.analyze(np.zeros((480, 640, 3), dtype=np.uint8))
    d = r.detections[0]
    assert (d.label, d.position, d.distance) == ("chair", "center", "very close")
    assert d.height_fraction == 0.7
    assert r.scene_text == "LAB 3" and r.ran == ["object_detection"]
    assert p.read_text() == "LAB 3"
    assert p.available is True