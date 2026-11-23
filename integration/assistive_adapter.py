"""
Adapter: plug PerceptionPipeline into the navigation server (the `assistive/` layer).

UNTESTED against that layer (it was not available when this was written). It follows the
contract that layer used: a backend object with
    name, available, capabilities(), analyze(frame) -> result, read_text() -> str
where result has .detections (label, confidence, box, position, distance, distance_calibrated,
height_fraction), .faces, .scene_text, .enhanced, .timestamp and .ran.

Use:   in assistive/perception.py, replace FullPerception with PipelinePerception.
"""
import time
from types import SimpleNamespace

from src.perception.pipeline import PerceptionPipeline


class PipelinePerception:
    name = "full"

    def __init__(self, config=None):
        self.pipeline = PerceptionPipeline(config)
        self._last_text = ""

    @property
    def available(self):
        return self.pipeline.available

    def capabilities(self):
        return self.pipeline.capabilities()

    def analyze(self, frame):
        o = self.pipeline.analyze(frame)
        dets = [SimpleNamespace(label=d.label, confidence=d.confidence, box=d.box, position=d.position,
                                distance=d.distance, distance_calibrated=d.distance_calibrated,
                                distance_m=d.distance_m, height_fraction=d.height_fraction,
                                to_dict=d.to_dict) for d in o.detections]
        self._last_text = o.text
        return SimpleNamespace(detections=dets, faces=[f.to_dict() for f in o.faces], scene_text=o.text,
                               enhanced=o.enhanced, timestamp=o.timestamp, ran=o.ran, errors=o.errors,
                               quality=o.quality, to_dict=o.to_dict)

    def read_text(self, frame=None):
        """'read this' -> full-frame OCR when a frame is given, else the last continuous text."""
        if frame is None:
            return self._last_text
        items = self.pipeline.read_text(frame)
        return " | ".join(i.text for i in items)
