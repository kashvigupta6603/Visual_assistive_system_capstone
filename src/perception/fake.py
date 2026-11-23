"""
FAKE perception, for developing the UI and for tests when no models are installed.

Every output carries ``fake`` in its ``ran`` list and the server shows a FAKE banner, so
fake detections can never be mistaken for real ones.
"""
import time

import numpy as np

from src.perception.types import Detection, FrameQuality, PerceptionOutput, TextItem


class FakePipeline:
    fake = True

    def __init__(self):
        self.available = True
        self.n = 0

    def capabilities(self):
        return {k: {"ok": True, "detail": "FAKE (no model is running)"}
                for k in ("object_detection", "depth", "ocr", "faces")}

    def warmup(self):
        pass

    def analyze(self, frame, wait=True):
        o = PerceptionOutput()
        if frame is None or getattr(frame, "size", 0) == 0:
            o.errors["frame"] = "invalid or empty frame"
            return o
        self.n += 1
        h, w = frame.shape[:2]
        o.frame_size = (w, h)
        x = 0.15 + 0.5 * (0.5 + 0.5 * np.sin(self.n / 6.0))            # a "person" that drifts sideways
        o.detections = [
            Detection("person", 0.91, [x, 0.2, x + 0.2, 0.9], [int(x * w), int(.2 * h), int((x + .2) * w), int(.9 * h)],
                      "left" if x < .33 else ("center" if x < .6 else "right"), "close", 1.8, "size", False),
            Detection("chair", 0.74, [0.7, 0.55, 0.9, 0.95], [int(.7 * w), int(.55 * h), int(.9 * w), int(.95 * h)],
                      "right", "very close", 0.8, "size", False),
        ]
        b = float(np.mean(frame))
        o.quality = FrameQuality(round(b, 1), 100.0, b < 70, False)
        o.text = "FAKE TEXT"
        o.ran = ["fake"]
        o.timings_ms = {"fake": 1.0, "total": 1.0}
        return o

    def read_text(self, frame, min_confidence=0.5):
        return [TextItem("FAKE ROOM 12", 0.9, [0.1, 0.1, 0.4, 0.2])]