"""
Data contracts of the perception module.

Boxes are given twice: ``box`` is NORMALISED (0..1, origin top-left) so any UI can
draw it at any resolution, ``box_px`` is in pixels of the frame the pipeline
actually analysed.  Distance is reported as a coarse band plus, when the object
class has a known real size, a rough metre estimate.  Neither is a measured
distance unless a calibration file was loaded (``distance_calibrated``).
"""
from __future__ import annotations

import time
from dataclasses import asdict, dataclass, field
from typing import Any


@dataclass
class Detection:
    label: str
    confidence: float
    box: list[float]                       # [x1, y1, x2, y2] normalised
    box_px: list[int]                      # same box in analysed-frame pixels
    position: str = "center"               # left | center | right
    distance: str = "unknown"              # very close | close | far | unknown
    distance_m: float | None = None        # rough metres (size prior), if available
    distance_source: str = "none"          # size | depth | size+depth | none
    distance_calibrated: bool = False

    @property
    def height_fraction(self) -> float:
        return max(0.0, self.box[3] - self.box[1])

    def to_dict(self) -> dict[str, Any]:
        return asdict(self)


@dataclass
class FaceResult:
    name: str
    recognition_confidence: float
    position: str
    box: list[float]
    known: bool = False

    def to_dict(self) -> dict[str, Any]:
        return asdict(self)


@dataclass
class TextItem:
    text: str
    confidence: float
    box: list[float]                       # normalised

    def to_dict(self) -> dict[str, Any]:
        return asdict(self)


@dataclass
class FrameQuality:
    brightness: float
    sharpness: float
    low_light: bool
    blurry: bool

    @property
    def ok(self) -> bool:
        return not (self.low_light or self.blurry)

    def to_dict(self) -> dict[str, Any]:
        d = asdict(self); d["ok"] = self.ok
        return d


@dataclass
class PerceptionOutput:
    detections: list[Detection] = field(default_factory=list)
    faces: list[FaceResult] = field(default_factory=list)
    text: str = ""                          # confirmed region text (continuous OCR)
    quality: FrameQuality | None = None
    enhanced: bool = False
    frame_size: tuple[int, int] = (0, 0)    # (w, h) of the analysed frame
    timings_ms: dict[str, float] = field(default_factory=dict)
    ran: list[str] = field(default_factory=list)       # stages that really ran
    errors: dict[str, str] = field(default_factory=dict)
    timestamp: float = field(default_factory=time.time)

    def to_dict(self) -> dict[str, Any]:
        return {
            "detections": [d.to_dict() for d in self.detections],
            "faces": [f.to_dict() for f in self.faces],
            "text": self.text,
            "quality": self.quality.to_dict() if self.quality else None,
            "enhanced": self.enhanced,
            "frame_size": list(self.frame_size),
            "timings_ms": self.timings_ms,
            "ran": self.ran,
            "errors": self.errors,
            "timestamp": self.timestamp,
        }
