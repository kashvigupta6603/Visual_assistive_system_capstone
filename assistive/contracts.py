"""
contracts.py - explicit data contracts between modules (handover §4.2).

All coordinates that leave the server are *normalised image coordinates*
(0..1, origin top-left) so the frontend can draw them over a video of any
resolution.  Map coordinates are metres in the building's floor frame
(``navigation/maps``); camera/pixel coordinates are never used as map
coordinates (see docs/INTEGRATION.md, "Coordinate frames").
"""

from __future__ import annotations

import time
from dataclasses import asdict, dataclass, field
from typing import Any


class Serializable:

    def to_dict(self) -> dict[str, Any]:
        return asdict(self)


# ---------------------------------------------------------------- perception

@dataclass
class Detection(Serializable):
    """One object found by the perception backend."""

    label: str
    confidence: float
    box: list[float]                  # [x1, y1, x2, y2] normalised
    position: str = "center"          # left | center | right
    distance: str = "unknown"         # very close | close | far | unknown
    # Distance categories are relative within a frame (see
    # src/fusion/distance_estimator.py) - never metric.
    distance_calibrated: bool = False

    @property
    def height_fraction(self) -> float:
        return max(0.0, self.box[3] - self.box[1])


@dataclass
class TagObservation(Serializable):
    """One AprilTag seen in one frame."""

    tag_id: int
    center: list[float]               # normalised
    corners: list[list[float]]        # 4 x [x, y] normalised
    known: bool = True                # present in apriltags.json
    backend: str = "unknown"


@dataclass
class FrameQuality(Serializable):

    brightness: float
    sharpness: float
    low_light: bool
    blurry: bool

    @property
    def ok(self) -> bool:
        return not (self.low_light or self.blurry)


@dataclass
class PerceptionResult(Serializable):

    detections: list[Detection] = field(default_factory=list)
    faces: list[dict] = field(default_factory=list)
    scene_text: str = ""
    enhanced: bool = False
    timestamp: float = field(default_factory=time.time)
    # Which analyses actually ran - never imply a capability that did not.
    ran: list[str] = field(default_factory=list)


# ------------------------------------------------------------------ outputs

@dataclass
class Warning_(Serializable):
    """Safety message; ``urgent`` ones pre-empt navigation speech."""

    code: str
    text: str
    urgent: bool = False


@dataclass
class Event(Serializable):
    """Everything the frontend hears/sees arrives as an Event."""

    seq: int
    kind: str                         # speech | state | log
    text: str = ""
    priority: str = "normal"          # urgent | normal | info
    category: str = "status"          # instruction | warning | status | answer | error
    ts: float = field(default_factory=time.time)
    data: dict = field(default_factory=dict)


@dataclass
class CommandResult(Serializable):

    ok: bool
    intent: str
    message: str
    needs_clarification: bool = False
    candidates: list[dict] = field(default_factory=list)
    data: dict = field(default_factory=dict)
