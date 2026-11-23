"""
safety.py - turns perception output into spoken warnings.

Design rules (handover §9):
  * a detector does NOT guarantee obstacle avoidance - messages say
    "I can see", never "the path is clear";
  * distance categories are uncalibrated and relative, so a "very close"
    warning additionally requires the object to fill a large part of the
    frame and the detector to be reasonably confident;
  * identical warnings are rate-limited so they do not drown out
    navigation instructions.
"""

from __future__ import annotations

import time
from collections.abc import Callable

from assistive.config import AssistiveConfig
from assistive.contracts import Detection, FrameQuality, Warning_

# COCO classes that are never worth interrupting navigation for.
_IGNORE = {
    "book", "cup", "bottle", "remote", "cell phone", "keyboard", "mouse",
    "laptop", "tv", "clock", "vase", "scissors", "toothbrush", "teddy bear",
}


class SafetyMonitor:

    def __init__(
        self,
        config: AssistiveConfig,
        clock: Callable[[], float] = time.monotonic,
    ) -> None:
        self._cfg = config
        self._clock = clock
        self._last: dict[str, float] = {}

    # ------------------------------------------------------------------

    def _due(self, key: str) -> bool:
        now = self._clock()
        if now - self._last.get(key, -1e9) < self._cfg.warning_cooldown:
            return False
        self._last[key] = now
        return True

    # ------------------------------------------------------------------

    def obstacles(self, detections: list[Detection]) -> list[Warning_]:

        out: list[Warning_] = []

        for d in detections:

            if d.label in _IGNORE:
                continue
            if d.confidence < self._cfg.obstacle_min_confidence:
                continue
            if d.distance != "very close":
                continue
            if d.height_fraction < self._cfg.obstacle_min_height_frac:
                continue

            where = {
                "left": "on your left",
                "right": "on your right",
                "center": "ahead",
            }.get(d.position, "ahead")

            if self._due(f"obstacle:{d.label}:{d.position}"):
                out.append(Warning_(
                    code="obstacle",
                    text=f"Caution, {d.label} very close {where}.",
                    urgent=d.position == "center",
                ))

        return out

    # ------------------------------------------------------------------

    def quality(self, q: FrameQuality, tag_visible: bool) -> list[Warning_]:
        """
        Dark / blurry frames only matter when they could be hiding a tag;
        say so once in a while rather than every frame.
        """

        if tag_visible or q.ok:
            return []

        if q.low_light:
            # blur is a side effect of darkness; say only the cause
            if self._due("quality:dark"):
                return [Warning_(
                    "low_light",
                    "It is too dark for the camera. Tag detection may fail; "
                    "try more light.",
                )]
            return []

        if q.blurry and self._due("quality:blur"):
            return [Warning_(
                "blur",
                "The camera image is blurry. Hold the phone steady.",
            )]

        return []
