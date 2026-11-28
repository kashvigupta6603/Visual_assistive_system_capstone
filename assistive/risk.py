"""risk.py - deterministic obstacle risk. No LLM, no I/O, no models."""
from __future__ import annotations

import time
from dataclasses import dataclass, field

NONE, CAUTION, STOP = "none", "caution", "stop"

CLASS_WEIGHT = {
    "person": 1.0, "dog": 0.9, "bicycle": 0.9, "motorcycle": 0.9,
    "chair": 0.8, "bench": 0.8, "couch": 0.8, "dining table": 0.8,
    "suitcase": 0.7, "potted plant": 0.6, "cat": 0.6, "tv": 0.5,
    "backpack": 0.4, "laptop": 0.3, "bottle": 0.2, "cup": 0.1,
}
DEFAULT_CLASS_WEIGHT = 0.3

# Never worth interrupting navigation for (same list the old safety.py used).
IGNORE_LABELS = {
    "book", "cup", "bottle", "remote", "cell phone", "keyboard", "mouse",
    "laptop", "tv", "clock", "vase", "scissors", "toothbrush", "teddy bear",
}

DISTANCE_WEIGHT = {"very close": 1.0, "close": 0.6, "far": 0.2, "unknown": 0.3}
POSITION_WEIGHT = {"center": 1.0, "left": 0.6, "right": 0.6}
_WHERE = {"center": "ahead", "left": "on your left", "right": "on your right"}
RESUME_TEXT = "I no longer see the obstacle. Continue with care."


def _get(d, name, default=None):
    return d.get(name, default) if isinstance(d, dict) else getattr(d, name, default)


@dataclass
class RiskResult:
    level: str = NONE
    score: float = 0.0
    reasons: list = field(default_factory=list)
    speak: str | None = None
    urgent: bool = False
    changed: bool = False


class RiskAssessor:

    def __init__(self, clock=time.monotonic, caution_at=0.35, stop_at=0.70,
                 stop_enter_frames=2, clear_frames=3, repeat_s=5.0,
                 min_conf=0.35, class_weight=None, min_height=0.2):
        self._clock = clock
        self.caution_at, self.stop_at = caution_at, stop_at
        self.stop_enter_frames, self.clear_frames = stop_enter_frames, clear_frames
        self.repeat_s, self.min_conf = repeat_s, min_conf
        self.min_height = min_height
        self.class_weight = class_weight or CLASS_WEIGHT
        self.reset()

    def reset(self) -> None:
        self._level = NONE
        self._stop_streak = 0
        self._clear_streak = 0
        self._spoken: dict = {}
        self._last_reasons: list = []
        self._last_score = 0.0

    @property
    def level(self) -> str:
        return self._level
    @property
    def last_reasons(self) -> list:
        return list(self._last_reasons)
    def assess(self, detections, localization="fresh", quality_ok=True) -> RiskResult:
        now = self._clock()

        scored = []
        for d in detections or []:
            conf = float(_get(d, "confidence", 0) or 0)
            if conf < self.min_conf:
                continue
            label = str(_get(d, "label", "object"))
            if label in IGNORE_LABELS:
                continue
            dist = _get(d, "distance", "unknown")
            pos = _get(d, "position", "center")
            h = _get(d, "height_fraction", None)
            if h is None:
                box = _get(d, "box", None)
                h = (box[3] - box[1]) if box else None
            if h is not None and h < self.min_height:
                dist = "far"          # a tiny box is not an immediate obstacle
            s = (self.class_weight.get(label, DEFAULT_CLASS_WEIGHT)
                 * DISTANCE_WEIGHT.get(dist, 0.3)
                 * POSITION_WEIGHT.get(pos, 0.6) * conf)
            scored.append((s, label, dist, pos))
        scored.sort(reverse=True)

        base = scored[0][0] if scored else 0.0
        total = base
        reasons = [self._reason(l, dist, pos) for s, l, dist, pos in scored[:3] if s >= 0.15]

        near_extra = sum(1 for s, *_ in scored[1:] if s >= 0.30)
        if base >= 0.15:
            total += min(0.10, 0.05 * near_extra)
            if localization == "lost":
                total += 0.20; reasons.append("position lost")
            elif localization == "stale":
                total += 0.10; reasons.append("position not recently confirmed")
            if not quality_ok:
                total += 0.10; reasons.append("dark or blurry image")
        total = round(min(1.0, total), 3)

        raw = STOP if total >= self.stop_at else CAUTION if total >= self.caution_at else NONE
        prev = self._level
        level = self._next_level(raw)

        top = scored[0] if (scored and raw != NONE) else None
        speak, urgent = None, False

        if level != prev:
            if level == STOP:
                speak, urgent = self._text(STOP, top), True
            elif level == CAUTION:
                speak = self._text(CAUTION, top)
            elif prev == STOP:
                speak = RESUME_TEXT
        elif level != NONE and top is not None:
            key = (top[1], top[3])
            if now - self._spoken.get(key, -1e9) >= self.repeat_s:
                speak, urgent = self._text(level, top), level == STOP

        if speak and top is not None:
            self._spoken[(top[1], top[3])] = now

        if level != NONE:
            self._last_reasons, self._last_score = reasons, total
        shown = reasons if raw != NONE else (self._last_reasons if level == STOP else [])
        score = total if raw != NONE else (self._last_score if level == STOP else 0.0)
        return RiskResult(level, score, shown, speak, urgent, level != prev)

    def _next_level(self, raw: str) -> str:
        if raw == STOP:
            self._stop_streak += 1
            self._clear_streak = 0
            if self._stop_streak >= self.stop_enter_frames:
                self._level = STOP
            else:
                self._level = CAUTION if self._level != STOP else STOP
            return self._level
        self._stop_streak = 0
        if self._level == STOP:
            self._clear_streak += 1
            if self._clear_streak >= self.clear_frames:
                self._level, self._clear_streak = raw, 0
            return self._level
        self._level = raw
        return raw

    @staticmethod
    def _reason(label, dist, pos):
        d = "" if dist == "unknown" else f", {dist}"
        return f"{label}{d}, {_WHERE.get(pos, 'ahead')}"

    @classmethod
    def _text(cls, level, top):
        if top is None:
            return "Stop." if level == STOP else "Careful."
        _, label, dist, pos = top
        d = "" if dist == "unknown" else f" {dist},"
        lead = "Stop." if level == STOP else "Careful."
        return f"{lead} {label},{d} {_WHERE.get(pos, 'ahead')}.".replace(",,", ",")