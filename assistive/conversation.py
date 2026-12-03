"""Short-term conversation memory shared by all modules."""
from __future__ import annotations
import time
from collections import deque
from threading import Lock

# seconds a remembered fact about the WORLD may still be used as a reference
_TTL = {"place": 600, "person": 120, "object": 60, "scene": 60}


class ConversationMemory:
    def __init__(self, max_turns: int = 12, clock=time.monotonic):
        self._clock = clock
        self._turns = deque(maxlen=max_turns)
        self._slots: dict = {}
        self._lock = Lock()

    def add_turn(self, user, intent, reply, language="en", entities=None):
        now = self._clock()
        with self._lock:
            self._turns.append({
                "t": now, "user": (user or "")[:200], "intent": intent or "",
                "reply": (reply or "")[:300], "lang": language or "en"})
            for kind, val in (entities or {}).items():
                if kind in _TTL and val:
                    self._slots[kind] = (str(val)[:200], now)

    def slot(self, kind):
        with self._lock:
            item = self._slots.get(kind)
        if not item:
            return None
        val, t = item
        return val if self._clock() - t <= _TTL.get(kind, 60) else None

    def recent(self, n: int = 4):
        now = self._clock()
        with self._lock:
            turns = list(self._turns)[-n:]
        return [dict(t, age=round(now - t["t"])) for t in turns]

    def context_for_llm(self, n: int = 4) -> str:
        lines = []
        for t in self.recent(n):
            lines.append(f'{t["age"]}s ago user: "{t["user"]}" -> {t["intent"]}; '
                         f'assistant: "{t["reply"]}"')
        live = [f"{k}={self.slot(k)}" for k in _TTL if self.slot(k)]
        if live:
            lines.append("Still-valid references: " + "; ".join(live))
        if not lines:
            return ""
        return ("Recent conversation (use ONLY to resolve words like it, that, "
                "there, him, her, again, what about. Never invent facts):\n"
                + "\n".join(lines))

    def clear(self):
        with self._lock:
            self._turns.clear()
            self._slots.clear()