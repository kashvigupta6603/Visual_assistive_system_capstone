"""scene_describer.py - natural-language scene answers, grounded in real perception facts.

The model only PHRASES facts we give it (objects, positions, distances, OCR text,
recognised people). A deterministic guard rejects any answer that claims the way is
safe/clear or names an object that is not in the facts; the caller then falls back
to the plain template answer. Never raises.
"""
from __future__ import annotations

import json
import re
import time

SYSTEM = """You describe what a camera sees to a blind person. Use ONLY the facts in the JSON. Rules:
- Mention only objects listed in "objects" / "text" / "people". Never add objects, doors, stairs or walls that are not listed.
- Say where they are (left, right, ahead) and roughly how close ("very close", "close", "far"; metres only if given).
- Never say the way is safe, clear, free, or that there is no obstacle. If "objects" is empty say you do not detect anything, and that the camera can miss things.
- If asked to read text, give the "text" exactly; if it is empty say you could not read any text.
- If "text_not_checked" is true you have NOT read any text: do not say there is no text, and do not offer or ask anything. Just describe the objects.
- "[unclear]" in the text means one word could not be read: say that it was unclear and never guess it.
- Answer the question asked, in at most 2 short sentences, in the language "reply_language" (pa = Punjabi in Gurmukhi script, hi = Hindi in Devanagari, en = English). Plain text only."""

_FORBID_EN = re.compile(r"\b(safe|safely|clear|free of|no obstacles?|nothing in your way|unobstructed)\b", re.I)
_FORBID_PA = ("ਸੇਫ", "ਸੁਰੱਖਿਅਤ", "ਸਾਫ਼", "ਸਾਫ", "ਖਾਲੀ", "सुरक्षित", "साफ़", "साफ", "खाली")
_WATCH = ["person", "people", "man", "woman", "chair", "table", "bottle", "laptop", "door", "stairs", "staircase",
          "wall", "window", "bench", "couch", "sofa", "bag", "backpack", "car", "bicycle", "dog", "cat", "tv",
          "cup", "book", "phone", "plant", "suitcase"]
_ALIASES = {"people": "person", "man": "person", "woman": "person", "sofa": "couch", "staircase": "stairs",
            "phone": "cell phone", "bag": "backpack"}


def lang_of(text: str) -> str:
    t = text or ""
    if any("\u0a00" <= c <= "\u0a7f" for c in t):
        return "pa"
    if any("\u0900" <= c <= "\u097f" for c in t):
        return "hi"
    return "en"


def violates(text: str, facts: dict) -> str | None:
    """-> reason string if the answer must be rejected, else None."""
    if _FORBID_EN.search(text) or any(w in text for w in _FORBID_PA):
        return "claims_safe_or_clear"
    have = {str(o.get("label", "")).lower() for o in facts.get("objects", [])}
    have |= {"person"} if facts.get("people") else set()
    low = text.lower()
    for w in _WATCH:
        if re.search(rf"\b{re.escape(w)}\b", low) and _ALIASES.get(w, w) not in have and w not in have:
            return f"invented:{w}"
    return None


class SceneDescriber:

    def __init__(self, llm):
        self._llm = llm                     # an LLMIntent: shares its client, model and settings
        self.last_error: str | None = None
        self.last_latency_ms: float | None = None

    @property
    def available(self) -> bool:
        return self._llm is not None and self._llm.available

    def describe(self, question: str, kind: str, target, facts: dict, language: str | None = None) -> str | None:
        if not self.available:
            return None
        lang = language or lang_of(question)
        user = json.dumps({"question": question, "question_kind": kind, "asked_about": target,
                           "reply_language": lang, "facts": facts}, ensure_ascii=False)
        kw = dict(messages=[{"role": "system", "content": SYSTEM}, {"role": "user", "content": user}],
                  model=self._llm.model, temperature=0.2, max_tokens=180,
                  request_options={"timeout_in_seconds": self._llm.timeout_s, "max_retries": 0})
        if self._llm.effort and self._llm.effort != "off":
            kw["reasoning_effort"] = self._llm.effort
        variants = [kw, {k: v for k, v in kw.items() if k != "reasoning_effort"}] if "reasoning_effort" in kw else [kw]
        t0 = time.monotonic()
        text = None
        for v in variants:
            try:
                text = (self._llm._client.chat.completions(**v).choices[0].message.content or "").strip()
                break
            except Exception as exc:                          # noqa: BLE001
                self.last_error = f"{type(exc).__name__}: {str(getattr(exc, 'body', None) or exc)[:200]}"
                if getattr(exc, "status_code", None) != 400:
                    return None
        self.last_latency_ms = round((time.monotonic() - t0) * 1000)
        if not text:
            return None
        why = violates(text, facts)
        if why:
            self.last_error = f"guard:{why}"
            return None
        self.last_error = None
        return text