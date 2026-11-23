"""
scene_queries.py - answers to "what's around me" style questions.

Ported from ``resolve_voice_query`` in ``src/main.py`` (Team 1).  That
function lived inside a script that imports every GPU model at module
load, so nothing else could reuse it; here it is a pure function over the
integration contracts.

Honesty rules: answers describe what was *detected in the latest frame*
and say so when nothing was analysed; distance words are relative.
"""

from __future__ import annotations

from assistive.contracts import PerceptionResult

_DIST_WORDS = {
    "very close": "very close",
    "close": "close",
    "far": "farther away",
    "unknown": "at an unknown distance",
}


def _match(target: str, label: str) -> bool:
    target, label = target.lower().strip(), label.lower().strip()
    return bool(target) and (target in label or label in target)


def summarize(p: PerceptionResult) -> str:
    parts = []
    if p.detections:
        items = [
            f"{d.label} on the {d.position}, {_DIST_WORDS.get(d.distance, d.distance)}"
            for d in p.detections[:4]
        ]
        parts.append("I can see " + "; ".join(items) + ".")
    if p.faces:
        faces = [f"{f.get('name', 'someone')} on the {f.get('position', 'center')}" for f in p.faces[:3]]
        parts.append("People: " + ", ".join(faces) + ".")
    if p.scene_text:
        parts.append("Text: " + p.scene_text)
    return " ".join(parts) if parts else "I don't see anything notable right now."


def answer(
    parsed: dict,
    perception: PerceptionResult | None,
    perception_available: bool,
    read_text=None,
) -> str:
    """
    ``read_text`` - optional zero-arg callable that runs OCR on the
    latest frame on demand (OCR is too slow to run on every frame).
    """

    if not perception_available or perception is None:
        return ("Object detection is not running in this mode, so I cannot "
                "describe the surroundings. Navigation still works.")

    if parsed.get("needs_clarification"):
        return "I am not sure what you asked. Please repeat it."

    intent = parsed.get("intent", "unknown")
    target = str(parsed.get("target_object", "unknown")).lower()

    if intent == "text_read":
        text = read_text() if read_text else perception.scene_text
        return text or "I cannot find readable text."

    if intent == "face_query":
        if not perception.faces:
            return "I do not see any faces."
        names = [f"{f.get('name', 'someone')} on the {f.get('position', 'center')}"
                 for f in perception.faces[:3]]
        return "I can see " + ", ".join(names) + "."

    if intent == "scene_description":
        return summarize(perception)

    if intent == "object_presence":
        if target == "unknown":
            return "I could not tell which object you mean."
        for d in perception.detections:
            if _match(target, d.label):
                return (f"Yes, I can see a {d.label} on the {d.position}, "
                        f"{_DIST_WORDS.get(d.distance, d.distance)}.")
        return f"I cannot see a {target} right now."

    if intent == "distance_query":
        pool = perception.detections
        if target != "unknown":
            pool = [d for d in pool if _match(target, d.label)]
            if not pool:
                return f"I cannot see a {target} to judge its distance."
        if not pool:
            return "I do not see any objects."
        d = pool[0]
        return (f"The {d.label} looks {_DIST_WORDS.get(d.distance, d.distance)}. "
                "This is only a rough estimate.")

    return "I could not understand that question."
