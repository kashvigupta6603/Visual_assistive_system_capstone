"""
commands.py - deterministic command understanding.

Team 1's Qwen intent parser knows scene intents (object_presence,
distance_query, text_read, face_query, scene_description) but has NO
navigation intent, so "take me to lab 3" could never reach the planner.
This router adds that, rule-based so that safety-relevant commands
("stop", "repeat", "take me to ...") are fast, offline and never
hallucinated.  Scene questions are mapped to the *same* intent schema Team
1 uses, so ``assistive.scene_queries`` can answer them whether the parse
came from these rules or from Qwen.

English and common Hinglish / Devanagari forms are covered; anything
else returns intent ``unknown`` (the voice path then falls back to Qwen).
"""

from __future__ import annotations

import re
from dataclasses import dataclass, field

from navigation.destinations import normalize
from assistive.punjabi import parse_punjabi


@dataclass
class ParsedCommand:
    intent: str                     # navigate | stop | repeat | where_am_i |
                                    # help | choose | scene | unknown
    raw: str
    destination: str | None = None  # navigate: the place phrase
    choice: str | None = None       # choose: "1", "first", "yes"...
    scene: dict = field(default_factory=dict)   # Team-1 style parse


_STOP = re.compile(
    r"^(please )?(stop|cancel|end|quit|abort|halt)( the)?( navigation| guidance| route| directions)?( please)?$"
    r"|^(i )?(want to |wanna )?(stop|cancel)\b"
    r"|\b(ruko|ruk jao|band karo|रुको|बंद करो|रोक दो)\b"
)

_REPEAT = re.compile(
    r"\b(repeat|say (that )?again|once more|what (was|did you say)|come again|"
    r"what('?s| is) the (instruction|direction)|what next|what do i do( now| next)?|"
    r"dobara|phir se|दोबारा|फिर से)\b"
)

_WHERE = re.compile(
    r"\bwhere am i\b|\bwhere are we\b|\bmy (current )?(location|position)\b|"
    r"\bwhat (floor|room|place) (am i|is this)\b|\bmain kahan hu+n?\b|मैं कहाँ हूँ"
)

_HELP = re.compile(r"^(help|what can you do|commands|options)\b|\bhow (do|can) i (use|talk)\b")
_SAFETY = re.compile(
    r"\b(is it safe|is (the )?(path|way|route|corridor) (safe|clear)|safe to (go|walk|move|proceed)|"
    r"am i (going|about) to (hit|bump|crash)|will i (hit|bump)|is (everything|anything) (safe|dangerous)|"
    r"any danger|is it dangerous)\b"
)

_CHOICE = re.compile(
    r"^(?P<c>yes|yeah|yep|no|nope|first( one)?|second( one)?|third( one)?|fourth( one)?|"
    r"the first|the second|the third|1|2|3|4|5|6|one|two|three|four|ha|haan|nahi|हाँ|नहीं)$"
)

# "take me to X", "navigate to X", "I want to go to X", "where is X" ...
_NAV = [
    re.compile(r"\b(?:take|lead|guide|bring|direct|walk|show|escort) (?:me )?(?:to|towards|toward|into)\s+(?P<d>.+)"),
    re.compile(r"\b(?:navigate|go|head|walk|route|directions?)\s+(?:me\s+)?(?:to|towards|toward|for)\s+(?P<d>.+)"),
    re.compile(r"\bi (?:want|need|have|would like|wanna) to (?:go|get|walk|head|reach)(?: to)?\s+(?P<d>.+)"),
    re.compile(r"\b(?:find|locate)\s+(?:me\s+)?(?:the\s+)?(?P<d>.+)"),
    re.compile(r"\bwhere(?:'s| is| are) (?:the |a )?(?P<d>.+)"),
    re.compile(r"\bhow (?:do i|can i|to) (?:get|go|reach) (?:to )?(?P<d>.+)"),
    # Hinglish: "<place> le chalo / jana hai / jaana hai / kahan hai"
    re.compile(r"(?P<d>.+?)\s+(?:le chalo|le jao|le chaliye|jana hai|jaana hai|pahunchna hai|kahan hai|kidhar hai)\b"),
    re.compile(r"(?P<d>.+?)\s+(?:ले चलो|ले जाओ|जाना है|कहाँ है)\b"),
]

# --- scene queries (mirror Team 1's intent names) ---------------------------
_TEXT = re.compile(r"\b(read|what does (it|this|that) say|written|text|sign|label|likha)\b|क्या लिखा")
_FACE = re.compile(r"\b(who is|who'?s|anyone|anybody|someone|person|people|face|kaun)\b|कौन")
_DIST = re.compile(r"\b(how far|how close|how near|distance|kitni door|kitna door)\b")
_PRESENCE = re.compile(
    r"\b(?:is|are) there (?:a |an |any |some )?(?P<o>[a-z ]+?)(?: (?:in front|near|nearby|around|here|ahead|on|to)\b.*)?$|"
    r"\b(?:do|can) you (?:see|find|spot) (?:a |an |any |the )?(?P<o2>[a-z ]+?)(?: (?:in front|near|nearby|around|here|ahead)\b.*)?$|"
    r"\bkya (?:yahan|yaha|saamne|aage) (?P<o3>[a-z ]+?) hai\b"
)
_SCENE = re.compile(
    r"\b(what('?s| is| do you see)|describe|tell me (about )?|surround|around me|in front of me|"
    r"what do you see|kya hai|saamne kya)\b"
)

_ARTICLES = {"a", "an", "the", "any", "some", "my", "me"}


def _clean_place(text: str) -> str:
    t = normalize(text)
    t = re.sub(r"\b(please|now|right now|thanks|thank you|for me)\b", " ", t)
    return re.sub(r"\s+", " ", t).strip()


class CommandRouter:

    def parse(self, text: str) -> ParsedCommand:

        raw = (text or "").strip()
        t = normalize(raw)

        if not t:
            return ParsedCommand("unknown", raw)
        pj = parse_punjabi(t)
        if pj:
            if pj[0] == "scene":
                return ParsedCommand("scene", raw, scene=pj[1])
            return ParsedCommand(pj[0], raw, destination=pj[1])
        if _STOP.search(t):
            return ParsedCommand("stop", raw)

        if _CHOICE.match(t):
            return ParsedCommand("choose", raw, choice=t)

        if _WHERE.search(t):
            return ParsedCommand("where_am_i", raw)

        if _REPEAT.search(t):
            return ParsedCommand("repeat", raw)
        if _SAFETY.search(t):
            return ParsedCommand("safety", raw)
        if _HELP.search(t):
            return ParsedCommand("help", raw)

        for pattern in _NAV:
            m = pattern.search(t)
            if m:
                dest = _clean_place(m.group("d"))
                if dest and dest not in _ARTICLES:
                    return ParsedCommand("navigate", raw, destination=dest)

        scene = self.parse_scene(t)
        if scene:
            return ParsedCommand("scene", raw, scene=scene)

        return ParsedCommand("unknown", raw)

    # ------------------------------------------------------------------

    @staticmethod
    def parse_scene(t: str) -> dict:
        """Team-1-compatible parse dict, or {} if not a scene question."""

        def mk(intent, target="unknown"):
            return {
                "intent": intent,
                "target_object": target,
                "spatial_context": "none",
                "needs_clarification": False,
                "raw_text": t,
            }

        if _TEXT.search(t):
            return mk("text_read")

        if _DIST.search(t):
            m = re.search(r"\b(?:is|are|to) (?:the |a |an )?(?P<o>[a-z ]+?)$", t)
            target = (m.group("o").strip() if m else "unknown") or "unknown"
            return mk("distance_query", target)

        m = _PRESENCE.search(t)
        if m:
            obj = (m.group("o") or m.group("o2") or m.group("o3") or "").strip()
            obj = " ".join(w for w in obj.split() if w not in _ARTICLES)
            if obj in {"anyone", "anybody", "someone", "person", "people"} or obj.startswith(("person", "people")):
                return mk("face_query")
            if obj:
                return mk("object_presence", obj)

        if _FACE.search(t):
            return mk("face_query")

        if _SCENE.search(t):
            return mk("scene_description")

        return {}
