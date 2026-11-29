"""punjabi.py - deterministic Punjabi command rules (Gurmukhi + romanised, codemix).

Whole-token matching (no \\b: it breaks on Indic scripts). The place phrase is
only a QUERY: the DestinationResolver still validates it, so unknown places are
rejected. The word lists below were built from real Sarvam transcripts and
MUST be checked by a native Punjabi speaker.
"""
from __future__ import annotations

from navigation.destinations import normalize


def _n(s: str) -> str:
    return normalize(s)


def _pad(s: str) -> str:
    return f" {s} "


STOP = [_n(x) for x in ("ਰੁਕੋ", "ਰੁਕ ਜਾ", "ਰੁਕ ਜਾਓ", "ਬੰਦ ਕਰੋ", "ruko", "ruk jao", "ruk ja")]
REPEAT = [_n(x) for x in ("ਦੁਬਾਰਾ ਦੱਸੋ", "ਦੁਬਾਰਾ", "ਫਿਰ ਤੋਂ ਦੱਸੋ", "ਫੇਰ ਦੱਸੋ", "dubara dasso", "dubara", "ਮੈਂ ਕੀ ਕਰਾਂ", "ਮੈਂ ਕੀ ਕਰਾਂਗਾ", "ਸਮਝ ਨਹੀਂ ਆ", "ਸਮਝ ਨਹੀ ਆ")]
WHERE = [_n(x) for x in ("ਮੈਂ ਕਿੱਥੇ ਹਾਂ", "ਮੈਂ ਕਿੱਥੇ ਆਂ", "ਮੈਂ ਕਿੱਥੇ ਆ", "main kithe haan",
                         "main kitthe haan", "main kitthe aan", "main kithe aan")]

# verbs that END a navigation phrase: "<place> <verb>"
GO_VERBS = [_n(x) for x in (
    "ਲੈ ਜਾ", "ਲੈ ਜਾਓ", "ਲੈ ਚੱਲੋ", "ਲੈ ਚੱਲ", "ਲੈ ਚਲੋ", "ਲੈ ਚੱਲੀਏ", "ਜਾਣਾ ਹੈ", "ਜਾਣਾ ਆ", "ਜਾਣਾ ਏ",
    "lai ja", "lai jao", "lai chalo", "lai challo", "lai chall")]
# verbs for "where is <place>": "<place> <verb>"
WHERE_IS = [_n(x) for x in ("ਕਿੱਥੇ ਹੈ", "ਕਿੱਥੇ ਆ", "ਕਿੱਥੇ ਏ", "kithe hai", "kitthe hai", "kitthe aa", "kithe aa")]

FILLER = {_n(x) for x in ("ਮੈਨੂੰ", "ਮੈਂ", "ਕਿਰਪਾ", "ਕਰਕੇ", "ਜੀ", "ਹੁਣ", "mainu", "main", "ji", "please")}
POSTPOS = {_n(x) for x in ("ਨੂੰ", "ਤੱਕ", "ਵੱਲ", "ਤੇ", "ਉੱਤੇ", "ਦਾ", "ਦੀ", "ਦੇ", "nu", "tak", "val", "te", "da", "di")}
# words that mean "that place / back", handled by the ContextBridge instead
REFERENCE = {_n(x) for x in ("ਉੱਥੇ", "ਉਥੇ", "ਇੱਥੇ", "ਵਾਪਸ", "ਵਾਪਿਸ", "wapas", "wapis", "utthe", "othe", "uthe")}

# Gurmukhi -> English words for the place QUERY (the resolver validates the result)
WORDS = {_n(k): v for k, v in {
    "ਲੈਬ": "lab", "ਲਿਫਟ": "lift", "ਰਿਸੈਪਸ਼ਨ": "reception", "ਦਫ਼ਤਰ": "office", "ਦਫਤਰ": "office",
    "ਬਾਥਰੂਮ": "bathroom", "ਵਾਸ਼ਰੂਮ": "washroom", "ਸੀੜ੍ਹੀਆਂ": "stairs", "ਪੌੜੀਆਂ": "stairs",
    "ਇੱਕ": "1", "ਦੋ": "2", "ਤਿੰਨ": "3", "ਚਾਰ": "4", "ਪੰਜ": "5", "ਛੇ": "6", "tinn": "3", "teen": "3",
    "daftar": "office", "ਐੱਚ ਓ ਡੀ": "hod", "ਐਚ ਓ ਡੀ": "hod",
}.items()}

_ROMAN_TRIGGERS = [_n(x) for x in ("lai ja", "lai jao", "lai chalo", "lai challo", "lai chall",
                                    "kithe hai", "kitthe hai", "kitthe aa", "kithe aa", "dubara", "ruko",
                                    "main kithe haan", "main kitthe aan")]


def _has_gurmukhi(t: str) -> bool:
    return any("\u0a00" <= ch <= "\u0a7f" for ch in t)


def _contains(padded: str, phrases) -> bool:
    return any(_pad(p) in padded for p in phrases)


def _earliest(padded: str, phrases):
    best = None
    for p in phrases:
        i = padded.find(_pad(p))
        if i != -1 and (best is None or i < best[0]):
            best = (i, p)
    return best


def _place_query(before: str) -> str | None:
    s = _pad(before.strip())
    for _ in range(2):
        for k, v in WORDS.items():
            s = s.replace(_pad(k), _pad(v))
    toks = [w for w in s.split() if w not in FILLER and w not in POSTPOS]
    if not toks or any(w in REFERENCE for w in toks):
        return None
    return " ".join(toks)

# ---- scene / perception questions (same intent schema as Team 1 / scene_queries) ----
SCENE_DESC = [_n(x) for x in (
    "ਸਾਹਮਣੇ ਕੀ ਹੈ", "ਸਾਹਮਣੇ ਕੀ ਪਿਆ", "ਅੱਗੇ ਕੀ ਹੈ", "ਅੱਗੇ ਕੀ ਪਿਆ", "ਆਲੇ ਦੁਆਲੇ ਕੀ", "ਆਸ ਪਾਸ ਕੀ",
    "ਕੀ ਹੋ ਰਿਹਾ", "ਕੀ ਕਰਦੇ ਪਏ", "ਕੀ ਦਿਸ ਰਿਹਾ", "ਕੀ ਦਿਖ ਰਿਹਾ", "ਕੀ ਦਿੱਸਦਾ", "ਮੇਰੇ ਆਲੇ ਦੁਆਲੇ", "ਕੋਈ ਚੀਜ਼ ਪਈ", "ਕੋਈ ਚੀਜ਼")]
FACE = [_n(x) for x in ("ਕੌਣ ਖੜਾ", "ਕੌਣ ਖੜ੍ਹਾ", "ਕੌਣ ਹੈ", "ਕੌਣ ਆ", "ਕੋਈ ਖੜਾ", "ਕੋਈ ਖੜ੍ਹਾ", "ਕੋਈ ਹੈ ਕੀ",
                         "ਕੋਈ ਬੰਦਾ", "ਕੋਈ ਇਨਸਾਨ", "ਕੋਈ ਵਿਅਕਤੀ")]
TEXT_READ = [_n(x) for x in ("ਕੀ ਲਿਖਿਆ", "ਕੀ ਲਿਖਿਆ ਹੈ", "ਇਹ ਪੜ੍ਹ", "ਪੜ੍ਹ ਕੇ ਸੁਣਾ", "ਪੜ੍ਹੋ", "ਪੜ੍ਹ ਦੇ")]
DISTANCE = [_n(x) for x in ("ਕਿੰਨੀ ਦੂਰ", "ਕਿੰਨਾ ਦੂਰ", "ਕਿੰਨੀ ਦੂਰੀ", "kinni door", "kitni door")]
OBJECTS = {_n(k): v for k, v in {
    "ਕੁਰਸੀ": "chair", "ਮੇਜ਼": "table", "ਬੋਤਲ": "bottle", "ਲੈਪਟਾਪ": "laptop", "ਕਿਤਾਬ": "book",
    "ਗੱਡੀ": "car", "ਬੈਂਚ": "bench", "ਸੋਫਾ": "couch", "ਬੈਗ": "backpack", "ਸਾਈਕਲ": "bicycle",
    "chair": "chair", "table": "table", "bottle": "bottle", "laptop": "laptop", "bench": "bench",
}.items()}


def _scene(intent: str, target: str, t: str) -> dict:
    return {"intent": intent, "target_object": target, "spatial_context": "none",
            "needs_clarification": False, "raw_text": t}


def _parse_scene_pa(t: str, padded: str):
    obj = next((v for k, v in OBJECTS.items() if _pad(k) in padded), None)
    if _contains(padded, TEXT_READ):
        return _scene("text_read", "unknown", t)
    if _contains(padded, DISTANCE):
        return _scene("distance_query", obj or "unknown", t)
    if _contains(padded, FACE):
        return _scene("face_query", "unknown", t)
    if obj:
        return _scene("object_presence", obj, t)
    if _contains(padded, SCENE_DESC):
        return _scene("scene_description", "unknown", t)
    return None


def _all_hits(padded: str, phrases):
    hits = []
    for p in phrases:
        start = 0
        while True:
            i = padded.find(_pad(p), start)
            if i == -1:
                break
            hits.append((i, i + len(p) + 1, p))
            start = i + 1
    return sorted(hits)

# ---- safety questions: answered with a fixed honest reply, never "safe"/"clear" ----
SAFETY_SUBSTR = [_n(x) for x in ("ਟਕਰਾ", "ਖ਼ਤਰ", "safe", "ਸੇਫ", "ਸੁਰੱਖਿਅਤ", "ਰਸਤਾ ਖਾਲੀ", "ਰਸਤਾ ਸਾਫ", "ਰਸਤਾ ਠੀਕ",
                                   "ਡਿੱਗ ਤਾਂ ਨਹੀਂ")]
# "<place> ਜਾਣਾ" (without "ਹੈ") counts as navigation only when a real place word is present
GO_WEAK = [_n("ਜਾਣਾ")]
PLACE_WORDS = {"lab", "lift", "reception", "office", "bathroom", "washroom", "stairs", "hod", "toilet", "canteen"}


def parse_punjabi(t: str):
    """t is already normalised. -> (intent, destination|None | scene dict) or None."""
    if not t:
        return None
    padded = _pad(t)
    if not (_has_gurmukhi(t) or _contains(padded, _ROMAN_TRIGGERS)):
        return None
    if _contains(padded, STOP):
        return "stop", None
    if _contains(padded, WHERE):
        return "where_am_i", None
    if _contains(padded, REPEAT):
        return "repeat", None
    if any(x in t for x in SAFETY_SUBSTR):
        return "safety", None
    hits = _all_hits(padded, GO_VERBS) or _all_hits(padded, WHERE_IS)
    if hits:
        # the user may correct themselves ("lab, lab 3 lai chall"): the LAST clause wins
        last = hits[-1]
        prev_end = max((h[1] for h in hits[:-1]), default=0)
        dest = _place_query(padded[prev_end:last[0]])
        if dest:
            return "navigate", dest
    weak = _all_hits(padded, GO_WEAK)
    if weak:
        dest = _place_query(padded[: weak[0][0]])
        if dest and PLACE_WORDS & set(dest.split()):
            return "navigate", dest
    scene = _parse_scene_pa(t, padded)
    if scene:
        return "scene", scene
    return None

REPEAT += [_n(x) for x in (
    "ਸੱਜੇ ਮੁੜਨਾ", "ਖੱਬੇ ਮੁੜਨਾ", "ਸੱਜੇ ਮੁੜਾਂ", "ਖੱਬੇ ਮੁੜਾਂ", "ਸੱਜੇ ਜਾਂ ਖੱਬੇ", "ਖੱਬੇ ਜਾਂ ਸੱਜੇ",
    "ਕਿੱਧਰ ਮੁੜਨਾ", "ਕਿਧਰ ਮੁੜਨਾ", "ਕਿੱਥੋਂ ਮੁੜਨਾ", "ਕਿਹੜੇ ਪਾਸੇ ਮੁੜਨਾ", "ਕਿਹੜੇ ਪਾਸੇ ਜਾਣਾ")]