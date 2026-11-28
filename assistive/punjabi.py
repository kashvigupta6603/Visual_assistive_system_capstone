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
REPEAT = [_n(x) for x in ("ਦੁਬਾਰਾ ਦੱਸੋ", "ਦੁਬਾਰਾ", "ਫਿਰ ਤੋਂ ਦੱਸੋ", "ਫੇਰ ਦੱਸੋ", "dubara dasso", "dubara")]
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


def parse_punjabi(t: str):
    """t is already normalised. -> (intent, destination|None) or None."""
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
    hit = _earliest(padded, GO_VERBS) or _earliest(padded, WHERE_IS)
    if hit:
        dest = _place_query(padded[: hit[0]])
        if dest:
            return "navigate", dest
    return None