"""ocr_match.py - match text read from a sign to places on the map (strict, never invents).

A door plate says "LAB 3" while the map says "Computer Lab 3". Rules:
  * the sign text must contain the whole place name, OR be a token-subset of it with at least a digit
    or two words ("lab 3" yes, "lab" no);
  * every number on either side must agree (LAB 3 never matches Lab 2);
  * otherwise only a very close spelling (OCR typo) counts.
The result is informational: it never changes the user's tag-based position.
"""
from __future__ import annotations

import re
from difflib import SequenceMatcher

from navigation.destinations import normalize


def _digits(tokens):
    return {t for t in tokens if any(c.isdigit() for c in t)}


def match_places(text: str, nodes, min_ratio: float = 0.88) -> list:
    segments = [s for s in re.split(r"[|\n]", text or "") if s.strip()]
    if text and len(segments) > 1:
        segments.append(text)
    found = {}
    for seg in segments:
        s = normalize(seg)
        s_tok = set(s.split())
        if not s_tok:
            continue
        for n in nodes:
            for cand in [n.name, *getattr(n, "aliases", [])]:
                c = normalize(cand)
                c_tok = set(c.split())
                if len(c) < 3 or _digits(c_tok) != _digits(s_tok) and _digits(c_tok) - s_tok:
                    continue
                if _digits(s_tok) - c_tok:
                    continue
                score = 0.0
                if f" {c} " in f" {s} ":
                    score = 1.0
                elif s_tok <= c_tok and (_digits(s_tok) or len(s_tok) >= 2):
                    score = 0.95
                else:
                    r = SequenceMatcher(None, s, c).ratio()
                    score = r if r >= min_ratio else 0.0
                if score:
                    found[n.id] = max(found.get(n.id, (0, None))[0], score), n
    return [n for _, n in sorted(found.values(), key=lambda x: -x[0])]