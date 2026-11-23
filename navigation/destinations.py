"""
destinations.py - resolve a spoken/typed place name to a graph node.

The planner only understands node ids ("lab1").  People say "computer
lab one", "the HOD's office", "boys toilet on the first floor".  This
module bridges the two using only the map itself (node names, node ids
and ``aliases.json``), deterministically and fully offline.

Outcomes (``Resolution.status``)
    resolved   exactly one best destination
    ambiguous  several equally good destinations -> ask the user
    unknown    nothing plausible; ``suggestions`` may hold near misses

Embeddings (Sentence Transformers) were discussed for this step.  They
are intentionally NOT used: the vocabulary is a few dozen known names, the
rules below handle it deterministically, and the whole step must work
without model downloads.  ``DestinationResolver.score`` is the single
place to plug one in later.
"""

from __future__ import annotations

import difflib
import unicodedata
import re
from dataclasses import dataclass, field

from navigation.models import Graph, Node

_FILLER = {
    "the", "a", "an", "please", "to", "towards", "toward", "at", "in",
    "my", "me", "go", "take", "navigate", "office's", "room", "of", "on", "is",
}

_FLOORS = {"ground": 0, "first": 1, "second": 2, "third": 3,
           "0": 0, "1": 1, "2": 2, "3": 3,
           "zero": 0, "one": 1, "two": 2, "three": 3}

_NUMBER_WORDS = {"one": "1", "two": "2", "three": "3", "four": "4",
                 "five": "5", "six": "6"}


def normalize(text):
    """NFC + casefold; keep letters, digits and combining marks
    (Gurmukhi/Devanagari vowel signs) and ZWJ/ZWNJ; everything else -> space."""
    text = unicodedata.normalize("NFC", (text or "").casefold())
    out = []
    for ch in text:
        if ch.isalnum() or unicodedata.category(ch) in ("Mn", "Mc") or ch in "\u200c\u200d":
            out.append(ch)
        else:
            out.append(" ")
    return " ".join("".join(out).split())


def _canon_tokens(text: str) -> list[str]:
    """normalised tokens with number words turned into digits."""
    return [_NUMBER_WORDS.get(t, t) for t in normalize(text).split()]


def extract_floor_hint(text: str) -> tuple[str, int | None]:
    """
    Pull "first floor" / "floor 1" / "ground floor" out of a query.

    Returns (query_without_floor_words, floor_or_None).
    """
    t = normalize(text)

    m = re.search(r"\b(ground|first|second|third|zero|one|two|three)\s+floor\b", t) \
        or re.search(r"\bfloor\s+(\d|zero|one|two|three)\b", t)

    if not m:
        return t, None

    floor = _FLOORS[m.group(1)]
    t = (t[: m.start()] + " " + t[m.end():]).strip()
    return re.sub(r"\s+", " ", t), floor


@dataclass
class Candidate:
    node_id: str
    name: str
    floor: int
    score: float
    node_type: str = ""

    def to_dict(self) -> dict:
        return {
            "node_id": self.node_id,
            "name": self.name,
            "floor": self.floor,
            "score": round(self.score, 3),
            "type": self.node_type,
        }


@dataclass
class Resolution:
    status: str                              # resolved | ambiguous | unknown
    query: str
    node_id: str | None = None
    candidates: list[Candidate] = field(default_factory=list)
    suggestions: list[Candidate] = field(default_factory=list)
    floor_hint: int | None = None

    @property
    def resolved(self) -> bool:
        return self.status == "resolved"


class DestinationResolver:

    EXACT = 1.0
    CONTAINS = 0.9
    FUZZY_MIN = 0.78          # difflib ratio needed to count as a match
    SUGGEST_MIN = 0.5
    TIE_MARGIN = 0.05

    def __init__(self, graph: Graph) -> None:
        self._graph = graph
        self._names: dict[str, list[str]] = {}
        for node in graph.nodes.values():
            names = {node.id.replace("_", " "), node.name, *node.aliases}
            self._names[node.id] = sorted(
                {normalize(n) for n in names if n.strip()}
            )

    # ------------------------------------------------------------------ API

    def catalog(self) -> list[dict]:
        """Every node a user may ask for (for the frontend picker)."""
        out = []
        for node in sorted(self._graph.nodes.values(),
                           key=lambda n: (n.floor, n.name)):
            out.append({
                "node_id": node.id,
                "name": node.name,
                "floor": node.floor,
                "type": node.node_type,
                "aliases": list(node.aliases),
            })
        return out

    def get(self, node_id: str) -> Node | None:
        return self._graph.nodes.get(node_id)

    def resolve(
        self,
        query: str,
        current_floor: int | None = None,
    ) -> Resolution:
        """
        Resolve ``query``.  ``current_floor`` (if known) breaks ties only
        between equally good candidates - the caller must still tell the
        user which floor was chosen.
        """
        if not query or not query.strip():
            return Resolution("unknown", query or "")

        # a literal node id always wins ("lab1", "lift_g")
        raw = query.strip()
        if raw in self._graph.nodes:
            node = self._graph.nodes[raw]
            return Resolution(
                "resolved", raw, node_id=raw,
                candidates=[self._cand(node, 1.0)],
            )

        cleaned, floor_hint = extract_floor_hint(raw)
        tokens = [t for t in _canon_tokens(cleaned) if t not in _FILLER]
        cleaned = " ".join(tokens)

        if not cleaned:
            return Resolution("unknown", raw, floor_hint=floor_hint)

        scored: list[Candidate] = []
        near: list[Candidate] = []

        for node in self._graph.nodes.values():
            s = self.score(cleaned, tokens, node)
            if s >= self.FUZZY_MIN:
                scored.append(self._cand(node, s))
            elif s >= self.SUGGEST_MIN:
                near.append(self._cand(node, s))

        if floor_hint is not None:
            on_floor = [c for c in scored if c.floor == floor_hint]
            if on_floor:
                scored = on_floor
            elif scored:
                # the user asked for a floor where nothing matches
                near = scored + near
                scored = []

        if not scored:
            near.sort(key=lambda c: -c.score)
            return Resolution("unknown", raw, suggestions=near[:3],
                              floor_hint=floor_hint)

        scored.sort(key=lambda c: (-c.score, c.floor, c.name))
        best = scored[0].score
        top = [c for c in scored if best - c.score <= self.TIE_MARGIN]

        if len(top) > 1 and current_floor is not None:
            same = [c for c in top if c.floor == current_floor]
            if len(same) == 1:
                top = same

        if len(top) == 1:
            return Resolution("resolved", raw, node_id=top[0].node_id,
                              candidates=top, floor_hint=floor_hint)

        return Resolution("ambiguous", raw, candidates=top[:6],
                          floor_hint=floor_hint)

    # ----------------------------------------------------------- scoring

    def score(self, cleaned: str, tokens: list[str], node: Node) -> float:
        """
        Best similarity between the query and any name of the node.
        Plug a semantic-embedding scorer in here if ever needed.
        """
        best = 0.0
        qset = set(tokens)

        for name in self._names[node.id]:
            name_tokens = [t for t in _canon_tokens(name) if t not in _FILLER]
            name_clean = " ".join(name_tokens)

            if not name_clean:
                continue

            if cleaned == name_clean:
                return self.EXACT

            nset = set(name_tokens)

            # every query word appears in the name ("washroom" in
            # "girls washroom first floor") -> contains
            if qset and qset <= nset:
                best = max(best, self.CONTAINS)
                continue

            ratio = difflib.SequenceMatcher(None, cleaned, name_clean).ratio()
            best = max(best, ratio * 0.97)

        return best

    @staticmethod
    def _cand(node: Node, score: float) -> Candidate:
        return Candidate(node.id, node.name, node.floor, score, node.node_type)
