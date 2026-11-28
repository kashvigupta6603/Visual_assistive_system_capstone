"""context_bridge.py - references and memory for the navigation app.

DestinationResolver maps spoken NAMES to nodes. This bridge handles REFERENCES
("there", "back", "my usual place") and remembers trips.

Hard rules:
  * the bridge never invents a place: node_id always comes from a place that the
    system registered from the map;
  * unsure -> needs_confirmation=True (the caller must ask the user);
  * matching uses WHOLE-UTTERANCE patterns only, so "is there a chair there"
    is never hijacked;
  * deterministic: it never calls an LLM.
The context_understanding module mirrors the state (entities, location, goal,
events); the decisions here come from the bridge's own small memory.
"""
from __future__ import annotations

import json
import threading
import time
import unicodedata
import uuid
from dataclasses import dataclass

try:                                   # the context module is optional at runtime
    from context_understanding import create_session
    from context_understanding.models import (
        ActiveGoal, ContextEvent, Entity, EntityType, EventType)
    _HAVE_CTX = True
except Exception:                      # noqa: BLE001
    _HAVE_CTX = False

NS = uuid.UUID("6f1c2b9e-3d4a-4c57-9a10-5b7e2d0c1a11")


def norm(text) -> str:
    """NFC + casefold; keep letters, digits, combining marks, ZWJ/ZWNJ."""
    text = unicodedata.normalize("NFC", (text or "").casefold())
    out = []
    for ch in text:
        if ch.isalnum() or unicodedata.category(ch) in ("Mn", "Mc") or ch in "\u200c\u200d":
            out.append(ch)
        else:
            out.append(" ")
    return " ".join("".join(out).split())


# Whole-utterance phrase tables. Hindi/Punjabi MUST be verified by a native
# speaker and real recordings before anyone relies on them.
_THERE = [
    "there", "that place", "same place", "same place again", "the same place",
    "go there", "take me there", "take me there again", "go there again",
    "take me to that place", "take me to the same place",
    "wahan", "vahan", "वहाँ", "वहां", "wahan le chalo", "वहाँ ले चलो", "वहां ले चलो",
    "othe", "uthe", "ਉੱਥੇ", "ਉਥੇ", "ਉਸੇ ਥਾਂ", "ਉੱਥੇ ਲੈ ਜਾ", "othe lai ja", "uthe lai ja",
    "ਮੈਨੂੰ ਉੱਥੇ ਲੈ ਜਾ", "ਮੈਨੂੰ ਉਥੇ ਲੈ ਜਾ", "ਉੱਥੇ ਲੈ ਚੱਲੋ", "utthe", "mainu utthe lai ja",
]
_BACK = [
    "back", "go back", "take me back", "take me back again",
    "wapas", "wapas le chalo", "wapas jao", "वापस", "वापस चलो", "वापस ले चलो",
    "ਵਾਪਸ", "ਵਾਪਸ ਲੈ ਜਾ", "ਵਾਪਸ ਚੱਲੋ", "wapas lai ja", "ਵਾਪਿਸ", "ਵਾਪਿਸ ਲੈ ਚੱਲ", "ਵਾਪਿਸ ਲੈ ਜਾ", "ਵਾਪਸ ਲੈ ਚੱਲ", "wapis", "wapis lai chall", "wapis lai ja",
]
_USUAL = [
    "my usual place", "my usual", "take me to my usual place", "usual place",
    "the usual place", "mera roz ka jagah", "रोज़ की जगह", "ਮੇਰੀ ਆਮ ਥਾਂ",
]
_OBJ_REF = [
    "it", "that", "that one", "how far is it", "how far is that", "where is it",
    "what is it", "kitni door hai", "कितनी दूर है", "ਕਿੰਨੀ ਦੂਰ ਹੈ",
]


def _table(phrases):
    return {norm(p) for p in phrases}


_T_THERE, _T_BACK, _T_USUAL, _T_OBJ = (
    _table(_THERE), _table(_BACK), _table(_USUAL), _table(_OBJ_REF))


@dataclass
class ContextInterpretation:
    kind: str = "none"                  # place | back | usual | none
    node_id: str | None = None
    name: str | None = None
    confidence: float = 0.0
    needs_confirmation: bool = False
    reason: str = ""
    via: str = ""                       # which memory produced it


@dataclass
class _Trip:
    origin: str | None
    destination: str
    done: bool = False


class ContextBridge:

    def __init__(self, service=None, object_ttl_s=10.0, min_usual_count=3,
                 clock=time.monotonic):
        self._lock = threading.RLock()
        self._clock = clock
        self.object_ttl_s = object_ttl_s
        self.min_usual_count = min_usual_count
        self._ctx = service if service is not None else (create_session() if _HAVE_CTX else None)
        self._places: dict[str, dict] = {}
        self._location: str | None = None
        self._trip: _Trip | None = None
        self._last_trip: _Trip | None = None
        self._last_dest: str | None = None
        self._counts: dict[str, int] = {}
        self._objects: dict[str, dict] = {}
        self._last_object: str | None = None
        self._sid = getattr(self._ctx, "session_id", None) or uuid.uuid4()

    # ------------------------------------------------------------ mirroring
    def _eid(self, kind, key):
        return uuid.uuid5(NS, f"{kind}:{key}")

    def _mirror(self, entities=(), events=(), goal=None, location_id=None):
        if self._ctx is None:
            return
        try:
            self._ctx.process(entities=entities, events=events, active_goal=goal,
                              current_location_entity_id=location_id,
                              resolve_references=False)
        except Exception:                                  # noqa: BLE001
            pass        # mirroring must never break navigation

    def _event(self, etype, payload, ids=()):
        from datetime import datetime, timezone
        if hasattr(ContextEvent, "create"):
            return ContextEvent.create(event_type=etype, session_id=self._sid,
                                       payload=payload, source="assistive",
                                       related_entity_ids=tuple(ids))
        return ContextEvent(etype, datetime.now(timezone.utc), payload, self._sid)

    # ---------------------------------------------------------------- feed
    def register_place(self, node_id, name, aliases=(), floor=0, node_type="room"):
        with self._lock:
            self._places[node_id] = {"name": name, "floor": floor, "type": node_type}
            if _HAVE_CTX and self._ctx is not None:
                self._mirror(entities=[Entity(
                    id=self._eid("place", node_id), entity_type=EntityType.LOCATION,
                    name=name, source="map",
                    aliases=tuple(a for a in aliases if a and a.strip()),
                    attributes={"node_id": node_id, "floor": floor})])

    def on_location(self, node_id, *_, **__):
        with self._lock:
            if node_id not in self._places or node_id == self._location:
                return
            self._location = node_id
            if _HAVE_CTX and self._ctx is not None:
                eid = self._eid("place", node_id)
                self._mirror(events=[self._event(EventType.LOCATION_CHANGED,
                                                 {"node_id": node_id}, [eid])],
                             location_id=eid)

    def on_destination(self, node_id, *_, origin_node=None, **__):
        with self._lock:
            if node_id not in self._places:
                return
            origin = origin_node or self._location
            self._trip = _Trip(origin, node_id)
            self._last_dest = node_id
            self._counts[node_id] = self._counts.get(node_id, 0) + 1
            if _HAVE_CTX and self._ctx is not None:
                eid = self._eid("place", node_id)
                self._mirror(
                    events=[self._event(EventType.DESTINATION_SELECTED,
                                        {"node_id": node_id, "origin": origin}, [eid])],
                    goal=ActiveGoal("navigate", f"go to {self._places[node_id]['name']}",
                                    target_entity_id=eid))

    def _finish_trip(self, event_type):
        t = self._trip
        if t is not None:
            t.done = True
            self._last_trip = t
        self._trip = None
        if _HAVE_CTX and self._ctx is not None:
            try:
                self._ctx._context_manager.set_goal(None)   # no public clear yet
            except Exception:                                # noqa: BLE001
                pass
            if t is not None and event_type is not None:
                self._mirror(events=[self._event(event_type, {"node_id": t.destination},
                                                 [self._eid("place", t.destination)])])

    def on_arrived(self):
        with self._lock:
            if self._trip is not None:
                self._finish_trip(EventType.GOAL_COMPLETED if _HAVE_CTX else None)

    def on_cancelled(self):
        with self._lock:
            if self._trip is not None:
                self._finish_trip(EventType.GOAL_CANCELLED if _HAVE_CTX else None)

    def on_detections(self, detections):
        now = self._clock()
        with self._lock:
            seen = {}
            for d in detections or []:
                g = (lambda k, dv=None, d=d: d.get(k, dv) if isinstance(d, dict) else getattr(d, k, dv))
                label = str(g("label", "") or "").strip()
                if not label:
                    continue
                conf = float(g("confidence", 0) or 0)
                cur = seen.get(label)
                if cur is None or conf > cur["confidence"]:
                    seen[label] = {"label": label, "position": g("position", "center"),
                                   "distance": g("distance", "unknown"),
                                   "distance_m": g("distance_m", None),
                                   "confidence": conf, "t": now}
            for label, rec in seen.items():
                self._objects[label] = rec
                if _HAVE_CTX and self._ctx is not None:
                    self._mirror(entities=[Entity(
                        id=self._eid("object", label), entity_type=EntityType.OBJECT,
                        name=label, source="perception",
                        confidence=min(1.0, max(0.0, rec["confidence"])))])

    def on_object_mentioned(self, label):
        with self._lock:
            label = (label or "").strip()
            if label:
                self._last_object = label

    def on_utterance(self, text, intent=None):
        pass          # reserved: decisions use place/trip state, not raw text

    def on_response(self, text):
        pass

    # ------------------------------------------------------- understanding
    def _name(self, node_id):
        return self._places.get(node_id, {}).get("name")

    def _result(self, kind, node_id, conf, confirm, reason, via):
        if node_id is None or node_id not in self._places:
            return ContextInterpretation("none", reason="no remembered place")
        return ContextInterpretation(kind, node_id, self._name(node_id), conf,
                                     confirm, reason, via)

    def interpret(self, text) -> ContextInterpretation:
        t = norm(text)
        with self._lock:
            if t in _T_THERE:
                goal_id = self._goal_node()
                if goal_id:
                    return self._result("place", goal_id, 0.9, False,
                                        "active goal", "context")
                last = self._trip.destination if self._trip else self._last_dest
                if last:
                    return self._result("place", last, 0.6, True,
                                        "last destination", "memory")
                return ContextInterpretation("none", reason="nothing to refer to")
            if t in _T_BACK:
                trip = self._trip or self._last_trip
                if trip and trip.origin:
                    return self._result("back", trip.origin, 0.8, False,
                                        "origin of trip", "trip")
                return ContextInterpretation("none", reason="no origin remembered")
            if t in _T_USUAL:
                if not self._counts:
                    return ContextInterpretation("none", reason="no history")
                ranked = sorted(self._counts.items(), key=lambda kv: -kv[1])
                top_id, top_n = ranked[0]
                tie = len(ranked) > 1 and ranked[1][1] == top_n
                if top_n >= self.min_usual_count and not tie:
                    return self._result("usual", top_id, 0.7, True,
                                        f"visited {top_n} times", "history")
                return ContextInterpretation("none", reason="no clear usual place")
        return ContextInterpretation("none")

    def _goal_node(self):
        if self._trip:
            return self._trip.destination
        if _HAVE_CTX and self._ctx is not None:
            try:
                goal = self._ctx.context.active_goal
                if goal is not None and goal.target_entity_id is not None:
                    for nid in self._places:
                        if self._eid("place", nid) == goal.target_entity_id:
                            return nid
            except Exception:                                # noqa: BLE001
                pass
        return None

    # ------------------------------------------------------------- objects
    def is_object_reference(self, text) -> bool:
        return norm(text) in _T_OBJ

    def resolve_object(self, text=None):
        """-> (label | None, ambiguous: bool)."""
        now = self._clock()
        with self._lock:
            fresh = {k: v for k, v in self._objects.items()
                     if now - v["t"] <= self.object_ttl_s}
            if self._last_object and self._last_object in fresh:
                return self._last_object, False
            if not fresh:
                return None, False
            order = {"very close": 0, "close": 1, "far": 2, "unknown": 3}
            ranked = sorted(fresh.values(),
                            key=lambda v: (order.get(v["distance"], 3), -v["confidence"]))
            amb = len(ranked) > 1 and ranked[0]["distance"] == ranked[1]["distance"]
            return ranked[0]["label"], amb

    # ------------------------------------------------------------ misc/save
    def frequent_destinations(self, n=3):
        with self._lock:
            return sorted(self._counts.items(), key=lambda kv: -kv[1])[:n]

    def snapshot(self) -> dict:
        with self._lock:
            return {"location": self._location, "last_destination": self._last_dest,
                    "trip": None if not self._trip else vars(self._trip).copy(),
                    "counts": dict(self._counts), "places": len(self._places)}

    def save(self, path):
        with self._lock, open(path, "w", encoding="utf-8") as f:
            json.dump({"counts": self._counts, "last_destination": self._last_dest}, f)

    def load(self, path):
        try:
            with open(path, encoding="utf-8") as f:
                d = json.load(f)
        except (OSError, ValueError):
            return
        with self._lock:
            self._counts = {k: int(v) for k, v in d.get("counts", {}).items()
                            if k in self._places}
            ld = d.get("last_destination")
            self._last_dest = ld if ld in self._places else None