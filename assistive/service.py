"""
service.py - the orchestrator that makes both teams' modules one system.

    camera frame ──► TagDetector ──► LocalizationEngine ─┐
                 └─► Perception ──► RiskAssessor         │
    text / voice ──► CommandRouter ─► DestinationResolver ┼─► NavigationEngine
                         └─► ContextBridge (there/back/usual)   (planner + guidance)
    everything the user should hear/see  ◄── events ◄─────┘

Rules enforced here (handover §3.2, §4.4, §9):
  * a pose that is no longer backed by a recent tag observation is
    reported as STALE / LOST and never used for confident guidance;
  * every failure (bad frame, unknown tag, unknown/ambiguous/unreachable
    destination, missing models) becomes an explicit message - nothing
    silently produces a valid-looking answer;
  * simulated tag scans are labelled as simulated everywhere.
"""

from __future__ import annotations
from assistive.llm_intent import LLMIntent

import threading
import time
from collections import deque
from collections.abc import Callable

import cv2
import numpy as np

from assistive import scene_queries
from assistive.commands import CommandRouter, ParsedCommand
from assistive.config import AssistiveConfig
from assistive.contracts import (
    CommandResult,
    Detection,
    Event,
    FrameQuality,
    PerceptionResult,
    TagObservation,
    Warning_,
)
from assistive.perception import LitePerception, build_perception
from assistive.safety import SafetyMonitor
from assistive.risk import RiskAssessor, STOP
from assistive.context_bridge import ContextBridge            # CTX (edit 1)
from assistive.conversation import ConversationMemory
from assistive.tags import TagDetector
from assistive.voice import VoiceBackend

from navigation.config import NavigationConfig
from navigation.destinations import DestinationResolver
from navigation.engine.navigation_engine import NavigationEngine
from navigation.engine.navigation_state import NavigationState
from navigation.guidance.context_generator import ContextGenerator
from navigation.guidance.landmark_generator import LandmarkGenerator
from navigation.localization.localization_engine import LocalizationEngine
from navigation.localization.status import LocalizationState
from navigation.models import Instruction
from navigation.planner.dijkstra import DijkstraPlanner
from navigation.planner.graph_loader import GraphLoader, resolve_path
from assistive.scene_describer import SceneDescriber, lang_of
from assistive.faces import FaceService, clean_name, describe_people
from assistive.ocr_match import match_places
from assistive.ocr_match import match_places, suggest_for_unclear
from src.vqa import ocr_enhance
from assistive.speech_out import SpeechOut

class FrameError(ValueError):
    """The submitted frame could not be decoded."""


_HAZARD_WORDS = ("slippery", "handrail", "wet", "careful", "caution", "warning")
_RELATION_WORDS = {"friend", "brother", "sister", "mother", "father", "mom", "dad", "person",
                   "ਦੋਸਤ", "ਸਹੇਲੀ", "ਯਾਰ", "ਭਰਾ", "ਭੈਣ", "ਮਾਂ", "ਪਿਤਾ", "ਬੰਦਾ", "ਕੁੜੀ", "ਮੁੰਡਾ",
                   "दोस्त", "भाई", "बहन", "माँ", "पिता"}
_FLOOR_NAMES = {0: "ground floor", 1: "first floor", 2: "second floor", 3: "third floor"}


def floor_name(n: int) -> str:
    return _FLOOR_NAMES.get(n, f"floor {n}")


def _ordinal_index(text: str) -> int | None:
    words = {
        "1": 0, "one": 0, "first": 0, "first one": 0, "the first": 0,
        "2": 1, "two": 1, "second": 1, "second one": 1, "the second": 1,
        "3": 2, "three": 2, "third": 2, "third one": 2, "the third": 2,
        "4": 3, "four": 3, "fourth": 3, "fourth one": 3,
        "5": 4, "6": 5,
    }
    return words.get(text.strip().lower())


class AssistiveSystem:

    def __init__(
        self,
        config: AssistiveConfig | None = None,
        perception=None,
        tag_detector: TagDetector | None = None,
        voice: VoiceBackend | None = None,
        clock: Callable[[], float] = time.monotonic,
    ) -> None:

        self.cfg = config or AssistiveConfig.from_env()
        self._clock = clock
        self._lock = threading.RLock()
        self._perc_lock = threading.Lock()

        # ---- Team 2: map, localization, planning, guidance ------------
        self.nav_cfg = NavigationConfig()
        self.graph = GraphLoader(self.cfg.maps_root).load_building(
            self.cfg.campus, self.cfg.building
        )
        apriltags = resolve_path(
            self.cfg.maps_root / self.cfg.campus / self.cfg.building / "apriltags.json"
        )
        self.localization = LocalizationEngine(
            apriltag_file=apriltags,
            graph=self.graph,
            config=self.nav_cfg,
            clock=clock,
        )
        self.navigation = NavigationEngine(
            graph=self.graph,
            planner=DijkstraPlanner(self.nav_cfg),
            localization=self.localization,
            config=self.nav_cfg,
        )
        self.resolver = DestinationResolver(self.graph)

        # ---- Team 1: perception / voice (optional) ---------------------
        self.tags = tag_detector or TagDetector()
        self.perception = perception or build_perception(self.cfg)
        self.voice = voice or VoiceBackend(self.cfg)
        self.router = CommandRouter()
        self.safety = SafetyMonitor(self.cfg, clock=clock)
        self.risk = RiskAssessor(clock=clock, caution_at=0.40, min_conf=0.55, min_height=0.30)

        # CTX (edit 2): references and memory ("there", "back", "usual")
        self.context = ContextBridge(clock=clock)
        self.memory = ConversationMemory()
        self.llm = LLMIntent()
        self.describer = SceneDescriber(self.llm)
        self._tls = threading.local()          # per-request scratch (description made outside the lock)
        self.faces = FaceService(clock=clock)
        self.speech = SpeechOut()          # translation + Sarvam text-to-speech (cached on disk)        
        ocr_enhance.set_vocab([w for n in self.graph.nodes.values()
                               for w in " ".join([n.name, *getattr(n, "aliases", [])]).lower().split()])        
        self._pending_enroll: dict | None = None
        self._latest_frame_t = -1e9        
        for _n in self.graph.nodes.values():
            self.context.register_place(
                _n.id, _n.name, list(getattr(_n, "aliases", [])), _n.floor, _n.node_type)
        
        if hasattr(self.voice, "set_keyterms"):
            self.voice.set_keyterms([n.name for n in self.graph.nodes.values()])    

        # ---- runtime state --------------------------------------------
        self._events: deque[Event] = deque(maxlen=self.cfg.event_buffer)
        self._seq = 0
        self._pending_choice: dict | None = None
        self._pending_destination: str | None = None
        self._announced = LocalizationState.NONE
        self._pose_source = "none"                 # camera | simulation | none
        self._frame_id = 0
        self._invalid_frames = 0

        self._latest_frame: np.ndarray | None = None
        self._latest_tags: list[TagObservation] = []
        self._perception: PerceptionResult | None = None
        self._perception_at = -1e9

        events = self.navigation.events
        events.instruction_changed.subscribe(self._on_instruction)
        events.rerouted.subscribe(self._on_rerouted)
        events.arrived.subscribe(self._on_arrived)

        self._tag_nodes = {
            tid: self.localization.database.get_node_id(tid)
            for tid in self._known_tag_ids()
        }

        if not self.tags.available:
            self._log(f"AprilTag detection unavailable: {self.tags.error}")

    # ====================================================================
    # events
    # ====================================================================

    def _emit(
        self,
        kind: str,
        text: str = "",
        priority: str = "normal",
        category: str = "status",
        data: dict | None = None,
    ) -> Event:
        with self._lock:
            self._seq += 1
            ev = Event(self._seq, kind, text, priority, category, time.time(), data or {})
            self._events.append(ev)
            return ev

    def _say(self, text: str, priority: str = "normal", category: str = "status", **data) -> Event:
        return self._emit("speech", text, priority, category, data)

    def _log(self, text: str) -> None:
        self._emit("log", text, "info", "status")

    def events_since(self, seq: int = 0) -> list[dict]:
        with self._lock:
            return [e.to_dict() for e in self._events if e.seq > seq]

    @property
    def last_seq(self) -> int:
        return self._seq

    # ---- navigation-engine callbacks ------------------------------------

    def _speech_for(self, ins: Instruction) -> str:
        parts = [ins.text]
        if ins.direction == "arrived":
            extra = LandmarkGenerator.destination_description(ins.next_node)
            if extra:
                parts.append(extra)
        elif self.nav_cfg.enable_context:
            # Only real hazards are spoken.  ContextGenerator's keyword list
            # also matches "lift"/"stairs"/"elevator", which would read out
            # harmless notes such as "Lift available." at every lift.
            safety = ContextGenerator.safety_message(ins.next_node)
            if safety and any(w in safety.lower() for w in _HAZARD_WORDS):
                parts.append(safety)
        return " ".join(parts)

    def _on_instruction(self, ins: Instruction) -> None:
        if self.risk.level == STOP:
            return          # stay silent while stopped; the user can say "repeat"
        if ins.direction == "arrived":
            return                              # _on_arrived speaks it
        self._say(self._speech_for(ins), category="instruction",
                  instruction=self._ins_dict(ins))

    def _on_rerouted(self, route) -> None:
        text = "You have left the planned route. I found a new route."
        ins = self.navigation.current_instruction()
        if ins:
            text += " " + self._speech_for(ins)
        self._say(text, "urgent", "instruction")

    def _on_arrived(self, route) -> None:
        self.context.on_arrived()                                # CTX (edit 5)
        dest = route.nodes[-1]
        text = f"You have arrived at {dest.name}."
        extra = LandmarkGenerator.destination_description(dest)
        self._say(f"{text} {extra}".strip(), category="instruction", arrived=True)

    # ====================================================================
    # helpers
    # ====================================================================

    def _known_tag_ids(self) -> list[int]:
        return sorted(self.localization.database._tags)          # noqa: SLF001

    @property
    def _session(self):
        return self.navigation.session

    def _navigating(self) -> bool:
        s = self._session
        return s is not None and s.state.active

    @staticmethod
    def _ins_dict(ins: Instruction | None, index: int | None = None, total: int | None = None) -> dict | None:
        if ins is None:
            return None
        return {
            "text": ins.text,
            "direction": ins.direction,
            "distance": round(ins.distance, 1),
            "landmark": ins.landmark,
            "context": ins.context,
            "from": ins.current_node.id,
            "to": ins.next_node.id,
            "index": index,
            "total": total,
        }

    @staticmethod
    def _age_text(age: float | None) -> str:
        if age is None:
            return ""
        if age < 60:
            return f"{round(age)} seconds ago"
        return f"{round(age / 60)} minutes ago"

    # ====================================================================
    # frames
    # ====================================================================

    @staticmethod
    def decode(data: bytes) -> np.ndarray:
        arr = np.frombuffer(data, np.uint8)
        frame = cv2.imdecode(arr, cv2.IMREAD_COLOR) if arr.size else None
        if frame is None or frame.size == 0:
            raise FrameError("could not decode image")
        return frame

    def assess_quality(self, frame: np.ndarray) -> FrameQuality:
        gray = cv2.cvtColor(frame, cv2.COLOR_BGR2GRAY)
        small = cv2.resize(gray, (320, max(1, int(320 * gray.shape[0] / gray.shape[1]))))
        brightness = float(small.mean())
        sharpness = float(cv2.Laplacian(small, cv2.CV_64F).var())
        return FrameQuality(
            brightness=round(brightness, 1),
            sharpness=round(sharpness, 1),
            low_light=brightness < self.cfg.low_light_brightness,
            blurry=sharpness < self.cfg.blur_variance,
        )

    def process_frame(self, data: bytes | np.ndarray) -> dict:
        """
        Full pipeline for one camera frame.  Raises ``FrameError`` for
        undecodable input (the server turns that into HTTP 400).
        """
        try:
            frame = data if isinstance(data, np.ndarray) else self.decode(data)
        except FrameError:
            with self._lock:
                self._invalid_frames += 1
                if self._invalid_frames == 5:
                    self._say("The camera is sending unreadable images.", category="error")
            raise

        quality = self.assess_quality(frame)

        observations = self.tags.detect(frame) if self.tags.available else []
        for o in observations:
            o.known = o.tag_id in self._tag_nodes

        perception, fresh = self._run_perception(frame)

        with self._lock:
            self._invalid_frames = 0
            self._frame_id += 1
            mark = self._seq
            self._latest_frame = frame
            self._latest_frame_t = self._clock()            
            self._latest_tags = observations

            known = sorted(
                (o for o in observations if o.known),
                key=lambda o: -_polygon_area(o.corners),        # nearest tag first
            )
            unknown = [o.tag_id for o in observations if not o.known]
            if unknown:
                self._log(f"Ignored unregistered tag id(s): {unknown}")

            if known:
                self._apply_tags([o.tag_id for o in known], source="camera")
            if self.faces.enrolling:
                fe = self.faces.feed(frame)
                if fe:
                    self._say(fe["message"], "normal", "status")
            warnings = []
            if fresh:
                _st = self.localization.status().state
                _loc = ("lost" if _st == LocalizationState.LOST
                        else "stale" if _st == LocalizationState.STALE else "fresh")
                _r = self.risk.assess(perception.detections, _loc, quality.ok)
                self.context.on_detections(perception.detections)    # CTX (edit 3)
                if _r.speak:
                    warnings.append(Warning_(code="risk_" + _r.level, text=_r.speak, urgent=_r.urgent))
            warnings += self.safety.quality(quality, tag_visible=bool(known))
            for w in warnings:
                self._say(w.text, "urgent" if w.urgent else "normal", "warning", code=w.code)

            self.tick()

            return {
                "ok": True,
                "frame_id": self._frame_id,
                "quality": quality.to_dict(),
                "tags": [o.to_dict() for o in observations],
                "unknown_tags": unknown,
                "detections": [d.to_dict() for d in perception.detections],
                "faces": perception.faces,
                "perception": {
                    "backend": self.perception.name,
                    "available": self.perception.available,
                    "fresh": fresh,
                    "ran": perception.ran,
                },
                "localization": self._loc_dict(),
                "navigation": self._nav_dict(brief=True),
                "warnings": [w.to_dict() for w in warnings],
                "engine": self.engine_state(),
                "events": self.events_since(mark),
                "last_seq": self._seq,
            }

    # ---- perception rate limiting --------------------------------------

    def _run_perception(self, frame) -> tuple[PerceptionResult, bool]:
        now = self._clock()
        due = (now - self._perception_at) >= self.cfg.perception_interval

        if self.perception.available and due and self._perc_lock.acquire(blocking=False):
            try:
                result = self.perception.analyze(frame)
                self._perception = result
                self._perception_at = self._clock()
                return result, True
            finally:
                self._perc_lock.release()

        # Re-use the previous result only while it is recent enough to
        # still describe the scene (never present old detections as live).
        if self._perception is not None and (now - self._perception_at) < 2.0:
            return self._perception, False

        return PerceptionResult(), False

    # ====================================================================
    # localization
    # ====================================================================

    def simulate_tag(self, tag_id: int) -> dict:
        """
        Inject a tag observation without a camera (demo / testing).
        Always labelled as simulated; can be disabled by configuration.
        """
        if not self.cfg.allow_simulation:
            return {"ok": False, "error": "simulation_disabled",
                    "message": "Simulated tag scans are disabled."}
        if tag_id not in self._tag_nodes:
            return {"ok": False, "error": "unknown_tag",
                    "message": f"Tag {tag_id} is not in the tag database."}
        with self._lock:
            mark = self._seq
            self._apply_tags([tag_id], source="simulation")
            self.tick()
            return {"ok": True, "simulated": True,
                    "localization": self._loc_dict(),
                    "navigation": self._nav_dict(brief=True),
                    "events": self.events_since(mark),
                    "last_seq": self._seq}

    def _apply_tags(self, tag_ids: list[int], source: str) -> None:
        """Feed real or simulated tag ids into localization/navigation."""

        before = self.localization.status().state
        sim = " (simulated)" if source == "simulation" else ""

        if self._navigating():
            pose = self.navigation.update_localization(tag_ids)
        else:
            pose = self.localization.localize(tag_ids)

        if pose is None:
            return

        self._pose_source = source
        self.context.on_location(pose.node.id)                   # CTX (edit 4)

        if before in (LocalizationState.NONE, LocalizationState.LOST):
            self._say(
                f"I found your position{sim}: {pose.node.name}, {floor_name(pose.floor)}.",
                category="status", simulated=source == "simulation",
            )
        self._announced = LocalizationState.FRESH

        if self._pending_destination and not self._navigating():
            node_id, self._pending_destination = self._pending_destination, None
            result = self._begin_navigation(node_id)
            self._say(result.message, category="instruction")
            return

        if self._navigating():
            self._check_reroute()

    def _check_reroute(self) -> None:
        nav = self.navigation
        if nav.state != NavigationState.NAVIGATING or not nav.should_reroute():
            return

        if self._session.reroute_count >= self.nav_cfg.max_reroutes:
            nav.stop_navigation(reset_localization=False)
            self._say("I have had to reroute too many times, so I stopped. "
                      "Please ask again from where you are.", "urgent", "error")
            return

        try:
            nav.reroute()
        except ValueError:
            nav.stop_navigation(reset_localization=False)
            self._say("I can no longer find a route from here. Navigation stopped.",
                      "urgent", "error")

    def tick(self) -> None:
        """Announce localization degradation exactly once per change."""
        status = self.localization.status()
        state = status.state

        if state == self._announced:
            return

        if state == LocalizationState.LOST and (self._navigating() or self._pending_destination):
            self._say(
                "I have lost your position. Please stop and point the camera at a "
                "nearby tag. I will not give directions until I find one.",
                "urgent", "error",
            )
        elif state == LocalizationState.STALE and self._navigating():
            self._log("Position not re-confirmed recently (stale).")

        self._announced = state

    # ====================================================================
    # commands
    # ====================================================================

    def handle_command(self, text: str, source: str = "text") -> dict:
        parsed = self.router.parse(text)
        llm = self._llm_for(parsed)            # network call: done OUTSIDE the lock
        self._prepare_scene(parsed, llm)
        self._prepare_faces(parsed, llm)
        self._prepare_ocr(parsed, llm)
        with self._lock:
            self.tick()
            mark = self._seq
            result = self._dispatch(parsed, llm)
            out = self._finish(result, mark, transcript=text if source != "text" else None)
            self._remember_turn(text, result, llm)
            return out

    def _remember_turn(self, text, result, llm) -> None:
        intent = (result.intent or "")
        ents = {}
        last = self.context.snapshot().get("last_destination")
        if last in self.graph.nodes:
            ents["place"] = self.graph.nodes[last].name
        if "scene" in intent and result.ok:
            ents["scene"] = result.message
        if "face" in intent and result.ok:
            ents["person"] = result.message
        lang = (llm or {}).get("language") or "en"
        self.memory.add_turn(text, intent, result.message, lang, ents)
        
    def _finish(self, result: CommandResult, mark: int, **extra) -> dict:
        self._say(result.message, "normal",
                  "answer" if result.ok else "error",
                  intent=result.intent)
        out = result.to_dict()
        out["events"] = self.events_since(mark)
        out["last_seq"] = self._seq
        out["data"].update({k: v for k, v in extra.items() if v is not None})
        return out
    
    def _dispatch(self, p: ParsedCommand, llm: dict | None = None) -> CommandResult:
        self._expire_pending()

        # CTX (edit 8): "there" / "back" / "my usual place" (whole utterance only)
        ref = self.context.interpret(p.raw)
        if ref.kind != "none":
            return self._navigate_context(ref)

        if p.intent == "stop":
            return self.stop()
        if p.intent == "repeat":
            return self.repeat()
        if p.intent == "where_am_i":
            return self.where_am_i()
        if p.intent == "help":
            return CommandResult(True, "help", (
                "You can say: take me to lab three; where am I; repeat; stop. "
                "You can also ask what is around me."))
        if p.intent == "choose":
            return self._choose(p.choice or "")
        if p.intent == "navigate":
            return self.navigate_text(p.destination or "")
        if p.intent == "scene" and not llm:
            return self._scene(p.scene)
        if p.intent == "safety":
            return self.safety_answer()
        # Not a recognised command: it may be a bare place name ("lab 1")
        # or an answer to a pending "which one?".
        if self._pending_choice:
            picked = (self._match_pending_by_name(p.raw)
                      or self._match_pending_by_floor(p.raw))
            if picked:
                return self._begin_navigation(picked)

        res = self.resolver.resolve(p.raw, self._current_floor())
        if res.status in ("resolved", "ambiguous"):
            return self._navigate_resolution(res)

        if llm:
            return self._dispatch_llm(llm, p)
        return CommandResult(False, "unknown",
                             "I did not understand. Try saying take me to the reception.")
    # ---- individual intents ---------------------------------------------

    def _current_floor(self) -> int | None:
        st = self.localization.status()
        return st.floor if st.state.usable else None

    def navigate_text(self, place: str) -> CommandResult:
        res = self.resolver.resolve(place, self._current_floor())
        return self._navigate_resolution(res)

    def navigate_node(self, node_id: str) -> dict:
        """Explicit destination chosen in the UI picker."""
        with self._lock:
            mark = self._seq
            if node_id not in self.graph.nodes:
                r = CommandResult(False, "navigate", f"There is no destination called {node_id}.")
            else:
                r = self._begin_navigation(node_id)
            return self._finish(r, mark)

    def _navigate_resolution(self, res) -> CommandResult:

        if res.status == "resolved":
            return self._begin_navigation(res.node_id)

        if res.status == "ambiguous":
            self._pending_choice = {
                "candidates": [c.to_dict() for c in res.candidates],
                "expires": self._clock() + self.cfg.pending_choice_timeout,
            }
            options = ". ".join(
                f"{i + 1}: {c.name}, {floor_name(c.floor)}"
                for i, c in enumerate(res.candidates)
            )
            return CommandResult(
                True, "navigate",
                f"There are several matches. Say the number. {options}.",
                needs_clarification=True,
                candidates=self._pending_choice["candidates"],
            )

        hint = ""
        if res.suggestions:
            hint = " Did you mean " + " or ".join(
                f"{c.name}, {floor_name(c.floor)}" for c in res.suggestions
            ) + "?"
        return CommandResult(False, "navigate",
                             f"I do not know a place called {res.query}.{hint}")

    def _begin_navigation(self, node_id: str) -> CommandResult:
        self._pending_choice = None
        dest = self.graph.nodes[node_id]
        status = self.localization.status()
        pose = self.localization.current_pose

        if pose is None or not status.state.usable:
            self._pending_destination = node_id
            why = ("I have lost your position" if status.state == LocalizationState.LOST
                   else "I do not know where you are yet")
            return CommandResult(
                True, "navigate",
                f"Going to {dest.name}, {floor_name(dest.floor)}. {why}. "
                "Point the camera at a nearby tag and I will start.",
                data={"awaiting_localization": True, "destination": dest.id},
            )

        if pose.node.id == node_id:
            self._pending_destination = None
            return CommandResult(True, "navigate", f"You are already at {dest.name}.")

        if self._session is not None and self._session.state.active:
            self.navigation.stop_navigation(reset_localization=False)

        try:
            route = self.navigation.start_navigation(pose.node.id, node_id)
        except (ValueError, KeyError) as exc:
            self._pending_destination = None
            return CommandResult(
                False, "navigate",
                f"I cannot find a route from {pose.node.name} to {dest.name}. {exc}",
            )

        self._pending_destination = None
        self.context.on_destination(node_id, origin_node=pose.node.id)   # CTX (edit 6)
        session = self._session
        session.pose = pose
        session.mark_visited(pose.node)

        meters = round(route.total_distance)
        secs = route.estimated_time
        duration = "under a minute" if secs < 60 else f"about {round(secs / 60)} minutes"
        floors = sorted({n.floor for n in route.nodes})
        floor_note = " You will change floors." if len(floors) > 1 else ""
        stale = ""
        if status.state == LocalizationState.STALE:
            stale = (f" Your position was last confirmed {self._age_text(status.age)}; "
                     "scan a tag to confirm it.")

        first = self.navigation.current_instruction()
        first_text = self._speech_for(first) if first else ""

        return CommandResult(
            True, "navigate",
            f"Route to {dest.name}, {floor_name(dest.floor)}: {meters} meters, "
            f"{duration}.{floor_note}{stale} {first_text}".strip(),
            data={"destination": dest.id, "route": [n.id for n in route.nodes]},
        )

    def _scene_dict_from_llm(self, llm: dict, raw: str) -> dict:
        kind = {"description": "scene_description", "presence": "object_presence",
                "distance": "distance_query", "read_text": "text_read",
                "people": "face_query"}.get(llm.get("scene_kind") or "description", "scene_description")
        return {"intent": kind, "target_object": llm.get("object") or "unknown",
                "spatial_context": "none", "needs_clarification": False, "raw_text": raw}

    def _scene_facts(self, perc) -> dict:
        objs = []
        for d in getattr(perc, "detections", []) or []:
            m = getattr(d, "distance_m", None)
            objs.append({"label": d.label, "position": d.position, "distance": d.distance,
                         "metres": round(m, 1) if isinstance(m, (int, float)) else None})
        txt = getattr(perc, "scene_text", "") or ""
        return {"objects": objs, "text": txt, "text_not_checked": not txt,
                "people": list(getattr(perc, "faces", []) or [])}

    def _prepare_scene(self, parsed: ParsedCommand, llm: dict | None) -> None:
        """Phrase the scene answer with the model OUTSIDE the lock; _scene() uses it if present."""
        self._tls.scene_text = None
        d = self._effective_scene(parsed, llm)
        describer = getattr(self, "describer", None)
        if (not d or d["intent"] in ("face_query", "text_read") or describer is None
                or not describer.available or not self.perception.available):
            return
        perc = self._perception
        if perc is None or self._clock() - self._perception_at > 5.0:
            return
        lang = (llm or {}).get("language") or lang_of(parsed.raw)
        text = describer.describe(parsed.raw, d["intent"], d.get("target_object"),
                                  self._scene_facts(perc), lang)
        print(f"[SCENE] {parsed.raw!r} -> {text!r} | err={describer.last_error}")
        self._tls.scene_text = text

    def _prepare_faces(self, parsed: ParsedCommand, llm: dict | None) -> None:
        """On-demand recognition, done OUTSIDE the lock; the answer is picked up by _scene/_face_result."""
        d = self._effective_scene(parsed, llm)
        if not d or d["intent"] != "face_query":
            return
        self._tls.scene_text = None
        if self._clock() - self._latest_frame_t > 3.0:
            self._tls.scene_text = "I have no recent camera image. Please turn the camera on."
            return
        people = self.faces.identify(self._latest_frame)
        if people is None:
            return
        text = describe_people(people)
        lang = (llm or {}).get("language") or lang_of(parsed.raw)
        dsc = getattr(self, "describer", None)
        if people and lang != "en" and dsc is not None and dsc.available:
            facts = {"objects": [], "text": "",
                     "people": [{"name": p["name"], "position": p["position"]} for p in people]}
            text = dsc.describe(parsed.raw, "face_query", None, facts, lang) or text
        self._tls.scene_text = text

    def _face_result(self) -> CommandResult:
        text = getattr(self._tls, "scene_text", None)
        self._tls.scene_text = None
        if text:
            return CommandResult(True, "face", text)
        return CommandResult(False, "face", "Face recognition is not available: "
                             + (self.faces.error or "the face model is not loaded") + ".")

    def _ask_enroll(self, name) -> CommandResult:
        n = clean_name(name)
        if n and n.lower() in _RELATION_WORDS:
            n = None        
        if not self.faces.available:
            return CommandResult(False, "remember_face", f"Face memory is not available: {self.faces.error}.")
        if not n:
            return CommandResult(False, "remember_face",
                                 "Please say: remember this person as, and then their name.")
        self._pending_enroll = {"name": n, "expires": self._clock() + self.cfg.pending_choice_timeout}
        return CommandResult(
            True, "remember_face",
            f"Is {n} aware and happy for me to remember their face? "
            "I store it only on this device. Say yes or no.", needs_clarification=True)

    def _enroll_answer(self, choice: str) -> CommandResult:
        pend, self._pending_enroll = self._pending_enroll, None
        if choice.strip().lower() in {"yes", "yeah", "yep", "ha", "haan", "हाँ"}:
            if self.faces.start_enroll(pend["name"]):
                return CommandResult(True, "remember_face",
                                     f"Okay. Keep {pend['name']} alone in front of the camera and hold still for a few seconds.")
            return CommandResult(False, "remember_face", "I could not start face memory.")
        return CommandResult(True, "remember_face", "Okay, I will not save anything.")

    def _forget_faces(self, person) -> CommandResult:
        p = (person or "").strip()
        if p.lower() in {"all", "everyone", "everybody", "all faces", "ਸਾਰੇ", "सब"}:
            n = self.faces.forget_all()
            return CommandResult(True, "forget_face",
                                 "I deleted all saved faces." if n else "I had no saved faces.")
        if not p:
            return CommandResult(False, "forget_face",
                                 "Please say the name of the person to forget, or say forget everyone.")
        ok = self.faces.forget(p)
        return CommandResult(ok, "forget_face",
                             f"I deleted the saved face of {p}." if ok else f"I do not have anyone called {p}.")

    def _read_frame_text(self, frame) -> str:
        try:
            return self.perception.read_text(frame) or ""
        except TypeError:
            return self.perception.read_text() or ""
        except Exception as exc:                                  # noqa: BLE001
            print(f"[OCR] failed: {type(exc).__name__}: {exc}")
            return ""

    def _prepare_ocr(self, parsed: ParsedCommand, llm: dict | None) -> None:
        """'Read this sign': full-frame OCR on the latest frame, OUTSIDE the lock (a few seconds on CPU)."""
        d = self._effective_scene(parsed, llm)
        if not d or d["intent"] != "text_read":
            return
        self._tls.scene_text = None
        if self._clock() - self._latest_frame_t > 3.0:
            self._tls.scene_text = "I have no recent camera image. Please turn the camera on."
            return
        if not self.perception.available:
            self._tls.scene_text = "Reading text needs the camera analysis, which is off in this mode."
            return
        text = self._read_frame_text(self._latest_frame).strip()
        matches = match_places(text, self.graph.nodes.values())
        if not text:
            msg = "I could not read any text. Hold the camera steady, closer to the sign, in good light."
        else:
            shown = text.replace(" | ", ", ").replace("[unclear]", "an unclear word")
            msg = f"I can read: {shown}."
            phrases = [n.name for n in self.graph.nodes.values()]
            for line in text.split(" | "):
                sug = suggest_for_unclear(line, phrases) if "[unclear]" in line else None
                if sug:
                    msg += f" One word was unclear. The sign may say {sug}, but I am not sure."
                    break
            if matches:
                msg += " That matches " + " or ".join(m.name for m in matches[:2]) + " on the map."
        lang = (llm or {}).get("language") or lang_of(parsed.raw)
        dsc = getattr(self, "describer", None)
        if text and lang != "en" and dsc is not None and dsc.available:
            msg = dsc.describe(parsed.raw, "text_read", None,
                               {"objects": [], "text": text, "people": []}, lang) or msg
        print(f"[OCR] {text!r} matches={[m.id for m in matches]}")
        self._tls.scene_text = msg

    def _effective_scene(self, parsed: ParsedCommand, llm: dict | None) -> dict | None:
        """The scene question to answer: the model's reading wins; the rules' guess is only the fallback."""
        if llm:
            if llm.get("intent") == "scene":
                return self._scene_dict_from_llm(llm, parsed.raw)
            if llm.get("intent") == "face":
                return {"intent": "face_query", "target_object": "unknown", "spatial_context": "none",
                        "needs_clarification": False, "raw_text": parsed.raw}
            return None
        return parsed.scene if parsed.intent == "scene" else None
    
    def _llm_context(self) -> dict:
        pose = self.localization.current_pose
        ins = self.navigation.current_instruction() if self._navigating() else None
        last = self.context.snapshot().get("last_destination")
        return {
            "places": [{"id": n.id, "name": n.name, "aliases": list(getattr(n, "aliases", []))[:4]}
                       for n in self.graph.nodes.values()],
            "location": pose.node.name if pose else None,
            "navigating": self._navigating(),
            "instruction": ins.text if ins else None,
            "last_destination": self.graph.nodes[last].name if last in self.graph.nodes else None,
            "asking_confirmation": bool(self._pending_choice),
            "conversation": self.memory.context_for_llm(),
        }

    def _llm_for(self, parsed: ParsedCommand) -> dict | None:
        """Ask the language model only when the fast rules did not understand."""
        llm = getattr(self, "llm", None)
        if llm is None or not llm.available or parsed.intent not in ("unknown", "scene"):
            return None
        if self.resolver.resolve(parsed.raw, self._current_floor()).status in ("resolved", "ambiguous"):
            return None                       # a plain place name: the resolver handles it
        out = llm.interpret(parsed.raw, self._llm_context())
        print(f"[LLM] {parsed.raw!r} -> {out} | err={llm.last_error} | {llm.last_latency_ms} ms")
        return out

    def _dispatch_llm(self, llm: dict, p: ParsedCommand) -> CommandResult:
        """Map the model's intent onto the existing handlers. Fixed code validates every place."""
        from types import SimpleNamespace
        it = llm["intent"]
        if it == "stop":
            return self.stop()
        if it == "repeat":
            return self.repeat()
        if it == "where_am_i":
            return self.where_am_i()
        if it == "safety":
            return self.safety_answer()
        if it == "help":
            return self._dispatch(ParsedCommand("help", p.raw))
        if it in ("yes", "no"):
            return self._choose(it)
        if it in ("back", "there", "usual"):
            phrase = {"back": "take me back", "there": "take me there", "usual": "my usual place"}[it]
            ref = self.context.interpret(phrase)
            if ref.kind != "none":
                return self._navigate_context(ref)
            return CommandResult(False, it, "I do not remember a place for that yet.")
        if it == "navigate":
            if llm.get("place"):
                res = self.resolver.resolve(llm["place"], self._current_floor())
                if res.status in ("resolved", "ambiguous"):
                    return self._navigate_resolution(res)
            pid = llm.get("place_id")
            if pid in self.graph.nodes:       # the model's guess: always confirm first
                return self._navigate_context(SimpleNamespace(
                    node_id=pid, name=self.graph.nodes[pid].name, needs_confirmation=True))
            return CommandResult(False, "navigate",
                                 "I could not tell which place you mean. Please say the place name again.")
        if it == "scene":
            return self._scene(self._scene_dict_from_llm(llm, p.raw))
        if it == "face":
            return self._face_result()
        if it == "remember_face":
            return self._ask_enroll(llm.get("person"))
        if it == "forget_face":
            return self._forget_faces(llm.get("person"))
        return CommandResult(False, "unknown",
                             "I did not understand. Try saying take me to the reception.")
    
    def _navigate_context(self, ref) -> CommandResult:           # CTX (edit 9)
        """'there' / 'back' / 'my usual place'. Unsure -> ask first."""
        if not ref.needs_confirmation:
            return self._begin_navigation(ref.node_id)
        cand = {"node_id": ref.node_id, "name": ref.name,
                "floor": self.graph.nodes[ref.node_id].floor}
        self._pending_choice = {
            "candidates": [cand],
            "expires": self._clock() + self.cfg.pending_choice_timeout,
        }
        return CommandResult(
            True, "navigate",
            f"Do you mean {ref.name}, {floor_name(cand['floor'])}? Say yes or no.",
            needs_clarification=True, candidates=[cand])

    def _choose(self, choice: str) -> CommandResult:
        if self._pending_enroll and not self._pending_choice:
            return self._enroll_answer(choice)        
        if not self._pending_choice:
            return CommandResult(False, "choose", "There is nothing to choose right now.")

        cands = self._pending_choice["candidates"]
        low = choice.strip().lower()

        if low in {"no", "nope", "nahi", "नहीं"}:
            self._pending_choice = None
            return CommandResult(True, "choose", "Okay, cancelled.")

        if low in {"yes", "yeah", "yep", "ha", "haan", "हाँ"}:
            if len(cands) == 1:
                return self._begin_navigation(cands[0]["node_id"])
            return CommandResult(False, "choose", "Please say the number of the place.",
                                 needs_clarification=True, candidates=cands)

        idx = _ordinal_index(low)
        if idx is None or idx >= len(cands):
            return CommandResult(False, "choose", f"Please choose a number from 1 to {len(cands)}.",
                                 needs_clarification=True, candidates=cands)

        return self._begin_navigation(cands[idx]["node_id"])

    def _match_pending_by_name(self, raw: str) -> str | None:
        res = self.resolver.resolve(raw)
        ids = {c["node_id"] for c in self._pending_choice["candidates"]}
        if res.status == "resolved" and res.node_id in ids:
            return res.node_id
        return None

    _FLOOR0 = {"0", "zero", "ground", "ਜ਼ੀਰੋ", "ਜ਼ੀਰੋ", "ਗਰਾਊਂਡ", "ਗਰਾਉਂਡ",
               "ज़ीरो", "जीरो", "ग्राउंड", "ग्राउन्ड", "ਸਿਫਰ", "शून्य", "०", "੦"}
    _FLOOR1 = {"1", "upper", "ਉੱਪਰ", "ऊपर", "१", "੧"}
    _FLOOR1_WITH_WORD = {"first", "one", "ਪਹਿਲੀ", "ਪਹਿਲਾ", "ਇੱਕ", "ਇੱਕ", "एक", "पहली", "पहला"}
    _FLOOR_WORDS = {"floor", "level", "ਫਲੋਰ", "ਮੰਜ਼ਿਲ", "ਮੰਜ਼ਿਲ", "फ्लोर", "मंज़िल", "मंजिल"}

    def _match_pending_by_floor(self, raw: str) -> str | None:
        """Pick among the OFFERED candidates by floor ("floor 0", "ground", "upper")."""
        import re
        if not self._pending_choice:
            return None
        toks = {t for t in re.split(r"[\s,.!?।:;]+", (raw or "").strip().lower()) if t}
        has_floor_word = bool(toks & self._FLOOR_WORDS)
        want = None
        if toks & self._FLOOR0:
            want = 0
        elif toks & self._FLOOR1 or (has_floor_word and toks & self._FLOOR1_WITH_WORD):
            want = 1
        if want is None:
            return None
        hits = []
        for c in self._pending_choice["candidates"]:
            node = self.graph.nodes.get(c["node_id"])
            fl = c.get("floor", getattr(node, "floor", None))
            if fl == want:
                hits.append(c["node_id"])
        return hits[0] if len(hits) == 1 else None   # only an unambiguous match
    
    def _expire_pending(self) -> None:
        if self._pending_choice and self._clock() > self._pending_choice["expires"]:
            self._pending_choice = None
        if self._pending_enroll and self._clock() > self._pending_enroll["expires"]:
            self._pending_enroll = None

    def stop(self) -> CommandResult:
        had = self._navigating() or self._pending_destination or self._pending_choice
        self._pending_destination = None
        self._pending_choice = None
        self._pending_enroll = None
        self.faces.cancel()        
        if had:                                                  # CTX (edit 7)
            self.context.on_cancelled()
        if self._navigating():
            self.navigation.stop_navigation(reset_localization=False)
        return CommandResult(True, "stop",
                             "Navigation stopped." if had else "Nothing is running.")

    def repeat(self) -> CommandResult:
        if self._pending_destination:
            return CommandResult(True, "repeat",
                                 "I am still looking for a tag to find your position.")
        if not self._navigating():
            s = self._session
            if s is not None and s.state == NavigationState.ARRIVED:
                return CommandResult(True, "repeat", "You have already arrived.")
            return CommandResult(False, "repeat", "No navigation is active.")

        status = self.localization.status()
        if status.state == LocalizationState.LOST:
            return CommandResult(
                False, "repeat",
                "I have lost your position, so I cannot give directions. "
                "Point the camera at a nearby tag.")

        ins = self.navigation.current_instruction()
        if ins is None:
            return CommandResult(False, "repeat", "I have no instruction right now.")

        text = self._speech_for(ins)
        if status.state == LocalizationState.STALE:
            text += (f" This is based on your position {self._age_text(status.age)}; "
                     "it may be out of date.")
        return CommandResult(True, "repeat", text)

    def where_am_i(self) -> CommandResult:
        st = self.localization.status()
        pose = self.localization.current_pose

        if st.state == LocalizationState.NONE or pose is None:
            return CommandResult(False, "where_am_i",
                                 "I do not know where you are yet. Point the camera at a tag.")

        extra = LandmarkGenerator.destination_description(pose.node).replace(
            "Your destination is", "It is")
        base = f"You are at {pose.node.name}, {floor_name(pose.floor)}."

        if st.state == LocalizationState.FRESH:
            return CommandResult(True, "where_am_i", f"{base} {extra}".strip())

        verb = "was last confirmed" if st.state == LocalizationState.STALE else "was last seen"
        return CommandResult(
            True, "where_am_i",
            f"Your position {verb} {self._age_text(st.age)} at {pose.node.name}, "
            f"{floor_name(pose.floor)}. It may be out of date.",
        )
    def safety_answer(self) -> CommandResult:
        """'Is it safe?' - never says safe or clear; reports what the camera sees."""
        cannot = "I cannot confirm the way is safe. I can only tell you what the camera shows."
        if not self.perception.available:
            return CommandResult(True, "safety", "Object detection is off. " + cannot)
        perc_age = self._clock() - self._perception_at
        if self._perception is None or perc_age > 5.0:
            return CommandResult(True, "safety", "I have no recent camera image. " + cannot)
        if self.risk.level != "none" and self.risk.last_reasons:
            return CommandResult(True, "safety",
                                 f"Be careful. I can see {self.risk.last_reasons[0]}. " + cannot)
        return CommandResult(True, "safety",
                             "I do not see a close obstacle right now, but the camera can miss things. "
                             + cannot)
    def _scene(self, parsed: dict) -> CommandResult:
        pre = getattr(self._tls, "scene_text", None)
        if pre:
            self._tls.scene_text = None
            return CommandResult(True, "scene", pre, data={"scene": parsed})        
        perc = self._perception
        age_ok = perc is not None and (self._clock() - self._perception_at) < 5.0
        text = scene_queries.answer(
            parsed,
            perc if age_ok else None,
            self.perception.available,
            read_text=self.perception.read_text,
        )
        if self.perception.available and not age_ok:
            text = "I have no recent camera image. " + (
                "Please turn the camera on." if perc is None else "Please hold the camera steady.")
        return CommandResult(True, "scene", text, data={"scene": parsed})

    # ---- voice -----------------------------------------------------------

    def handle_voice(self, pcm_bytes: bytes) -> dict:
        """int16 little-endian mono 16 kHz audio -> command."""
        with self._lock:
            mark = self._seq

        if not self.voice.ready:
            detail = self.voice.error or self.voice.state
            with self._lock:
                r = CommandResult(False, "voice_unavailable",
                                  "Voice input is not available on this server. "
                                  "Please type your command.",
                                  data={"detail": detail})
                return self._finish(r, mark)

        pcm = np.frombuffer(pcm_bytes[: len(pcm_bytes) // 2 * 2], dtype=np.int16)
        if pcm.size < 4800:                                   # < 0.3 s
            with self._lock:
                return self._finish(CommandResult(False, "no_speech",
                                    "I did not hear anything. Please try again."), mark)

        text, lang = self.voice.transcribe(pcm)
        if not text and getattr(self.voice, "cloud_ready", False) and getattr(self.voice, "error", None):
            with self._lock:
                return self._finish(CommandResult(
                    False, "voice_failed",
                    "I could not reach the speech service. Please type your command.",
                    data={"detail": self.voice.error}), mark)
        if not text or len(text.strip()) < 2:
            with self._lock:
                return self._finish(CommandResult(False, "no_speech",
                                    "I did not hear anything. Please try again."), mark)

        parsed = self.router.parse(text)
        if parsed.intent == "unknown":
            qwen = self.voice.parse_scene(text, lang)
            if qwen and qwen.get("intent") not in (None, "unknown", "no_speech"):
                parsed = ParsedCommand("scene", text, scene=qwen)

        state = self.voice.user_state(pcm, text)
        llm = self._llm_for(parsed)            # outside the lock
        self._prepare_scene(parsed, llm)
        self._prepare_faces(parsed, llm)   
        self._prepare_ocr(parsed, llm)             
        with self._lock:
            result = self._dispatch(parsed, llm)
            out = self._finish(result, mark, transcript=text, language=lang, user_state=state)
            self._remember_turn(text, result, {"language": lang})
            return out

    # ====================================================================
    # snapshots
    # ====================================================================
    
    def engine_state(self) -> str:
        """One deterministic label for what the system is doing (no LLM).
        Priority: risk stop > lost position > clarification > waiting for tag
        > navigating > arrived > idle."""
        loc = self.localization.status().state
        busy = self._navigating() or bool(self._pending_destination)
        if self._navigating() and self.risk.level == STOP:
            return "paused_by_risk"
        if busy and loc == LocalizationState.LOST:
            return "lost_position"
        if self._pending_choice:
            return "awaiting_clarification"
        if self._pending_destination:
            return "awaiting_localization"
        if self._navigating():
            return "navigating"
        s = self._session
        if s is not None and s.state == NavigationState.ARRIVED:
            return "arrived"
        return "idle"

    def _loc_dict(self) -> dict:
        st = self.localization.status()
        pose = self.localization.current_pose
        return {
            "state": st.state.value,
            "age": None if st.age is None else round(st.age, 1),
            "source": self._pose_source,
            "simulated": self._pose_source == "simulation",
            "node": None if pose is None else {
                "id": pose.node.id, "name": pose.node.name,
                "floor": pose.floor, "x": pose.x, "y": pose.y,
            },
        }

    def _nav_dict(self, brief: bool = False) -> dict:
        s = self._session
        d: dict = {
            "state": self.navigation.state.value,
            "pending_destination": self._pending_destination,
            "pending_choice": (self._pending_choice or {}).get("candidates", []),
        }
        if s is None or s.route is None:
            return d

        dest = self.graph.nodes.get(s.destination)
        guidance = self.navigation._guidance                                  # noqa: SLF001
        idx = guidance.current_index
        total = len(s.route.nodes)

        d.update({
            "destination": None if dest is None else {
                "id": dest.id, "name": dest.name, "floor": dest.floor},
            "route_ids": [n.id for n in s.route.nodes],
            "route_index": min(idx, total - 1),
            "progress": round(guidance.progress(), 0),
            "reroutes": s.reroute_count,
            "instruction": self._ins_dict(self.navigation.current_instruction(), idx, total),
        })

        if not brief:
            d["route"] = [
                {"id": n.id, "name": n.name, "floor": n.floor, "x": n.x, "y": n.y}
                for n in s.route.nodes
            ]
            d["distance"] = round(s.route.total_distance, 1)
            d["eta_seconds"] = round(s.route.estimated_time)

        return d

    def capabilities(self) -> dict:
        voice = self.voice.describe()
        return {
            "apriltag": {"ok": self.tags.available,
                         "detail": self.tags.backend if self.tags.available else self.tags.error},
            "navigation": {"ok": True, "detail": "dijkstra"},
            "voice": voice,
            "simulation": {"ok": self.cfg.allow_simulation, "detail": "labelled as simulated"},
            **self.perception.capabilities(),
        }

    def state(self) -> dict:
        with self._lock:
            self.tick()
            return {
                "mode": self.perception.name,
                "capabilities": self.capabilities(),
                "localization": self._loc_dict(),
                "navigation": self._nav_dict(),
                "building": self.graph.building,
                "engine": self.engine_state(),
                "last_seq": self._seq,
            }

    def map_data(self) -> dict:
        """Static floor plan for the frontend map."""
        floors: dict[int, dict] = {}
        for n in self.graph.nodes.values():
            f = floors.setdefault(n.floor, {"floor": n.floor, "name": floor_name(n.floor),
                                            "nodes": [], "edges": []})
            f["nodes"].append({"id": n.id, "name": n.name, "x": n.x, "y": n.y, "type": n.node_type})

        seen = set()
        vertical = []
        for e in self.graph.edges:
            a, b = self.graph.nodes[e.source], self.graph.nodes[e.destination]
            key = tuple(sorted((e.source, e.destination)))
            if key in seen:
                continue
            seen.add(key)
            rec = {"from": e.source, "to": e.destination, "type": e.edge_type.value}
            if a.floor == b.floor:
                floors[a.floor]["edges"].append(rec)
            else:
                vertical.append(rec)

        tags = [{"tag_id": tid, "node": nid, "floor": self.graph.nodes[nid].floor}
                for tid, nid in sorted(self._tag_nodes.items()) if nid in self.graph.nodes]

        return {"floors": [floors[k] for k in sorted(floors)], "vertical": vertical,
                "tags": tags, "building": self.graph.building}

    def reset(self) -> dict:
        with self._lock:
            self.navigation.reset()
            self.risk.reset()                            # clear a stuck STOP
            self.memory.clear()                          # conversation memory
            self._pending_choice = None
            self._pending_destination = None
            self._pose_source = "none"
            self._announced = LocalizationState.NONE
            self._say("System reset.", "info")
            return self.state()

    # ---- helpers for the server --------------------------------------------

    def annotated_jpeg(self) -> bytes | None:
        with self._lock:
            frame = None if self._latest_frame is None else self._latest_frame.copy()
            tags = list(self._latest_tags)
            dets = list(self._perception.detections) if self._perception else []

        if frame is None:
            return None

        h, w = frame.shape[:2]
        for t in tags:
            pts = np.array([[x * w, y * h] for x, y in t.corners], np.int32)
            color = (0, 200, 0) if t.known else (0, 140, 255)
            cv2.polylines(frame, [pts], True, color, 2)
            cv2.putText(frame, f"tag {t.tag_id}", (int(t.center[0] * w), int(t.center[1] * h)),
                        cv2.FONT_HERSHEY_SIMPLEX, 0.6, color, 2)
        for d in dets:
            x1, y1, x2, y2 = (int(d.box[0] * w), int(d.box[1] * h), int(d.box[2] * w), int(d.box[3] * h))
            cv2.rectangle(frame, (x1, y1), (x2, y2), (255, 120, 0), 2)
            cv2.putText(frame, f"{d.label} {d.distance}", (x1, max(15, y1 - 6)),
                        cv2.FONT_HERSHEY_SIMPLEX, 0.5, (255, 120, 0), 2)

        ok, buf = cv2.imencode(".jpg", frame)
        return buf.tobytes() if ok else None


def _polygon_area(corners: list[list[float]]) -> float:
    xs = [p[0] for p in corners]
    ys = [p[1] for p in corners]
    return 0.5 * abs(sum(xs[i] * ys[(i + 1) % 4] - xs[(i + 1) % 4] * ys[i] for i in range(4)))