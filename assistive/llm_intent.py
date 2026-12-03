"""llm_intent.py - language understanding with a Sarvam chat model.

The model ONLY classifies what the user meant into a small JSON schema. It never
decides safety, never writes route instructions and cannot invent places:
  * place_id must be one of the ids we send, otherwise it is dropped;
  * the caller still validates places with DestinationResolver and asks for
    confirmation when the model's guess is not certain;
  * any failure (no key, timeout, bad JSON) returns None and the caller falls
    back to the deterministic rules.
"""
from __future__ import annotations

import json
import os
import re
import time

INTENTS = {"navigate", "stop", "repeat", "where_am_i", "scene", "face", "remember_face",
           "safety", "help", "back", "there", "usual", "yes", "no", "unknown"}
SCENE_KINDS = {"description", "presence", "distance", "read_text", "people"}

SYSTEM = """You are the language-understanding part of an indoor navigation aid for blind users.
The user speaks Punjabi (Gurmukhi or Latin letters), Hindi, English or a mix. Output ONE JSON object and nothing else:
{"intent": ..., "place_id": string|null, "place": string|null, "object": string|null,
 "scene_kind": string|null, "person": string|null, "language": "pa"|"hi"|"en", "confidence": 0..1}

intent is exactly one of:
- navigate: wants to go to / find a place. place = the place name the user said, in their own words (set it even if it is NOT in the list). Set place_id ONLY if the user clearly named one of the listed places (copy the id).
- back: wants to go back to where they started. there: go to the place mentioned earlier. usual: their usual place.
- stop: stop/cancel navigation. repeat: repeat the instruction, or asks what to do next / which way to turn (left or right).
- where_am_i: asks their location.
- scene: asks what is around/in front of them. scene_kind is description | presence (is there X; set object to an English COCO label like chair, person, bottle) | distance (how far is X) | read_text (read a sign or text, or asks whether anything is written or printed on something) | people (who/anyone is there).
- face: asks WHO a person is / whether a named person is here (person = name if given). remember_face: asks to remember/save the person in front of them (person = the person's actual NAME only; if the user says only friend, sister, brother, mother etc. and gives no name, person = null).
- safety: asks whether it is safe/clear, or whether they will bump into something.
- help, yes, no (answers to a question we asked), unknown (chatter, unclear, not a request).
Never invent places or ids. If unsure use "unknown" with low confidence."""
SYSTEM += ("\nThe context may hold a 'conversation' text with recent turns. Use it ONLY to "
           "resolve references (it, that, there, him, her, again, what about). Never take facts "
           "about the surroundings from it, and never invent a place_id from it.")

def _extract_json(text: str):
    text = (text or "").strip()
    text = re.sub(r"^```(?:json)?|```$", "", text, flags=re.M).strip()
    try:
        return json.loads(text)
    except ValueError:
        m = re.search(r"\{.*\}", text, re.S)
        if m:
            try:
                return json.loads(m.group(0))
            except ValueError:
                return None
    return None


class LLMIntent:

    def __init__(self, client=None, model=None, env=os.environ, timeout_s=6):
        self.model = model or env.get("SARVAM_LLM_MODEL", "sarvam-105b-conversations")
        self.effort = env.get("SARVAM_LLM_EFFORT", "none")
        self.timeout_s = timeout_s
        self.last_error: str | None = None
        self.last_latency_ms: float | None = None
        self._client = client
        if client is None and env.get("ASSISTIVE_LLM", "1") != "0" and env.get("SARVAM_API_KEY"):
            try:
                from sarvamai import SarvamAI
                self._client = SarvamAI(api_subscription_key=env["SARVAM_API_KEY"], timeout=timeout_s)
            except Exception as exc:                          # noqa: BLE001
                self.last_error = f"{type(exc).__name__}: {exc}"[:150]

    @property
    def available(self) -> bool:
        return self._client is not None

    def interpret(self, text: str, context: dict) -> dict | None:
        """-> validated dict or None. Never raises."""
        if not self.available or not (text or "").strip():
            return None
        places = context.get("places", [])
        ids = {p["id"] for p in places}
        user = json.dumps({"utterance": text, "context": {k: v for k, v in context.items() if k != "places"},
                           "places": places}, ensure_ascii=False)
        kw = dict(messages=[{"role": "system", "content": SYSTEM}, {"role": "user", "content": user}],
                  model=self.model, temperature=0.0, max_tokens=220,
                  response_format={"type": "json_object"},
                  request_options={"timeout_in_seconds": self.timeout_s, "max_retries": 0})
        if self.effort and self.effort != "off":
            kw["reasoning_effort"] = self.effort
        # a 400 usually means an optional parameter is not accepted: retry without it
        no_effort = {k: v for k, v in kw.items() if k != "reasoning_effort"}
        plain = {k: v for k, v in no_effort.items() if k != "response_format"}
        variants = [kw, no_effort, plain] if "reasoning_effort" in kw else [kw, plain]
        content = None
        t0 = time.monotonic()
        for variant in variants:
            try:
                resp = self._client.chat.completions(**variant)
                content = resp.choices[0].message.content
                break
            except Exception as exc:                          # noqa: BLE001
                body = getattr(exc, "body", None)
                self.last_error = f"{type(exc).__name__}: {str(body or exc)[:300]}"
                if getattr(exc, "status_code", None) != 400:
                    return None
        if content is None:
            return None
        self.last_latency_ms = round((time.monotonic() - t0) * 1000)
        data = _extract_json(content)
        if not isinstance(data, dict):
            self.last_error = "bad_json"
            return None
        intent = data.get("intent")
        if intent not in INTENTS or intent == "unknown":
            return None
        pid = data.get("place_id")
        kind = data.get("scene_kind")
        try:
            conf = max(0.0, min(1.0, float(data.get("confidence", 0.5))))
        except (TypeError, ValueError):
            conf = 0.5
        self.last_error = None
        return {
            "intent": intent,
            "place_id": pid if pid in ids else None,
            "place": (data.get("place") or None) if isinstance(data.get("place"), str) else None,
            "object": str(data["object"]).lower() if isinstance(data.get("object"), str) and data["object"] else None,
            "scene_kind": kind if kind in SCENE_KINDS else None,
            "person": data.get("person") if isinstance(data.get("person"), str) else None,
            "language": data.get("language") if data.get("language") in ("pa", "hi", "en") else None,
            "confidence": conf,
        }