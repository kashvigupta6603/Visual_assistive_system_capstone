import json
import re
from typing import Dict, Any
import torch
from transformers import AutoTokenizer, AutoModelForCausalLM


class IntentParser:
    def __init__(self, model_name: str = "Qwen/Qwen2.5-1.5B-Instruct"):
        self.tokenizer = AutoTokenizer.from_pretrained(model_name)
        self.model = AutoModelForCausalLM.from_pretrained(
            model_name,
            torch_dtype="auto",
            device_map="auto"
        )

    def _extract_json(self, text: str):
        match = re.search(r"\{.*\}", text, re.DOTALL)
        if not match:
            return None
        try:
            return json.loads(match.group(0))
        except json.JSONDecodeError:
            return None

    def parse(self, text: str, lang: str | None = None) -> Dict[str, Any]:
        messages = [
            {
                "role": "system",
                "content": (
                    "You are a strict multilingual intent extractor for an assistive system. "
                    "Return only valid JSON. Do not explain. Do not invent meaning. "
                    "Do not replace one object with another object."
                )
            },
            {
                "role": "user",
                "content": f"""
Extract the intent from the spoken query.
Return ONLY JSON with these keys:
intent, target_object, spatial_context, needs_clarification, language, raw_text

Allowed intent values, and when to use each:
- object_presence: asking whether a SPECIFIC named object exists ("is there a chair", "kya yahan bottle hai")
- distance_query: asking how far away something is ("how far is the door", "kitni door hai")
- text_read: asking to read visible text/signs/labels out loud ("read this", "yeh kya likha hai")
- face_query: asking SPECIFICALLY about people/faces being present or who they are
  ("is anyone in front of me", "who is that", "kaun hai wahan") -- NOT for general
  questions about the surroundings.
- scene_description: general questions about the surroundings/environment as a whole,
  including phrasings like "can you see", "what's around me", "what's in front of me",
  "describe what's here" -- use this unless the question is SPECIFICALLY about a named
  object (-> object_presence) or SPECIFICALLY about people/faces (-> face_query).
- unknown: genuinely unclear or unrelated to navigation/scene queries.

Rules:
- Do NOT translate freely.
- Do NOT invent objects.
- If object is unclear, use "unknown".
- If spatial context is unclear, use "none".
- If ambiguous, set needs_clarification=true.
- A general "can you see ___" / "what do you see" question about the environment is
  scene_description, NOT face_query, unless it explicitly asks about a person/face.

Examples:

Input: is there a bottle in front of me
Output:
{{"intent":"object_presence","target_object":"bottle","spatial_context":"front","needs_clarification":false,"language":"en","raw_text":"is there a bottle in front of me"}}

Input: mere saamne kya hai
Output:
{{"intent":"scene_description","target_object":"unknown","spatial_context":"front","needs_clarification":false,"language":"hi","raw_text":"mere saamne kya hai"}}

Input: kya mere aage ek bada sa pedh hai
Output:
{{"intent":"object_presence","target_object":"tree","spatial_context":"front","needs_clarification":false,"language":"hi","raw_text":"kya mere aage ek bada sa pedh hai"}}

Input: can you see around me
Output:
{{"intent":"scene_description","target_object":"unknown","spatial_context":"around","needs_clarification":false,"language":"en","raw_text":"can you see around me"}}

Input: what do you see right now
Output:
{{"intent":"scene_description","target_object":"unknown","spatial_context":"none","needs_clarification":false,"language":"en","raw_text":"what do you see right now"}}

Input: is there anyone standing in front of me
Output:
{{"intent":"face_query","target_object":"unknown","spatial_context":"front","needs_clarification":false,"language":"en","raw_text":"is there anyone standing in front of me"}}

Input: kaun hai mere paas
Output:
{{"intent":"face_query","target_object":"unknown","spatial_context":"near","needs_clarification":false,"language":"hi","raw_text":"kaun hai mere paas"}}

Query: {text}
""".strip()
            }
        ]
        chat_prompt = self.tokenizer.apply_chat_template(
            messages,
            tokenize=False,
            add_generation_prompt=True
        )
        inputs = self.tokenizer([chat_prompt], return_tensors="pt").to(self.model.device)
        with torch.no_grad():
            outputs = self.model.generate(
                **inputs,
                max_new_tokens=140,
                do_sample=False
            )
        decoded = self.tokenizer.decode(
            outputs[0][inputs["input_ids"].shape[-1]:],
            skip_special_tokens=True
        ).strip()
        parsed = self._extract_json(decoded)
        if not parsed:
            return {
                "intent": "unknown",
                "target_object": "unknown",
                "spatial_context": "none",
                "needs_clarification": True,
                "language": lang or "unknown",
                "raw_text": text.strip()
            }
        parsed["language"] = lang or parsed.get("language", "unknown")
        parsed["raw_text"] = text.strip()
        parsed.setdefault("intent", "unknown")
        parsed.setdefault("target_object", "unknown")
        parsed.setdefault("spatial_context", "none")
        parsed.setdefault("needs_clarification", False)
        return parsed