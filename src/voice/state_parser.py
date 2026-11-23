import json
import re
from typing import Dict, Any

import torch
from transformers import AutoTokenizer, AutoModelForCausalLM


class UserStateParser:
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

    def infer(self, transcript: str, emotion: str, emotion_confidence: float) -> Dict[str, Any]:
        prompt = f"""
You are a strict user-state classifier for an assistive system.

Return ONLY JSON.

Input:
- transcript: {transcript}
- emotion_label: {emotion}
- emotion_confidence: {emotion_confidence}

Return these keys:
user_state, confidence, needs_attention, raw_text

Allowed user_state values:
normal, confused, urgent, distressed, asking, confirming, unknown

Rules:
- Use the transcript and emotion label together.
- Do NOT invent extra meaning.
- If unsure, return user_state="unknown".
- If emotion confidence is low, do not force an emotional state.
- A calm question should usually become "normal" or "asking".
- An urgent repeated request should become "urgent" or "distressed".
""".strip()

        messages = [
            {"role": "system", "content": "You output only strict JSON."},
            {"role": "user", "content": prompt},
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
                max_new_tokens=120,
                do_sample=False
            )

        decoded = self.tokenizer.decode(
            outputs[0][inputs["input_ids"].shape[-1]:],
            skip_special_tokens=True
        ).strip()

        parsed = self._extract_json(decoded)

        if not parsed:
            return {
                "user_state": "unknown",
                "confidence": 0.0,
                "needs_attention": False,
                "raw_text": transcript.strip(),
            }

        parsed.setdefault("user_state", "unknown")
        parsed.setdefault("confidence", 0.0)
        parsed.setdefault("needs_attention", False)
        parsed.setdefault("raw_text", transcript.strip())
        return parsed