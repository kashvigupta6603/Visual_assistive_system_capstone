"""sarvam_stt.py - Punjabi/Hindi/English speech-to-text via the Sarvam API.

Never raises: transcribe() returns {"ok": True, "text", "language"} or
{"ok": False, "error"}. The key is read from SARVAM_API_KEY (never hardcoded).
States: no_sdk | no_key | ready (configured, not yet used) | ok | failed.
Health checks do NOT call the API (no credits spent).
"""
from __future__ import annotations

import io
import os
import wave

TIMEOUT_S = 5
MAX_SECONDS = 30


def pcm_to_wav(pcm_bytes: bytes, rate: int = 16000) -> bytes:
    buf = io.BytesIO()
    with wave.open(buf, "wb") as w:
        w.setnchannels(1); w.setsampwidth(2); w.setframerate(rate)
        w.writeframes(pcm_bytes)
    return buf.getvalue()


class SarvamSTT:

    def __init__(self, language="pa-IN", mode=None, model=None, client=None, env=os.environ):
        self.language = language
        self.mode = mode or env.get("SARVAM_STT_MODE", "codemix")
        self.model = model or env.get("SARVAM_STT_MODEL", "saaras:v4")
        self.keyterms: list[str] = []
        self.last_error: str | None = None
        self.last_latency_ms: float | None = None
        self._client = client
        if client is not None:
            self.state = "ready"
            return
        key = env.get("SARVAM_API_KEY")
        try:
            from sarvamai import SarvamAI
        except Exception:                                  # noqa: BLE001
            self.state = "no_sdk"; return
        if not key:
            self.state = "no_key"; return
        try:
            self._client = SarvamAI(api_subscription_key=key, timeout=TIMEOUT_S)
            self.state = "ready"
        except Exception as exc:                           # noqa: BLE001
            self.state = "failed"; self.last_error = f"{type(exc).__name__}: {exc}"[:200]

    @property
    def available(self) -> bool:
        return self._client is not None and self.state in ("ready", "ok", "failed")

    def set_keyterms(self, names) -> None:
        seen, out = set(), []
        for n in names or []:
            n = (n or "").strip()
            if n and n not in seen:
                seen.add(n); out.append(n)
        self.keyterms = out[:100]

    def describe(self) -> dict:
        return {"state": self.state, "ok": self.state in ("ready", "ok"),
                "detail": self.last_error or self.state,
                "language": self.language, "mode": self.mode}

    def transcribe_pcm(self, pcm_bytes: bytes, rate: int = 16000) -> dict:
        if not self.available:
            return {"ok": False, "error": f"sarvam_{self.state}"}
        if len(pcm_bytes) > rate * 2 * MAX_SECONDS:
            pcm_bytes = pcm_bytes[: rate * 2 * MAX_SECONDS]
        return self.transcribe_file(("speech.wav", io.BytesIO(pcm_to_wav(pcm_bytes, rate)), "audio/wav"))

    def transcribe_file(self, file) -> dict:
        import time
        t0 = time.monotonic()
        kw = dict(file=file, model=self.model, mode=self.mode, language_code=self.language,
                  request_options={"timeout_in_seconds": TIMEOUT_S, "max_retries": 0})
        if self.keyterms and self.model == "saaras:v4":
            kw["keyterms"] = self.keyterms
        try:
            resp = self._client.speech_to_text.transcribe(**kw)
            text = (getattr(resp, "transcript", "") or "").strip()
            self.last_latency_ms = round((time.monotonic() - t0) * 1000)
            self.state, self.last_error = "ok", None
            return {"ok": True, "text": text,
                    "language": getattr(resp, "language_code", None) or self.language}
        except Exception as exc:                           # noqa: BLE001  (httpx errors, ApiError, ...)
            self.state = "failed"
            self.last_error = f"{type(exc).__name__}: {str(exc)[:150]}"
            return {"ok": False, "error": self.last_error}