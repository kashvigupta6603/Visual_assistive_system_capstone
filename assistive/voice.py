"""
voice.py - speech-to-text and intent parsing behind one object.

Cloud-first: Sarvam (Punjabi/Hindi/English) when SARVAM_API_KEY is set; the
Team-1 Vosk manager is the optional fallback. If neither is available,
/api/voice replies with a clear error and the typed command box keeps working.
"""

from __future__ import annotations

import threading
import traceback

import numpy as np

from assistive.config import AssistiveConfig
from assistive.sarvam_stt import SarvamSTT


class VoiceBackend:

    def __init__(self, cfg: AssistiveConfig, sarvam: SarvamSTT | None = None) -> None:
        self._cfg = cfg
        self._mgr = None
        self.state = "disabled" if not cfg.voice_enabled else "idle"
        self.error: str | None = None
        self._lock = threading.Lock()
        self.sarvam = sarvam if sarvam is not None else (
            SarvamSTT() if cfg.voice_enabled else None)
        self.language = "pa-IN"

    # ------------------------------------------------------------------

    def start_loading(self, background: bool = True) -> None:
        if not self._cfg.voice_enabled or self.state in {"loading", "ready"}:
            return
        self.state = "loading"
        if background:
            threading.Thread(target=self._load, daemon=True).start()
        else:
            self._load()

    def _load(self) -> None:
        try:
            from src.voice.voice_manager import DualLanguageVoiceManager

            self._mgr = DualLanguageVoiceManager(
                hindi_model_path=self._cfg.hindi_model_path,
                english_model_path=self._cfg.english_model_path,
            )
            self.state = "ready"
            self.error = None
        except Exception as exc:                          # noqa: BLE001
            print(f"[VOICE] offline Vosk fallback unavailable: {type(exc).__name__}")
            self.state = "unavailable"
            self.error = f"{type(exc).__name__}: {exc}"[:300]

    def set_keyterms(self, names) -> None:
        if self.sarvam is not None:
            self.sarvam.set_keyterms(names)

    def set_language(self, code: str) -> None:
        if code in ("pa-IN", "hi-IN", "en-IN"):
            self.language = code

    @property
    def cloud_ready(self) -> bool:
        return self.sarvam is not None and self.sarvam.available

    @property
    def ready(self) -> bool:
        return self.cloud_ready or (self.state == "ready" and self._mgr is not None)

    def describe(self) -> dict:
        d = {"state": self.state, "ok": self.ready, "detail": self.error or self.state}
        if self.sarvam is not None:
            d["punjabi"] = self.sarvam.describe()
        return d

    # ------------------------------------------------------------------

    def transcribe(self, pcm: np.ndarray) -> tuple[str, str]:
        """int16 mono 16 kHz -> (text, language). Empty text on failure."""
        if self.cloud_ready:
            self.sarvam.language = self.language
            r = self.sarvam.transcribe_pcm(np.asarray(pcm, dtype=np.int16).tobytes())
            if r["ok"]:
                self.error = None
                if r["text"]:
                    return r["text"], r["language"]
            else:
                self.error = r.get("error") or "speech service error"
        if self.state == "ready" and self._mgr is not None:
            with self._lock:
                best = self._mgr.detect_language_and_transcribe(pcm)
            return best.text, best.language
        return "", self.language

    def parse_scene(self, text: str, lang: str) -> dict | None:
        """Team 1 intent parse (Qwen) for non-navigation questions."""
        if self._mgr is None:
            return None
        try:
            with self._lock:
                return self._mgr.intent_parser.parse(text, lang=lang)
        except Exception:                                 # noqa: BLE001
            traceback.print_exc()
            return None

    def user_state(self, pcm: np.ndarray, text: str) -> dict | None:
        """Optional emotion + user-state (off unless voice_emotion=True)."""
        if not self._cfg.voice_emotion or self._mgr is None:
            return None
        try:
            with self._lock:
                emo = self._mgr.emotion_detector.predict(pcm, sample_rate=16000)
                st = self._mgr.user_state_parser.infer(
                    transcript=text,
                    emotion=emo["emotion"],
                    emotion_confidence=emo["confidence"],
                )
            return {"emotion": emo["emotion"], "reliable": emo["reliable"], **st}
        except Exception:                                 # noqa: BLE001
            traceback.print_exc()
            return None