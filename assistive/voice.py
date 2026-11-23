"""
voice.py - speech-to-text and intent parsing (Team 1) behind one object.

Uses ``src.voice.voice_manager.DualLanguageVoiceManager`` (Vosk Hindi +
English, Qwen2.5-1.5B intent parser, optional emotion/user-state models).
Heavy; loaded lazily in a background thread so the server answers
immediately.  When it is unavailable (typical on a laptop without the
model folders) ``/api/voice`` replies with a clear error and the typed
command box keeps working.
"""

from __future__ import annotations

import threading
import traceback

import numpy as np

from assistive.config import AssistiveConfig


class VoiceBackend:

    def __init__(self, cfg: AssistiveConfig) -> None:
        self._cfg = cfg
        self._mgr = None
        self.state = "disabled" if not cfg.voice_enabled else "idle"
        self.error: str | None = None
        self._lock = threading.Lock()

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
            traceback.print_exc()
            self.state = "unavailable"
            self.error = f"{type(exc).__name__}: {exc}"[:300]

    @property
    def ready(self) -> bool:
        return self.state == "ready" and self._mgr is not None

    def describe(self) -> dict:
        return {"state": self.state, "ok": self.ready, "detail": self.error or self.state}

    # ------------------------------------------------------------------

    def transcribe(self, pcm: np.ndarray) -> tuple[str, str]:
        """int16 mono 16 kHz -> (text, language)."""
        with self._lock:
            best = self._mgr.detect_language_and_transcribe(pcm)
        return best.text, best.language

    def parse_scene(self, text: str, lang: str) -> dict | None:
        """Team 1 intent parse (Qwen) for non-navigation questions."""
        try:
            with self._lock:
                return self._mgr.intent_parser.parse(text, lang=lang)
        except Exception:                                 # noqa: BLE001
            traceback.print_exc()
            return None

    def user_state(self, pcm: np.ndarray, text: str) -> dict | None:
        """Optional emotion + user-state (off unless voice_emotion=True)."""
        if not self._cfg.voice_emotion:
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
