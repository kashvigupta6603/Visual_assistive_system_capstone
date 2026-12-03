"""speech_out.py - English -> Punjabi/Hindi translation + natural speech through Sarvam.

  translate: overrides (native-speaker corrections) > cache > Sarvam translate (then cached on disk)
  speak:     translated text -> Sarvam text-to-speech (wav), cached on disk by text+voice
Text that is already in the target script (e.g. model-written Punjabi answers) is NOT translated.
Never raises: on any failure it returns {"ok": False, "error": ...} and the page falls back to the
browser voice. Safety sentences are machine-translated, so export the cache and have a native
speaker correct it (export_review / import_review).
"""
from __future__ import annotations

import base64
import csv
import hashlib
import json
import os
from pathlib import Path

from assistive.scene_describer import lang_of

CODES = {"pa": "pa-IN", "hi": "hi-IN", "en": "en-IN"}


class SpeechOut:

    def __init__(self, client=None, data_dir="data", env=os.environ):
        self.dir = Path(data_dir)
        (self.dir / "speech_cache").mkdir(parents=True, exist_ok=True)
        self.speakers = {"pa": env.get("SARVAM_TTS_SPEAKER_PA", "anand_pa_conversation"),
                         "hi": env.get("SARVAM_TTS_SPEAKER_HI", "priya"),
                         "en": env.get("SARVAM_TTS_SPEAKER_EN", "priya")}
        self.model = env.get("SARVAM_TTS_MODEL", "bulbul:v3")
        self.pace = float(env.get("SARVAM_TTS_PACE", "0.95"))
        self.tr_model = env.get("SARVAM_TR_MODEL", "mayura:v1")
        self.tr_mode = env.get("SARVAM_TR_MODE", "modern-colloquial")
        self.last_error: str | None = None
        self._client = client
        if client is None and env.get("SARVAM_API_KEY") and env.get("ASSISTIVE_LLM", "1") != "0":
            try:
                from sarvamai import SarvamAI
                self._client = SarvamAI(api_subscription_key=env["SARVAM_API_KEY"], timeout=10.0)
            except Exception as exc:                                  # noqa: BLE001
                self.last_error = f"{type(exc).__name__}: {exc}"[:150]
        self._cache = self._load("translations_cache.json")
        self._over = self._load("translations_overrides.json")

    @property
    def available(self) -> bool:
        return self._client is not None

    # ------------------------------------------------------------ files
    def _load(self, name) -> dict:
        try:
            return json.loads((self.dir / name).read_text(encoding="utf-8"))
        except (OSError, ValueError):
            return {}

    def _save_cache(self) -> None:
        try:
            (self.dir / "translations_cache.json").write_text(
                json.dumps(self._cache, ensure_ascii=False, indent=1), encoding="utf-8")
        except OSError:
            pass

    # ------------------------------------------------------- translation
    def translate(self, text: str, lang: str) -> tuple[str | None, bool]:
        """-> (text in `lang`, was_translated). None when translation is impossible."""
        t = (text or "").strip()
        if not t or lang == "en" or lang_of(t) == lang:
            return t, False
        for table in (self._over, self._cache):
            hit = table.get(lang, {}).get(t)
            if hit:
                return hit, True
        if not self.available:
            return None, False
        kw = dict(input=t, source_language_code="en-IN", target_language_code=CODES[lang],
                  model=self.tr_model, mode=self.tr_mode, numerals_format="international",
                  request_options={"timeout_in_seconds": 8, "max_retries": 0})
        for variant in (kw, {k: v for k, v in kw.items() if k not in ("mode", "numerals_format")}):
            try:
                out = (self._client.text.translate(**variant).translated_text or "").strip()
                if out:
                    self._cache.setdefault(lang, {})[t] = out
                    self._save_cache()
                    return out, True
            except Exception as exc:                                  # noqa: BLE001
                self.last_error = f"translate {type(exc).__name__}: {str(getattr(exc, 'body', None) or exc)[:150]}"
                if getattr(exc, "status_code", None) != 400:
                    break
        return None, False

    # ------------------------------------------------------------ speech
    def speak(self, text: str, lang: str) -> dict:
        lang = lang if lang in CODES else "en"
        spoken, translated = self.translate(text, lang)
        if not spoken:
            return {"ok": False, "error": "translation_unavailable", "detail": self.last_error}
        code, speaker = CODES[lang], self.speakers[lang]
        key = hashlib.sha1(f"{code}|{speaker}|{self.model}|{self.pace}|{spoken}".encode()).hexdigest()
        f = self.dir / "speech_cache" / f"{key}.wav"
        if f.exists():
            return {"ok": True, "audio": f.read_bytes(), "mime": "audio/wav", "text": spoken,
                    "translated": translated, "cached": True}
        if not self.available:
            return {"ok": False, "error": "tts_unavailable"}
        try:
            resp = self._client.text_to_speech.convert(
                text=spoken[:2400], language_code=code, speaker=speaker, model=self.model,
                pace=self.pace, output_audio_codec="wav",
                request_options={"timeout_in_seconds": 10, "max_retries": 0})
            audio = base64.b64decode(resp.audios[0])
        except Exception as exc:                                      # noqa: BLE001
            self.last_error = f"tts {type(exc).__name__}: {str(getattr(exc, 'body', None) or exc)[:200]}"
            return {"ok": False, "error": "tts_failed", "detail": self.last_error}
        try:
            f.write_bytes(audio)
        except OSError:
            pass
        return {"ok": True, "audio": audio, "mime": "audio/wav", "text": spoken,
                "translated": translated, "cached": False}

    # --------------------------------------------- native-speaker review
    def export_review(self, path, lang="pa") -> int:
        rows = sorted(self._cache.get(lang, {}).items())
        with open(path, "w", newline="", encoding="utf-8-sig") as fh:
            w = csv.writer(fh)
            w.writerow(["english", "machine_translation", "corrected"])
            for en, tr in rows:
                w.writerow([en, self._over.get(lang, {}).get(en, tr), ""])
        return len(rows)

    def import_review(self, path, lang="pa") -> int:
        n = 0
        with open(path, encoding="utf-8-sig") as fh:
            for r in csv.DictReader(fh):
                fixed = (r.get("corrected") or "").strip()
                if fixed:
                    self._over.setdefault(lang, {})[r["english"].strip()] = fixed
                    n += 1
        (self.dir / "translations_overrides.json").write_text(
            json.dumps(self._over, ensure_ascii=False, indent=1), encoding="utf-8")
        return n