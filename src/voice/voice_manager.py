import json
from dataclasses import dataclass
from typing import Dict, Any
import numpy as np

# sounddevice requires the PortAudio system library to even import, not just
# to record. On the DGX server, PortAudio isn't installed (and can't be, via
# pip, without OS-level package access) -- so importing it normally would
# crash this whole module (and take down main.py with it) the moment
# DualLanguageVoiceManager is loaded, even though we never actually call
# record_audio() on the DGX (audio is always supplied externally via the
# `audio` parameter of listen_and_parse(), streamed from the laptop's mic).
#
# We catch the import failure here so the rest of the module still loads
# fine. record_audio() below will only raise if something actually tries to
# use it without supplying external audio.
try:
    import sounddevice as sd
    _SOUNDDEVICE_AVAILABLE = True
    _sounddevice_import_error = None
except Exception as e:
    sd = None
    _SOUNDDEVICE_AVAILABLE = False
    _sounddevice_import_error = e

from vosk import Model, KaldiRecognizer
from src.voice.intent_parser import IntentParser
from src.voice.emotion_detector import EmotionDetector
from src.voice.state_parser import UserStateParser


@dataclass
class TranscriptCandidate:
    language: str
    text: str
    score: float
    avg_conf: float
    word_count: int


class _UnavailableEmotionDetector:
    """
    Drop-in stand-in used when the real EmotionDetector fails to load (e.g.
    missing modelscope/modelscope_hub package, or the ModelScope servers
    aren't reachable from this network). Keeps the same predict() interface
    so callers don't need to special-case this -- emotion just always comes
    back as unknown/unreliable instead of the whole voice pipeline (including
    working transcription and intent parsing) being blocked by this one
    failing, non-essential feature.
    """

    def __init__(self, reason: Exception):
        self.reason = reason

    def predict(self, audio, sample_rate=16000):
        return {"emotion": "unknown", "confidence": 0.0, "reliable": False}


class DualLanguageVoiceManager:
    def __init__(
        self,
        hindi_model_path: str = "models/vosk-model-hi-0.22",
        english_model_path: str = "models/vosk-model-en-us-0.22",
        sample_rate: int = 16000,
        record_seconds: int = 5,
    ):
        self.sample_rate = sample_rate
        self.record_seconds = record_seconds
        print("[VOICE] Loading Hindi Vosk model...")
        self.hi_model = Model(hindi_model_path)
        print("[VOICE] Loading English Vosk model...")
        self.en_model = Model(english_model_path)
        self.intent_parser = IntentParser(model_name="Qwen/Qwen2.5-1.5B-Instruct")

        try:
            self.emotion_detector = EmotionDetector(threshold=0.45)
        except Exception as e:
            print(
                "[VOICE WARNING] EmotionDetector failed to load "
                f"({e}). Continuing WITHOUT emotion detection -- "
                "transcription and intent parsing still work normally; "
                "emotion will always report 'unknown'."
            )
            self.emotion_detector = _UnavailableEmotionDetector(reason=e)

        self.user_state_parser = UserStateParser(model_name="Qwen/Qwen2.5-1.5B-Instruct")

    def record_audio(self) -> np.ndarray:
        # NOTE: this only works if a local microphone is physically attached
        # (e.g. running on a laptop). On the DGX server there is no mic (and
        # PortAudio isn't even installed), so main.py always supplies audio
        # via the `audio` parameter of listen_and_parse() below, captured on
        # the laptop and streamed over the network. This method should never
        # actually be reached on the DGX.
        if not _SOUNDDEVICE_AVAILABLE:
            raise RuntimeError(
                "No local microphone available on this machine "
                f"(sounddevice/PortAudio failed to load: {_sounddevice_import_error}). "
                "Audio must be supplied externally via listen_and_parse(audio=...)."
            )
        print("\n[VOICE] Speak now...")
        audio = sd.rec(
            int(self.record_seconds * self.sample_rate),
            samplerate=self.sample_rate,
            channels=1,
            dtype="int16"
        )
        sd.wait()
        return audio.squeeze()

    # Vosk's Hindi model (smaller vocabulary) has been observed to report
    # systematically inflated confidence -- e.g. 0.99 for phonetically-forced
    # nonsense syllables produced from English speech, while the English
    # model reports a more realistic ~0.81 for a genuine (if imperfect)
    # transcription of the same audio. This happens because a smaller
    # vocabulary means far fewer competing candidate words in the search
    # lattice, which inflates confidence regardless of correctness. The two
    # models' raw confidence scores are not directly comparable as-is.
    #
    # This is a calibration heuristic based on observed behavior, not a
    # perfect language-agnostic solution -- if you test with genuine, clear
    # Hindi speech and it's incorrectly routed to English, this discount
    # may need to be reduced.
    HI_CONFIDENCE_DISCOUNT = 0.75

    def _recognize_with_model(self, audio: np.ndarray, model: Model, language_tag: str) -> TranscriptCandidate:
        recognizer = KaldiRecognizer(model, self.sample_rate)
        recognizer.SetWords(True)
        recognizer.AcceptWaveform(audio.tobytes())
        result = json.loads(recognizer.FinalResult())
        text = result.get("text", "").strip()
        words = result.get("result", [])
        if words:
            avg_conf = sum(w.get("conf", 0.0) for w in words) / len(words)
        else:
            avg_conf = 0.0
        word_count = len(text.split())

        # Apply the calibration discount only to Hindi, correcting for its
        # observed confidence inflation relative to English (see comment
        # above the HI_CONFIDENCE_DISCOUNT constant).
        calibrated_conf = avg_conf * self.HI_CONFIDENCE_DISCOUNT if language_tag == "hi" else avg_conf

        # Word count only acts as a small tie-breaker between two candidates
        # with very similar confidence (weight kept small, 0.002) -- it must
        # never dominate over actual recognition confidence.
        score = calibrated_conf + (0.002 * word_count)

        return TranscriptCandidate(
            language=language_tag,
            text=text,
            score=score,
            avg_conf=avg_conf,
            word_count=word_count,
        )

    def detect_language_and_transcribe(self, audio: np.ndarray) -> TranscriptCandidate:
        hi = self._recognize_with_model(audio, self.hi_model, "hi")
        en = self._recognize_with_model(audio, self.en_model, "en")

        # Debug: show both candidates side by side so language-selection
        # issues are easy to diagnose in the future, instead of only ever
        # seeing whichever one happened to win.
        print(
            f"[VOICE DEBUG] hi candidate: text={hi.text!r} "
            f"raw_conf={hi.avg_conf:.2f} (calibrated) words={hi.word_count} score={hi.score:.3f}"
        )
        print(
            f"[VOICE DEBUG] en candidate: text={en.text!r} "
            f"raw_conf={en.avg_conf:.2f} words={en.word_count} score={en.score:.3f}"
        )

        if hi.text and not en.text:
            return hi
        if en.text and not hi.text:
            return en
        return hi if hi.score >= en.score else en

    def listen_and_parse(self, audio: np.ndarray = None) -> Dict[str, Any]:
        # If no audio is supplied externally, fall back to recording from a
        # local microphone (original behavior). On the DGX server there is
        # no physical mic, so main.py supplies audio captured on the laptop
        # and streamed over the network instead.
        if audio is None:
            audio = self.record_audio()

        # Diagnostic: shows whether real speech signal is actually reaching
        # this point, or if the buffered audio is silence/near-zero (which
        # would point to a client-side mic/streaming issue rather than a
        # Vosk transcription issue). Cheap to always print -- voice queries
        # are infrequent (user-triggered), not per-frame.
        audio_f32 = audio.astype(np.float32)
        print(
            f"[VOICE DEBUG] audio samples={len(audio)}, "
            f"min={audio.min()}, max={audio.max()}, "
            f"mean_abs={np.abs(audio_f32).mean():.1f}, "
            f"rms={np.sqrt(np.mean(audio_f32 ** 2)):.1f}"
        )

        emotion_result = self.emotion_detector.predict(audio, sample_rate=self.sample_rate)
        best = self.detect_language_and_transcribe(audio)
        print(f"[VOICE DEBUG] transcription result: {best.text!r} (lang={best.language}, score={best.score:.2f})")

        # Guard against empty/near-empty transcripts. An empty string must
        # not be passed straight into the LLM-based intent parser, which
        # would confidently hallucinate a plausible-looking intent (e.g.
        # "distance_query") from nothing at all, rather than reporting that
        # no speech was detected. Silence/near-silence audio (e.g. mic not
        # actually capturing sound) should produce a clear "no speech"
        # result instead of a fabricated answer.
        if not best.text or len(best.text.strip()) < 2:
            return {
                "raw_text": best.text,
                "language": best.language,
                "intent": {"intent": "no_speech", "needs_clarification": True},
                "emotion": emotion_result["emotion"],
                "emotion_confidence": emotion_result["confidence"],
                "emotion_reliable": emotion_result["reliable"],
                "user_state": None,
                "needs_clarification": True,
                "no_speech_detected": True,
            }

        intent_result = self.intent_parser.parse(best.text, lang=best.language)
        user_state_result = self.user_state_parser.infer(
            transcript=best.text,
            emotion=emotion_result["emotion"],
            emotion_confidence=emotion_result["confidence"]
        )
        return {
            "raw_text": best.text,
            "language": best.language,
            "intent": intent_result,
            "emotion": emotion_result["emotion"],
            "emotion_confidence": emotion_result["confidence"],
            "emotion_reliable": emotion_result["reliable"],
            "user_state": user_state_result,
            "needs_clarification": intent_result.get("needs_clarification", False),
            "no_speech_detected": False,
        }