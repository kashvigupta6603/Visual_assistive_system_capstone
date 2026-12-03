from assistive.config import AssistiveConfig
from assistive.server import create_app
from assistive.service import AssistiveSystem
from tests.assistive.conftest import FakeClock, FakePerception


class FakeSpeech:
    def __init__(self, ok=True):
        self.ok, self.calls = ok, []

    def speak(self, text, lang):
        self.calls.append((text, lang))
        if not self.ok:
            return {"ok": False, "error": "tts_failed", "detail": "boom"}
        return {"ok": True, "audio": b"RIFFdata", "mime": "audio/wav"}


def client(ok=True):
    cfg = AssistiveConfig(); cfg.mode = "lite"
    s = AssistiveSystem(cfg, perception=FakePerception([]), clock=FakeClock())
    s.speech = FakeSpeech(ok)
    return s, create_app(s).test_client()


def test_tts_returns_audio_and_passes_language():
    s, c = client()
    r = c.post("/api/tts", json={"text": "Turn left", "lang": "pa"})
    assert r.status_code == 200 and r.mimetype == "audio/wav" and r.data == b"RIFFdata"
    assert s.speech.calls == [("Turn left", "pa")]


def test_tts_errors_are_json_not_crashes():
    _, c = client(ok=False)
    r = c.post("/api/tts", json={"text": "Turn left", "lang": "pa"})
    assert r.status_code == 503 and r.is_json
    assert client()[1].post("/api/tts", json={"text": " "}).status_code == 400


def test_voice_language_follows_the_toggle():
    s, c = client()
    c.post("/api/voice?lang=hi", data=b"")
    assert s.voice.language == "hi-IN"