import base64
from types import SimpleNamespace

from assistive.speech_out import SpeechOut


class FakeClient:
    def __init__(self, fail_tts=False):
        self.tr_calls, self.tts_calls, self.fail_tts = [], [], fail_tts
        self.text = SimpleNamespace(translate=self._tr)
        self.text_to_speech = SimpleNamespace(convert=self._tts)

    def _tr(self, **kw):
        self.tr_calls.append(kw)
        return SimpleNamespace(translated_text="ਖੱਬੇ ਮੁੜੋ")

    def _tts(self, **kw):
        self.tts_calls.append(kw)
        if self.fail_tts:
            raise RuntimeError("boom")
        return SimpleNamespace(audios=[base64.b64encode(b"RIFFwavdata").decode()])


def so(tmp_path, **kw):
    return SpeechOut(client=FakeClient(**kw), data_dir=tmp_path, env={})


def test_english_is_translated_spoken_and_both_steps_are_cached(tmp_path):
    s = so(tmp_path)
    r = s.speak("Turn left", "pa")
    assert r["ok"] and r["text"] == "ਖੱਬੇ ਮੁੜੋ" and r["audio"] == b"RIFFwavdata" and r["translated"]
    kw = s._client.tts_calls[0]
    assert kw["language_code"] == "pa-IN" and kw["model"] == "bulbul:v3" and kw["output_audio_codec"] == "wav"
    assert s._client.tr_calls[0]["target_language_code"] == "pa-IN"
    r2 = s.speak("Turn left", "pa")
    assert r2["cached"] and len(s._client.tr_calls) == 1 and len(s._client.tts_calls) == 1
    again = SpeechOut(client=None, data_dir=tmp_path, env={})          # survives a restart, works offline
    assert again.speak("Turn left", "pa")["ok"]


def test_punjabi_text_is_not_translated(tmp_path):
    s = so(tmp_path)
    r = s.speak("ਤੁਹਾਡੇ ਖੱਬੇ ਪਾਸੇ ਕੁਰਸੀ ਹੈ", "pa")
    assert r["ok"] and not r["translated"] and s._client.tr_calls == []


def test_native_speaker_override_wins(tmp_path):
    s = so(tmp_path)
    s.speak("Turn left", "pa")
    p = tmp_path / "review.csv"
    assert s.export_review(p) == 1
    p.write_text("english,machine_translation,corrected\nTurn left,ਖੱਬੇ ਮੁੜੋ,ਖੱਬੇ ਪਾਸੇ ਮੁੜੋ\n", encoding="utf-8-sig")
    assert s.import_review(p) == 1
    assert s.translate("Turn left", "pa") == ("ਖੱਬੇ ਪਾਸੇ ਮੁੜੋ", True)


def test_failures_never_raise(tmp_path):
    assert so(tmp_path, fail_tts=True).speak("Turn left", "pa")["error"] == "tts_failed"
    off = SpeechOut(client=None, data_dir=tmp_path / "x", env={})
    assert off.speak("Turn left", "pa") == {"ok": False, "error": "translation_unavailable", "detail": None}
    assert off.speak("Turn left", "en")["error"] == "tts_unavailable"