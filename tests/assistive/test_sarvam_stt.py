import httpx
import numpy as np
from types import SimpleNamespace

from assistive.config import AssistiveConfig
from assistive.sarvam_stt import SarvamSTT, pcm_to_wav
from assistive.voice import VoiceBackend


class FakeClient:
    def __init__(self, result=None, exc=None):
        self.calls, self._r, self._e = [], result, exc
        self.speech_to_text = SimpleNamespace(transcribe=self._t)

    def _t(self, **kw):
        self.calls.append(kw)
        if self._e:
            raise self._e
        return SimpleNamespace(transcript=self._r, language_code="pa-IN")


PCM = np.zeros(16000, dtype=np.int16).tobytes()


def test_success_gurmukhi_and_params():
    c = FakeClient("ਲੈਬ ਤਿੰਨ ਲੈ ਜਾ")
    s = SarvamSTT(client=c)
    s.set_keyterms(["Lab 3", "Lab 3", "Reception"])
    r = s.transcribe_pcm(PCM)
    assert r == {"ok": True, "text": "ਲੈਬ ਤਿੰਨ ਲੈ ਜਾ", "language": "pa-IN"}
    kw = c.calls[0]
    assert kw["language_code"] == "pa-IN" and kw["request_options"]["max_retries"] == 0
    assert kw["keyterms"] == ["Lab 3", "Reception"] and s.state == "ok"


def test_timeout_and_network_errors_never_raise():
    for exc in (httpx.ConnectError("x"), httpx.TimeoutException("t"), RuntimeError("boom")):
        s = SarvamSTT(client=FakeClient(exc=exc))
        r = s.transcribe_pcm(PCM)
        assert r["ok"] is False and s.state == "failed"


def test_missing_key_and_api_error():
    s = SarvamSTT(env={})
    assert s.state in ("no_key", "no_sdk") and s.transcribe_pcm(PCM)["ok"] is False
    from sarvamai.core.api_error import ApiError
    s = SarvamSTT(client=FakeClient(exc=ApiError(status_code=403, body="bad key")))
    assert s.transcribe_pcm(PCM)["ok"] is False


def test_wav_header():
    w = pcm_to_wav(PCM)
    assert w[:4] == b"RIFF" and w[8:12] == b"WAVE"


def test_voice_backend_uses_cloud_then_empty_on_failure():
    cfg = AssistiveConfig(); cfg.voice_enabled = True
    v = VoiceBackend(cfg, sarvam=SarvamSTT(client=FakeClient("ਵਾਪਸ")))
    assert v.ready
    assert v.transcribe(np.zeros(16000, dtype=np.int16)) == ("ਵਾਪਸ", "pa-IN")
    v2 = VoiceBackend(cfg, sarvam=SarvamSTT(client=FakeClient(exc=httpx.ConnectError("x"))))
    assert v2.transcribe(np.zeros(16000, dtype=np.int16))[0] == ""
    assert v2.error