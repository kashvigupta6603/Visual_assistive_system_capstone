"""
Integration logic around Team 1's heavy models, using FAKE components.

These tests do NOT prove YOLO/MiDaS/Vosk/Qwen work - those weights are not in
this repository snapshot.  They prove the wiring: coordinate normalisation,
distance categories, graceful degradation and the voice->command path.
"""
import numpy as np
import pytest

from assistive.config import AssistiveConfig
from assistive.perception import INFER_SIZE, FullPerception, build_perception
from assistive.service import AssistiveSystem
from src.fusion.distance_estimator import DistanceEstimator
from tests.assistive.conftest import FakeClock, jpeg, tag_image


class FakeYolo:
    def detect(self, frame, draw=False):
        assert frame.shape[:2] == (INFER_SIZE, INFER_SIZE)
        return [
            {"object": "chair", "bbox": [104, 104, 312, 312], "confidence": 0.9, "position": "center"},
            {"object": "person", "bbox": [0, 0, 100, 200], "confidence": 0.8, "position": "left"},
        ], frame


class FakeDepth:
    def estimate(self, frame):
        d = np.random.default_rng(1).uniform(100, 400, (INFER_SIZE, INFER_SIZE)).astype("float32")
        d[104:312, 104:312] = 1000.0          # chair is the nearest thing
        return d


def full(fake_depth=True, clip=None):
    f = FullPerception.__new__(FullPerception)
    f._cfg = AssistiveConfig(); f._status = {}; f._last_text = ""
    f._yolo = FakeYolo(); f._depth = FakeDepth() if fake_depth else None
    f._dist = DistanceEstimator(); f._enh = None; f._clip = clip
    f._ocr = f._fdet = f._frec = None
    return f


def test_full_perception_maps_to_normalised_detections_with_distance():
    r = full().analyze(np.zeros((480, 640, 3), np.uint8))
    chair = next(d for d in r.detections if d.label == "chair")
    assert chair.box == pytest.approx([0.25, 0.25, 0.75, 0.75])
    assert chair.distance == "very close" and chair.distance_calibrated is False
    assert next(d for d in r.detections if d.label == "person").distance != "very close"
    assert {"object_detection", "depth"} <= set(r.ran)


def test_without_depth_distance_is_unknown_not_invented():
    r = full(fake_depth=False).analyze(np.zeros((480, 640, 3), np.uint8))
    assert all(d.distance == "unknown" for d in r.detections)
    assert "depth" not in r.ran


def test_clip_gate_drops_rejected_detections():
    class Clip:
        def verify_crop(self, crop, label): return 0.9 if label == "chair" else 0.05
    r = full(clip=Clip()).analyze(np.zeros((480, 640, 3), np.uint8))
    assert [d.label for d in r.detections] == ["chair"] and "clip_verifier" in r.ran


def test_a_crashing_model_does_not_kill_the_frame():
    f = full()
    f._yolo = type("Boom", (), {"detect": lambda *a, **k: (_ for _ in ()).throw(RuntimeError("cuda"))})()
    r = f.analyze(np.zeros((480, 640, 3), np.uint8))
    assert r.detections == [] and r.ran == []


def test_distance_estimator_uses_relative_depth_not_raw_values():
    d = DistanceEstimator()
    raw = np.random.default_rng(0).uniform(100, 900, (416, 416)).astype("float32")   # MiDaS-scale
    raw[100:300, 100:300] = 950
    assert d.estimate(raw, [150, 150, 250, 250]) == "very close"
    assert d.estimate(np.zeros((416, 416), "float32"), [0, 0, 50, 50]) == "far"   # flat map: no false alarm
    assert d.estimate(raw, [0, 0, 0, 0]) == "unknown"


def test_auto_mode_degrades_to_lite_without_torch():
    try:
        import torch  # noqa: F401
        pytest.skip("torch installed here")
    except ImportError:
        pass
    cfg = AssistiveConfig(); cfg.mode = "auto"
    assert build_perception(cfg).name == "lite"


# ------------------------------------------------------------------- voice

class FakeVoice:
    """Stand-in for VoiceBackend (Vosk + Qwen). FAKE."""
    state = "ready"; ready = True; error = None
    def __init__(self, text, qwen=None): self.text, self.qwen = text, qwen
    def describe(self): return {"state": "ready", "ok": True, "detail": "FAKE"}
    def transcribe(self, pcm): return self.text, "en"
    def parse_scene(self, text, lang): return self.qwen
    def user_state(self, pcm, text): return {"user_state": "asking"}


def voice_system(text, qwen=None):
    cfg = AssistiveConfig(); cfg.mode = "lite"
    s = AssistiveSystem(cfg, voice=FakeVoice(text, qwen), clock=FakeClock())
    return s


PCM = (np.ones(16000, np.int16) * 500).tobytes()


def test_spoken_navigation_command_reaches_the_planner_without_the_llm():
    s = voice_system("take me to lab three")
    s.simulate_tag(1)
    r = s.handle_voice(PCM)
    assert r["ok"] and r["data"]["transcript"] == "take me to lab three"
    assert r["data"]["language"] == "en" and r["data"]["user_state"]["user_state"] == "asking"
    assert s.state()["navigation"]["destination"]["id"] == "lab3"


def test_unparsed_speech_falls_back_to_team1_intent_parser():
    s = voice_system("mere saamne kya hai",
                     qwen={"intent": "scene_description", "target_object": "unknown", "needs_clarification": False})
    r = s.handle_voice(PCM)
    assert r["intent"] == "scene" and "not running" in r["message"]


def test_silence_and_empty_transcript_are_explicit():
    s = voice_system("")
    assert s.handle_voice(PCM)["intent"] == "no_speech"
    assert s.handle_voice(b"\x00\x00" * 100)["intent"] == "no_speech"
