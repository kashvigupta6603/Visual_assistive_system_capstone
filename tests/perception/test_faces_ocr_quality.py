"""Pieces that only need OpenCV: face handling, OCR gating/cleanup, quality metrics."""
import cv2
import numpy as np

from src.face.face_detector import FaceDetector
from src.face.face_recognizer import FaceRecognizer
from src.shared.enhancement.low_light import LowLightEnhancer
from src.vqa.ocr_reader import TextRegionSelector


class _FakeLBPH:
    def __init__(self): self.trained = False
    def train(self, faces, labels): self.trained = True
    def predict(self, gray):
        if not self.trained:
            raise cv2.error("The LBPH model is not trained")     # what the real one raises
        return 0, 50.0


def _fake_cv2_face(monkeypatch):
    import types
    monkeypatch.setattr(cv2, "face", types.SimpleNamespace(LBPHFaceRecognizer_create=_FakeLBPH), raising=False)


def test_recognizer_without_enrolled_faces_returns_unknown_instead_of_crashing(tmp_path, monkeypatch):
    _fake_cv2_face(monkeypatch)             # independent of the installed OpenCV flavour
    r = FaceRecognizer(known_faces_dir=str(tmp_path / "none"))
    assert not r.trained and r.enrolled == []
    frame = np.full((200, 200, 3), 128, np.uint8)
    assert r.recognize(frame, [10, 10, 100, 100]) == ("Unknown", 999.0)        # original raised cv2.error
    assert r.recognize(frame, [150, 150, 150, 150]) == ("Unknown", 999.0)       # empty crop


def test_recognizer_gives_a_clear_error_when_opencv_has_no_lbph(monkeypatch):
    import types, pytest
    monkeypatch.setattr(cv2, "face", types.SimpleNamespace(), raising=False)
    with pytest.raises(RuntimeError, match="opencv-contrib-python"):
        FaceRecognizer(known_faces_dir="nonexistent_dir_for_test")


def test_face_detector_loads_without_hardcoded_linux_path_and_handles_blank_frame():
    import os, pytest
    if not os.path.exists(os.path.join(cv2.data.haarcascades, "haarcascade_frontalface_default.xml")):
        with pytest.raises(FileNotFoundError, match="YuNet|yunet|opencv-contrib-python"):
            FaceDetector()                    # this OpenCV build ships no cascades: error must say how to fix
        pytest.skip("OpenCV build without Haar cascades")
    d = FaceDetector()
    assert d.backend in ("haar", "yunet")
    assert d.detect(np.full((240, 320, 3), 128, np.uint8)) == []


def test_text_region_selector_only_picks_text_bearing_classes_and_dedupes():
    sel = TextRegionSelector()
    dets = [{"object": "book", "bbox": (10, 10, 110, 110)}, {"object": "book", "bbox": (12, 12, 112, 112)},
            {"object": "person", "bbox": (0, 0, 50, 50)}]
    regions = sel.select((200, 200), dets)
    assert len(regions) == 1 and regions[0]["object"] == "book"


def test_quality_metrics_distinguish_dark_blurry_and_normal_frames():
    e = LowLightEnhancer(threshold=70, blur_threshold=35)
    rng = np.random.default_rng(0)
    sharp = (rng.integers(0, 255, (240, 320, 3))).astype(np.uint8)
    dark = (sharp * 0.1).astype(np.uint8)
    assert e.is_low_light(dark) and not e.is_low_light(sharp)
    assert e.sharpness(sharp) > 35 > e.sharpness(cv2.GaussianBlur(sharp, (0, 0), 6))
    frame, flag = e.process(dark)
    assert flag and e.brightness(frame) > e.brightness(dark)
    assert e.process(sharp)[1] is False


def test_ocr_module_imports_without_easyocr_installed():
    import importlib
    import src.vqa.ocr_reader as m
    importlib.reload(m)                      # must not require easyocr at import time
    assert hasattr(m.OCRReader, "read_full_frame")
