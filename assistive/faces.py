"""faces.py - known-face recognition with consent, enrolment from the camera, and deletion.

Design (privacy first):
  * recognition is ON DEMAND only (when the user asks who is there), never continuous;
  * enrolment needs an explicit yes from the user (asked by the service) and exactly one face in view;
  * photos are small face crops stored ONLY on this machine in known_faces/<name>/;
  * "forget" deletes a person's folder and retrains;
  * a name is only given when the recogniser's distance is under a strict threshold, else "unknown".
Never raises: if the face libraries are missing, available is False and error says why.
"""
from __future__ import annotations

import re
import shutil
import time
from pathlib import Path

import cv2

_NAME_BAD = re.compile(r"[^\w \u0900-\u097f\u0a00-\u0a7f-]")


def clean_name(name) -> str | None:
    n = _NAME_BAD.sub("", str(name or "")).strip()
    n = re.sub(r"\s+", " ", n)[:40]
    return n if n and n not in {".", ".."} else None


def describe_people(people: list) -> str:
    if not people:
        return "I do not see any face right now."
    parts = []
    for p in people[:3]:
        pos = {"left": "on your left", "right": "on your right"}.get(p.get("position"), "ahead")
        if p.get("name"):
            parts.append(f"I think this is {p['name']}, {pos}.")
        else:
            parts.append(f"There is a person {pos} I do not recognise.")
    return " ".join(parts) + " Face recognition can be wrong."


class FaceService:
    MIN_SAMPLES = 6

    def __init__(self, known_dir=None, detector=None, recognizer_factory=None,
                 clock=time.monotonic, min_gap=0.5, timeout=25.0, threshold=70.0):
        self._known_dir = Path(known_dir) if known_dir else None
        self._det, self._factory, self._rec = detector, recognizer_factory, None
        self._clock, self.min_gap, self.timeout, self.threshold = clock, min_gap, timeout, threshold
        self.error: str | None = None
        self._loaded = False
        self._enroll: dict | None = None

    # ------------------------------------------------------------- loading
    def _ensure(self) -> bool:
        if self._loaded:
            return self._rec is not None
        self._loaded = True
        try:
            if self._det is None:
                from src.face.face_detector import FaceDetector
                self._det = FaceDetector()
            if self._factory is None:
                from src.face.face_recognizer import FaceRecognizer
                self._factory = lambda d: FaceRecognizer(d, threshold=self.threshold)
            self._rec = self._factory(str(self._known_dir) if self._known_dir else None)
            if self._known_dir is None:
                self._known_dir = Path(self._rec.known_faces_dir)
        except Exception as exc:                                  # noqa: BLE001
            self.error = f"{type(exc).__name__}: {exc}"[:200]
            self._rec = None
        return self._rec is not None

    @property
    def available(self) -> bool:
        return self._ensure()

    @property
    def enrolling(self) -> bool:
        return self._enroll is not None

    def known(self) -> list[str]:
        return sorted(self._rec.label_map) if self._ensure() else []

    def _retrain(self) -> None:
        self._rec = self._factory(str(self._known_dir))

    # ----------------------------------------------------------- recognition
    def identify(self, frame) -> list | None:
        """-> [{name|None, position, distance}] or None when faces are unavailable."""
        if frame is None or not self._ensure():
            return None
        out = []
        for f in self._det.detect(frame):
            name, dist = self._rec.recognize(frame, f["bbox"])
            out.append({"name": None if name == "Unknown" else name,
                        "position": f["position"], "distance": round(float(dist), 1)})
        return out

    # ------------------------------------------------------------ enrolment
    def start_enroll(self, name) -> bool:
        n = clean_name(name)
        if not n or not self._ensure():
            return False
        self._enroll = {"name": n, "crops": [], "last": -1e9, "started": self._clock()}
        return True

    def cancel(self) -> None:
        self._enroll = None

    def feed(self, frame) -> dict | None:
        """Call with each camera frame while enrolling. -> {"done", "ok", "message"} or None."""
        e = self._enroll
        if e is None:
            return None
        now = self._clock()
        if now - e["started"] > self.timeout:
            self._enroll = None
            return {"done": True, "ok": False,
                    "message": f"I could not get a clear view of {e['name']}. Nothing was saved."}
        if now - e["last"] < self.min_gap:
            return None
        dets = self._det.detect(frame)
        if len(dets) != 1:                    # none, or several people: never guess whose face it is
            return None
        x1, y1, x2, y2 = dets[0]["bbox"]
        h, w = frame.shape[:2]
        pw, ph = int((x2 - x1) * 0.4), int((y2 - y1) * 0.4)
        crop = frame[max(0, y1 - ph):min(h, y2 + ph), max(0, x1 - pw):min(w, x2 + pw)]
        if crop.size == 0:
            return None
        e["crops"].append(crop.copy())
        e["last"] = now
        if len(e["crops"]) < self.MIN_SAMPLES:
            return None
        return self._finish_enroll()

    def _finish_enroll(self) -> dict:
        e, self._enroll = self._enroll, None
        folder = self._known_dir / e["name"]
        existed = folder.exists()
        folder.mkdir(parents=True, exist_ok=True)
        start = len(list(folder.glob("*.jpg")))
        for i, crop in enumerate(e["crops"]):
            cv2.imwrite(str(folder / f"{start + i:03d}.jpg"), crop)
        self._retrain()
        if e["name"] in self._rec.label_map:
            return {"done": True, "ok": True,
                    "message": f"Done. I will remember {e['name']}. The photos are stored only on this device."}
        if not existed:
            shutil.rmtree(folder, ignore_errors=True)
        self._retrain()
        return {"done": True, "ok": False,
                "message": f"I could not use those photos of {e['name']}. Please try again in better light, facing the camera."}

    # --------------------------------------------------------------- deletion
    def _safe_folder(self, name) -> Path | None:
        n = clean_name(name)
        if not n or not self._ensure():
            return None
        p = (self._known_dir / n).resolve()
        return p if p.parent == self._known_dir.resolve() else None

    def forget(self, name) -> bool:
        p = self._safe_folder(name)
        if p is None or not p.is_dir():
            return False
        shutil.rmtree(p, ignore_errors=True)
        self._retrain()
        return True

    def forget_all(self) -> int:
        if not self._ensure():
            return 0
        n = 0
        for p in self._known_dir.iterdir():
            if p.is_dir():
                shutil.rmtree(p, ignore_errors=True)
                n += 1
        self._retrain()
        return n