"""
PerceptionPipeline: one object that turns a camera frame into structured perception output.

Design rules
  * every component (yolo, depth, ocr, faces, clip) loads on its own; one that fails to load
    switches only its own feature off and records WHY (with a fix hint) in ``status``;
  * ``analyze`` never raises: a failing stage is recorded in ``output.errors``;
  * ``output.ran`` lists the stages that really ran, so "not analysed" is never mistaken for
    "nothing there";
  * the frame keeps its aspect ratio (the original code squashed it to 416x416);
  * heavy stages (depth, faces, region OCR) run every N frames and reuse their last result;
  * thread-safe: calls are serialised with a lock.
"""
from __future__ import annotations

import os
import threading
import time
import traceback
from typing import Callable

import cv2
import numpy as np

from src.perception.config import OBSTACLE_CLASSES, PerceptionConfig
from src.perception.types import (Detection, FaceResult, FrameQuality, PerceptionOutput, TextItem)


# ------------------------------------------------------------------ default component factories

def _yolo(cfg):
    from src.vision.yolo_detector import YOLODetector
    return YOLODetector(weights=cfg.yolo_weights, device=cfg.device, conf=cfg.yolo_conf,
                        imgsz=cfg.yolo_imgsz, classes=cfg.enabled_classes)


def _depth(cfg):
    from src.depth.midas_estimator import DepthEstimator
    return DepthEstimator(device=cfg.device)


def _distance(cfg):
    from src.fusion.distance_estimator import DistanceEstimator
    return DistanceEstimator(cfg.near_depth, cfg.mid_depth, cfg.very_close_m, cfg.close_m,
                             cfg.vfov_deg, cfg.calibration_file)


def _enhancer(cfg):
    from src.shared.enhancement.low_light import LowLightEnhancer
    return LowLightEnhancer(threshold=cfg.low_light_threshold, blur_threshold=cfg.blur_threshold)


def _ocr(cfg):
    from src.vqa.ocr_reader import OCRReader
    return OCRReader(languages=cfg.ocr_languages, process_every_n_frames=1)


def _faces(cfg):
    from src.face.face_detector import FaceDetector
    from src.face.face_recognizer import FaceRecognizer
    return FaceDetector(), FaceRecognizer(cfg.known_faces_dir)


def _clip(cfg):
    from src.vqa.clip_verifier import CLIPVerifier
    return CLIPVerifier(device=cfg.device)


DEFAULT_FACTORIES: dict[str, Callable] = {
    "object_detection": _yolo, "depth": _depth, "distance": _distance, "low_light": _enhancer,
    "ocr": _ocr, "faces": _faces, "clip_verifier": _clip,
}


def explain(exc: Exception) -> str:
    """One-line cause and fix hint for the failures people actually hit."""
    name = type(exc).__name__
    msg = str(exc)
    if isinstance(exc, ModuleNotFoundError):
        pkg = {"ultralytics": "ultralytics", "easyocr": "easyocr", "torch": "torch", "cv2": "opencv-contrib-python",
               "transformers": "transformers", "timm": "timm", "clip": "git+https://github.com/openai/CLIP.git"}.get(
            exc.name or "", exc.name or "?")
        return f"missing package '{exc.name}': pip install {pkg}"
    low = msg.lower()
    if any(k in low for k in ("urlopen", "connection", "resolve", "timed out", "max retries", "network")):
        return f"{name}: needs internet ONCE to download model weights ({msg[:120]})"
    if isinstance(exc, FileNotFoundError):
        return f"file not found: {msg[:160]}"
    if "cuda" in low and ("out of memory" in low or "not available" in low):
        return f"{name}: GPU problem, try PERCEPTION_DEVICE=cpu ({msg[:100]})"
    return f"{name}: {msg[:200]}"


# ------------------------------------------------------------------ pipeline

class PerceptionPipeline:

    def __init__(self, config: PerceptionConfig | None = None, load: bool = True,
                 factories: dict[str, Callable] | None = None):
        self.cfg = config or PerceptionConfig.from_env()
        self.factories = dict(DEFAULT_FACTORIES)
        if factories:
            self.factories.update(factories)
        self.components: dict[str, object] = {}
        self.status: dict[str, dict] = {}
        self._lock = threading.Lock()
        self._frame_no = 0
        self._depth_norm: np.ndarray | None = None
        self._depth_shape: tuple | None = None
        self._last_faces: list[FaceResult] = []
        self._last_text = ""
        self._tune_for_hardware()
        if load:
            self.load_all()

    # ------------------------------------------------------------------ hardware
    def _on_gpu(self) -> bool:
        if self.cfg.device == "cpu":
            return False
        try:
            import torch
            return bool(torch.cuda.is_available())
        except Exception:                                          # noqa: BLE001
            return False

    def _tune_for_hardware(self) -> None:
        """Keep a CPU-only PC responsive: fewer threads, lighter schedule."""
        if self._on_gpu():
            return
        threads = self.cfg.cpu_threads or max(1, (os.cpu_count() or 2) // 2)
        try:
            import torch
            torch.set_num_threads(threads)
        except Exception:                                          # noqa: BLE001
            pass
        cv2.setNumThreads(threads)
        if self.cfg.profile in ("auto", "light"):
            self.cfg.depth_every = max(self.cfg.depth_every, 4)    # depth is the heaviest per-frame stage
            self.cfg.ocr_regions = False                           # text is read on demand instead
            self.cfg.face_every = max(self.cfg.face_every, 4)
        print(f"[PERCEPTION] CPU mode: {threads} threads, depth every {self.cfg.depth_every} frames, "
              f"continuous OCR {'on' if self.cfg.ocr_regions else 'off (on demand)'}")

    # ------------------------------------------------------------------ loading
    def _wanted(self) -> list[str]:
        c = self.cfg
        names = ["object_detection", "low_light", "distance"]
        if c.use_depth:
            names.append("depth")
        if c.use_ocr:
            names.append("ocr")
        if c.use_faces:
            names.append("faces")
        if c.use_clip:
            names.append("clip_verifier")
        return names

    def load(self, name: str) -> bool:
        t0 = time.perf_counter()
        try:
            self.components[name] = self.factories[name](self.cfg)
            self.status[name] = {"ok": True, "detail": "loaded", "load_s": round(time.perf_counter() - t0, 2)}
            return True
        except Exception as exc:                                  # noqa: BLE001
            self.components.pop(name, None)
            self.status[name] = {"ok": False, "detail": explain(exc), "load_s": round(time.perf_counter() - t0, 2)}
            print(f"[PERCEPTION] {name} unavailable -> {self.status[name]['detail']}")
            return False

    def load_all(self) -> None:
        for n in self._wanted():
            self.load(n)

    @property
    def available(self) -> bool:
        return "object_detection" in self.components

    def capabilities(self) -> dict:
        out = {k: dict(v) for k, v in self.status.items()}
        for n in ("depth", "ocr", "faces", "clip_verifier"):
            out.setdefault(n, {"ok": False, "detail": "disabled in configuration"})
        return out

    def warmup(self) -> None:
        """Run once on a blank frame so the first real frame is not slow (lazy init)."""
        self.analyze(np.full((240, 320, 3), 128, np.uint8))

    # ------------------------------------------------------------------ helpers
    @staticmethod
    def _position(cx: float) -> str:
        return "left" if cx < 1 / 3 else ("center" if cx < 2 / 3 else "right")

    def _resize(self, frame: np.ndarray) -> np.ndarray:
        h, w = frame.shape[:2]
        side = max(h, w)
        if side <= self.cfg.work_max_side:
            return frame
        s = self.cfg.work_max_side / side
        return cv2.resize(frame, (int(w * s), int(h * s)), interpolation=cv2.INTER_AREA)

    def _quality(self, frame: np.ndarray) -> FrameQuality:
        enh = self.components.get("low_light")
        if enh is not None:
            b, s = enh.brightness(frame), enh.sharpness(frame)
        else:
            gray = cv2.cvtColor(frame, cv2.COLOR_BGR2GRAY)
            b = float(gray.mean())
            small = cv2.resize(gray, (320, max(1, int(320 * gray.shape[0] / gray.shape[1]))))
            s = float(cv2.Laplacian(small, cv2.CV_64F).var())
        return FrameQuality(round(b, 1), round(s, 1), b < self.cfg.low_light_threshold, s < self.cfg.blur_threshold)

    def _timed(self, out: PerceptionOutput, stage: str, fn):
        t0 = time.perf_counter()
        try:
            res = fn()
            out.ran.append(stage)
            return res
        except Exception as exc:                                  # noqa: BLE001
            out.errors[stage] = explain(exc)
            if not out.errors.get("_trace"):
                out.errors["_trace"] = traceback.format_exc(limit=3)[-400:]
            return None
        finally:
            out.timings_ms[stage] = round((time.perf_counter() - t0) * 1000, 1)

    # ------------------------------------------------------------------ main entry
    def analyze(self, frame: np.ndarray, wait: bool = True) -> PerceptionOutput | None:
        """Analyse one frame.  With ``wait=False`` returns None at once when a frame is already
        being processed (a live stream should DROP frames, never queue them)."""
        out = PerceptionOutput()
        if frame is None or not isinstance(frame, np.ndarray) or frame.ndim != 3 or frame.size == 0:
            out.errors["frame"] = "invalid or empty frame"
            return out

        if not self._lock.acquire(blocking=wait):
            return None
        try:
            t_all = time.perf_counter()
            self._frame_no += 1
            work = self._resize(frame)
            h, w = work.shape[:2]
            out.frame_size = (w, h)
            out.quality = self._quality(work)

            enh = self.components.get("low_light")
            if enh is not None and out.quality.low_light:
                work = enh.enhance(work)
                out.enhanced = True

            yolo = self.components.get("object_detection")
            raw = []
            if yolo is not None:
                res = self._timed(out, "object_detection", lambda: yolo.detect(work, draw=False))
                raw = res[0] if res else []
            else:
                out.errors["object_detection"] = self.status.get("object_detection", {}).get("detail", "not loaded")

            depth_norm = self._depth_map(out, work, bool(raw))
            dist = self.components.get("distance")

            for d in raw:
                x1, y1, x2, y2 = d["bbox"]
                if x2 <= x1 or y2 <= y1:
                    continue
                if dist is not None:
                    band, metres, source = dist.fuse(d["object"], d["bbox"], w, h, depth_norm)
                    calibrated = dist.calibrated
                else:
                    band, metres, source, calibrated = "unknown", None, "none", False
                out.detections.append(Detection(
                    label=d["object"], confidence=float(d["confidence"]),
                    box=[x1 / w, y1 / h, x2 / w, y2 / h], box_px=[x1, y1, x2, y2],
                    position=self._position((x1 + x2) / 2 / w), distance=band, distance_m=metres,
                    distance_source=source, distance_calibrated=calibrated))

            self._optional_clip(out, work)
            self._faces(out, work)
            self._region_text(out, work, raw)

            out.timings_ms["total"] = round((time.perf_counter() - t_all) * 1000, 1)
            return out
        finally:
            self._lock.release()

    # ------------------------------------------------------------------ stages
    def _depth_map(self, out, work, have_objects: bool):
        depth = self.components.get("depth")
        if depth is None or not have_objects:
            return None
        h, w = work.shape[:2]
        due = (self._frame_no % max(1, self.cfg.depth_every) == 0) or self._depth_norm is None \
            or self._depth_shape != (h, w)
        if due:
            dist = self.components.get("distance")
            raw = self._timed(out, "depth", lambda: depth.estimate(work))
            if raw is not None and dist is not None:
                self._depth_norm, self._depth_shape = dist.normalize(raw), (h, w)
        return self._depth_norm if self._depth_shape == (h, w) else None

    def _optional_clip(self, out, work):
        clip = self.components.get("clip_verifier")
        if clip is None or not out.detections:
            return
        h, w = work.shape[:2]

        def run():
            kept = []
            for d in out.detections:
                x1, y1, x2, y2 = d.box_px
                crop = work[y1:y2, x1:x2]
                if crop.shape[0] < 10 or crop.shape[1] < 10 or clip.verify_crop(crop, d.label) > 0.25:
                    kept.append(d)
            return kept

        kept = self._timed(out, "clip_verifier", run)
        if kept is not None:
            out.detections = kept

    def _faces(self, out, work):
        parts = self.components.get("faces")
        if parts is None:
            return
        if self._frame_no % max(1, self.cfg.face_every) != 0:
            out.faces = list(self._last_faces)
            return
        detector, recognizer = parts
        h, w = work.shape[:2]

        def run():
            found = []
            for f in detector.detect(work):
                try:
                    name, dist = recognizer.recognize(work, f["bbox"])
                except Exception:                                 # noqa: BLE001
                    name, dist = "Unknown", 999.0
                x1, y1, x2, y2 = f["bbox"]
                found.append(FaceResult(name, round(dist, 1), f["position"], [x1 / w, y1 / h, x2 / w, y2 / h],
                                        known=name != "Unknown"))
            return found

        res = self._timed(out, "faces", run)
        if res is not None:
            self._last_faces = res
            out.faces = res

    def _region_text(self, out, work, raw):
        ocr = self.components.get("ocr")
        if ocr is None or not self.cfg.ocr_regions:
            return
        if self._frame_no % max(1, self.cfg.ocr_every) == 0:
            h, w = work.shape[:2]
            txt = self._timed(out, "ocr_regions", lambda: ocr.extract_text(work, raw, detection_frame_shape=(h, w)))
            if txt is not None:
                self._last_text = txt
        out.text = self._last_text

    # ------------------------------------------------------------------ on-demand reading
    def read_text(self, frame: np.ndarray, min_confidence: float = 0.5) -> list[TextItem]:
        """Read every piece of text in the frame (signs, door plates). Slow on CPU: use on demand."""
        ocr = self.components.get("ocr")
        if ocr is None:
            raise RuntimeError(self.status.get("ocr", {}).get("detail", "OCR is not loaded"))
        if frame is None or frame.size == 0:
            raise ValueError("invalid frame")
        with self._lock:
            items = ocr.read_full_frame(frame, min_confidence=min_confidence)
        return [TextItem(i["text"], i["confidence"], i["box"]) for i in items]

    # ------------------------------------------------------------------ safety helper
    @staticmethod
    def obstacles(detections: list[Detection]) -> list[Detection]:
        """Detections that matter for a walking user (class filter only)."""
        return [d for d in detections if d.label in OBSTACLE_CLASSES]