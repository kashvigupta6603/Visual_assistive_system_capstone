"""
perception.py - perception backends behind one interface.

LitePerception  no neural models; reports honestly that object
                detection is off.  Navigation (AprilTags) still works.
FullPerception  Team 1's pipeline (YOLOv8n, MiDaS, CLIP, EasyOCR, faces,
                low-light CLAHE) re-assembled from ``src/`` with the
                same per-frame order as ``src/main.py::processing_worker``
                but without Flask/stdin/audio coupling.

Every Team 1 component is loaded independently; a missing weight file or
package disables only that component and is reported in
``capabilities()``.  ``PerceptionResult.ran`` lists what really ran for a
frame so no caller can mistake "not analysed" for "nothing there".
"""

from __future__ import annotations

import time
import traceback

import cv2
import numpy as np

from assistive.config import AssistiveConfig
from assistive.contracts import Detection, PerceptionResult

INFER_SIZE = 416   # Team 1 resizes every frame to 416x416 for all models


class LitePerception:

    name = "lite"

    def __init__(self, reason: str = "lite mode") -> None:
        self.reason = reason

    @property
    def available(self) -> bool:
        return False

    def capabilities(self) -> dict:
        return {
            "object_detection": {"ok": False, "detail": self.reason},
            "depth": {"ok": False, "detail": self.reason},
            "ocr": {"ok": False, "detail": self.reason},
            "faces": {"ok": False, "detail": self.reason},
        }

    def analyze(self, frame: np.ndarray) -> PerceptionResult:
        return PerceptionResult(ran=[])

    def read_text(self) -> str:
        return ""


class FullPerception:

    name = "full"

    def __init__(self, cfg: AssistiveConfig) -> None:

        self._cfg = cfg
        self._status: dict[str, dict] = {}
        self._yolo = self._depth = self._dist = self._enh = None
        self._clip = self._ocr = self._fdet = self._frec = None
        self._last_text = ""

        self._load("object_detection", self._make_yolo, required=True)
        self._load("low_light", self._make_enhancer)
        self._load("distance", self._make_distance)

        if cfg.use_depth:
            self._load("depth", self._make_depth)
        if cfg.use_clip_verifier:
            self._load("clip_verifier", self._make_clip)
        self._load("ocr", self._make_ocr)
        if cfg.use_faces:
            self._load("faces", self._make_faces)

    # ----------------------------------------------------------- loading

    def _load(self, key: str, factory, required: bool = False) -> None:
        try:
            factory()
            self._status[key] = {"ok": True, "detail": "loaded"}
        except Exception as exc:                          # noqa: BLE001
            self._status[key] = {
                "ok": False,
                "detail": f"{type(exc).__name__}: {exc}"[:300],
            }
            print(f"[PERCEPTION] {key} unavailable -> {self._status[key]['detail']}")

    def _make_yolo(self):
        from src.vision.yolo_detector import YOLODetector
        self._yolo = YOLODetector()

    def _make_enhancer(self):
        from src.shared.enhancement.low_light import LowLightEnhancer
        self._enh = LowLightEnhancer(threshold=self._cfg.low_light_brightness)

    def _make_distance(self):
        from src.fusion.distance_estimator import DistanceEstimator
        self._dist = DistanceEstimator()

    def _make_depth(self):
        # NOTE: torch.hub downloads MiDaS on first use (needs internet once;
        # cached under ~/.cache/torch/hub afterwards).
        from src.depth.midas_estimator import DepthEstimator
        self._depth = DepthEstimator()

    def _make_clip(self):
        from src.vqa.clip_verifier import CLIPVerifier
        self._clip = CLIPVerifier()

    def _make_ocr(self):
        from src.vqa.ocr_reader import OCRReader
        self._ocr = OCRReader()

    def _make_faces(self):
        from src.face.face_detector import FaceDetector
        from src.face.face_recognizer import FaceRecognizer
        self._fdet = FaceDetector()
        self._frec = FaceRecognizer()

    # ---------------------------------------------------------- interface

    @property
    def available(self) -> bool:
        return self._yolo is not None

    def capabilities(self) -> dict:
        return dict(self._status)

    def read_text(self) -> str:
        return self._last_text

    def analyze(self, frame: np.ndarray) -> PerceptionResult:

        result = PerceptionResult()

        if frame is None or frame.size == 0:
            return result

        try:
            processed, enhanced = (
                self._enh.process(frame) if self._enh else (frame, False)
            )
            result.enhanced = bool(enhanced)
            infer = cv2.resize(processed, (INFER_SIZE, INFER_SIZE))

            raw = []
            if self._yolo is not None:
                raw, _ = self._yolo.detect(infer, draw=False)
                result.ran.append("object_detection")

            depth_norm = None
            if self._depth is not None and self._dist is not None and raw:
                depth_norm = self._dist.normalize(self._depth.estimate(infer))
                result.ran.append("depth")

            kept = []
            for det in raw:
                x1, y1, x2, y2 = det["bbox"]

                if self._clip is not None:
                    crop = infer[y1:y2, x1:x2]
                    if crop.shape[0] < 10 or crop.shape[1] < 10:
                        continue
                    if self._clip.verify_crop(crop, det["object"]) <= 0.25:
                        continue

                distance = "unknown"
                if depth_norm is not None:
                    distance = self._dist.estimate(depth_norm, det["bbox"], normalized=True)

                kept.append((det, distance))

            if self._clip is not None:
                result.ran.append("clip_verifier")

            S = float(INFER_SIZE)
            for det, distance in kept:
                x1, y1, x2, y2 = det["bbox"]
                result.detections.append(Detection(
                    label=str(det["object"]),
                    confidence=float(det["confidence"]),
                    box=[x1 / S, y1 / S, x2 / S, y2 / S],
                    position=det.get("position", "center"),
                    distance=distance,
                ))

            if self._ocr is not None:
                try:
                    self._last_text = self._ocr.extract_text(
                        processed,
                        [d for d, _ in kept],
                        detection_frame_shape=infer.shape[:2],
                    )
                    result.ran.append("ocr")
                except Exception:                         # noqa: BLE001
                    traceback.print_exc()
            result.scene_text = self._last_text

            if self._fdet is not None:
                for face in self._fdet.detect(infer):
                    name, conf = "Unknown", 0.0
                    try:
                        name, conf = self._frec.recognize(infer, face["bbox"])
                    except Exception:                     # noqa: BLE001
                        pass
                    x1, y1, x2, y2 = face["bbox"]
                    result.faces.append({
                        "name": name,
                        "recognition_confidence": round(float(conf), 2),
                        "position": face["position"],
                        "box": [x1 / S, y1 / S, x2 / S, y2 / S],
                    })
                result.ran.append("faces")

        except Exception:                                 # noqa: BLE001
            # never let one bad frame take the server down
            traceback.print_exc()

        result.timestamp = time.time()
        return result


def build_perception(cfg: AssistiveConfig):
    """Pick the backend for ``cfg.mode`` (auto | full | lite)."""

    if cfg.mode == "lite":
        return LitePerception("lite mode selected")

    try:
        import torch            # noqa: F401
        import ultralytics      # noqa: F401
    except Exception as exc:                              # noqa: BLE001
        reason = f"torch/ultralytics not importable ({exc.__class__.__name__}: {exc})"
        print(f"[PERCEPTION] {reason} -> lite mode")
        return LitePerception(reason)
    try:
        from integration.assistive_adapter import PipelinePerception
        backend = PipelinePerception()
        print("[PERCEPTION] using new PerceptionPipeline")
    except Exception as exc:                              # noqa: BLE001
        print(f"[PERCEPTION] new pipeline failed ({exc.__class__.__name__}: {exc}) -> old FullPerception")
        backend = FullPerception(cfg)

    if not backend.available and cfg.mode == "auto":
        return LitePerception(
            "object detector failed to load: "
            + backend.capabilities()["object_detection"]["detail"]
        )

    return backend
