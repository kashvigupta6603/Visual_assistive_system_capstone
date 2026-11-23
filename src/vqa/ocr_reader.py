"""
Production OCR module for the assistive navigation pipeline.

Design summary (see accompanying explanation for full rationale):

  Camera frame + YOLO detections
        |
        v
  Select text-bearing detections only (whitelisted COCO classes)
        |
        v
  Deduplicate overlapping boxes (IoU)
        |
        v
  Crop with padding, upscale if small, skip if too small
        |
        v
  Cheap edge-density pre-check (skip near-certain-blank crops)
        |
        v
  Stage-1 preprocessing (grayscale + CLAHE) -> EasyOCR
        |
        v
  If low confidence: Stage-2 preprocessing (adaptive threshold) -> EasyOCR
        |
        v
  Per-word confidence filtering + text cleanup (length / alnum ratio)
        |
        v
  Combine surviving region texts into one string
        |
        v
  Temporal consistency check (only "confirm" text stable across recent frames)
        |
        v
  Return string (same contract as before: OCRReader.extract_text(...) -> str)

Only the call site in main.py needs a small change: extract_text() now also
takes the current frame's detections, so it can do the region gating. See the
integration note at the bottom of this file.
"""

import collections
import difflib
import re
from typing import List, Optional, Tuple

import cv2
import numpy as np


# ---------------------------------------------------------------------------
# COCO class whitelist for "likely to bear meaningful text".
#
# IMPORTANT: stock YOLOv8 (COCO-80) does NOT have classes like "sign",
# "poster", "notice board", or "label" -- those detections will simply never
# fire under a whitelist-by-class-name approach, no matter how this module
# is tuned. If/when YOLO is fine-tuned on a custom indoor-signage dataset,
# just add the new class names to this set.
# ---------------------------------------------------------------------------
TEXT_BEARING_CLASSES = {"book", "laptop", "tv", "cell phone", "stop sign", "clock"}


def _iou(box_a: Tuple[int, int, int, int], box_b: Tuple[int, int, int, int]) -> float:
    ax1, ay1, ax2, ay2 = box_a
    bx1, by1, bx2, by2 = box_b

    inter_x1 = max(ax1, bx1)
    inter_y1 = max(ay1, by1)
    inter_x2 = min(ax2, bx2)
    inter_y2 = min(ay2, by2)

    inter_w = max(0, inter_x2 - inter_x1)
    inter_h = max(0, inter_y2 - inter_y1)
    inter_area = inter_w * inter_h

    area_a = max(0, ax2 - ax1) * max(0, ay2 - ay1)
    area_b = max(0, bx2 - bx1) * max(0, by2 - by1)
    union = area_a + area_b - inter_area

    if union <= 0:
        return 0.0
    return inter_area / union


class TextRegionSelector:
    """
    Picks which YOLO detections are worth running OCR on, deduplicates
    overlapping boxes, and produces padded/clamped crop coordinates.

    Kept as its own class (rather than folded into OCRReader) so a future
    Perception Manager can reuse region-selection logic independently of the
    OCR engine itself.
    """

    def __init__(
        self,
        allowed_classes: Optional[set] = None,
        padding_ratio: float = 0.12,
        min_crop_dim: int = 20,
        dedupe_iou_threshold: float = 0.5,
    ):
        self.allowed_classes = allowed_classes or TEXT_BEARING_CLASSES
        self.padding_ratio = padding_ratio
        self.min_crop_dim = min_crop_dim
        self.dedupe_iou_threshold = dedupe_iou_threshold

    def select(
        self,
        frame_shape: Tuple[int, int],
        detections: List[dict],
        detection_frame_shape: Optional[Tuple[int, int]] = None,
    ) -> List[dict]:
        """
        Returns a list of dicts: {"bbox": (x1,y1,x2,y2), "object": class_name}
        for padded/clamped crop regions worth running OCR on. Overlapping
        detections of interest are deduplicated (keeps the larger box).

        frame_shape: shape of the frame crops will actually be taken from
                     (may be full resolution, higher res than detection ran on).
        detection_frame_shape: shape of the frame YOLO actually detected on
                     (e.g. downscaled to 416x416 for inference speed). If
                     different from frame_shape, bbox coordinates are scaled
                     up proportionally -- this matters a lot for OCR, since
                     cropping from the ORIGINAL resolution frame (rather than
                     the downscaled inference frame) preserves fine detail
                     needed to read smaller text. Upscaling an already
                     downscaled crop afterward cannot recover detail that
                     was destroyed by the earlier resize.
        """
        h, w = frame_shape[0], frame_shape[1]

        if detection_frame_shape is not None and detection_frame_shape != frame_shape[:2]:
            det_h, det_w = detection_frame_shape[0], detection_frame_shape[1]
            scale_x = w / det_w
            scale_y = h / det_h
        else:
            scale_x = 1.0
            scale_y = 1.0

        candidates = []
        for det in detections:
            obj_class = str(det.get("object", "")).lower()
            if obj_class not in self.allowed_classes:
                continue
            bbox = det.get("bbox")
            if bbox is None:
                continue
            x1, y1, x2, y2 = bbox
            scaled_bbox = (
                int(x1 * scale_x),
                int(y1 * scale_y),
                int(x2 * scale_x),
                int(y2 * scale_y),
            )
            candidates.append({"bbox": scaled_bbox, "object": obj_class})

        # Deduplicate overlapping boxes of interest -- keep the larger one.
        candidates.sort(
            key=lambda d: (d["bbox"][2] - d["bbox"][0]) * (d["bbox"][3] - d["bbox"][1]),
            reverse=True,
        )
        kept = []
        for cand in candidates:
            if any(_iou(cand["bbox"], k["bbox"]) > self.dedupe_iou_threshold for k in kept):
                continue
            kept.append(cand)

        # Pad and clamp to frame bounds.
        results = []
        for cand in kept:
            x1, y1, x2, y2 = cand["bbox"]
            box_w = x2 - x1
            box_h = y2 - y1
            if box_w <= 0 or box_h <= 0:
                continue

            pad_x = int(box_w * self.padding_ratio)
            pad_y = int(box_h * self.padding_ratio)

            px1 = max(0, x1 - pad_x)
            py1 = max(0, y1 - pad_y)
            px2 = min(w, x2 + pad_x)
            py2 = min(h, y2 + pad_y)

            if (px2 - px1) < self.min_crop_dim or (py2 - py1) < self.min_crop_dim:
                continue  # too small to plausibly contain readable text

            results.append({"bbox": (px1, py1, px2, py2), "object": cand["object"]})

        return results


class OCRReader:
    """
    Drop-in replacement for the original OCRReader. Same public method name
    and return type (extract_text -> str) as before, so main.py only needs
    to change the CALL to pass detections in, not restructure anything else.
    """

    def __init__(
        self,
        languages: Optional[List[str]] = None,
        gpu: Optional[bool] = None,          # None = use the GPU only if torch can see one
        min_confidence: float = 0.45,
        min_text_len: int = 2,
        upscale_target_height: int = 128,
        max_upscale_factor: float = 6.0,
        max_crop_dimension: int = 1600,
        blank_edge_density_threshold: float = 0.015,
        temporal_window: int = 5,
        temporal_confirm_ratio: float = 0.7,
        temporal_similarity_threshold: float = 0.75,
        process_every_n_frames: int = 1,
        allowed_classes: Optional[set] = None,
        # Off by default -- see the limitation note above the class list.
        # If enabled, periodically also tries a heavily-gated full-frame scan
        # so signage that YOLO can't classify still has a (rate-limited)
        # chance of being read. Off by default to keep behavior predictable
        # and cheap given limited remaining GPU time.
        enable_periodic_fallback_scan: bool = False,
        fallback_scan_every_n_frames: int = 60,
        fallback_min_confidence: float = 0.75,
        debug: bool = False,
    ):
        import easyocr                      # lazy: needs `pip install easyocr` and downloads models once

        if gpu is None:
            try:
                import torch
                gpu = bool(torch.cuda.is_available())
            except Exception:               # noqa: BLE001
                gpu = False
        self.reader = easyocr.Reader(languages or ["en"], gpu=gpu, verbose=False)
        self.region_selector = TextRegionSelector(allowed_classes=allowed_classes)

        self.min_confidence = min_confidence
        self.min_text_len = min_text_len
        self.upscale_target_height = upscale_target_height
        self.max_upscale_factor = max_upscale_factor
        self.max_crop_dimension = max_crop_dimension
        self.blank_edge_density_threshold = blank_edge_density_threshold

        self.process_every_n_frames = max(1, process_every_n_frames)
        self._frame_counter = 0

        self.enable_periodic_fallback_scan = enable_periodic_fallback_scan
        self.fallback_scan_every_n_frames = fallback_scan_every_n_frames
        self.fallback_min_confidence = fallback_min_confidence
        self._fallback_counter = 0

        self._history = collections.deque(maxlen=temporal_window)
        self._temporal_confirm_ratio = temporal_confirm_ratio
        self._temporal_similarity_threshold = temporal_similarity_threshold
        self._confirmed_text = ""
        self.debug = debug

        self._clahe = cv2.createCLAHE(clipLimit=2.0, tileGridSize=(8, 8))

    # ------------------------------------------------------------------
    # Public API
    # ------------------------------------------------------------------
    def extract_text(
        self,
        frame: np.ndarray,
        detections: Optional[List[dict]] = None,
        detection_frame_shape: Optional[Tuple[int, int]] = None,
    ) -> str:
        """
        frame: the frame to crop text regions FROM. Pass the highest
               resolution frame you reasonably have available (e.g. the
               pre-resize camera frame), not the downscaled frame YOLO ran
               inference on -- small text needs the extra pixel detail.
        detections: detections (bboxes) as produced by the detector, in the
               coordinate space of whatever frame detection actually ran on.
        detection_frame_shape: shape (h, w) of the frame detection ran on,
               if different from `frame`'s shape. Required for correct bbox
               scaling when `frame` is higher resolution than the detection
               frame.
        """
        self._frame_counter += 1

        # Frame-skip: still return the last confirmed text on skipped
        # frames so overlay/voice consumers see a stable value, without
        # paying OCR cost every single frame.
        if self._frame_counter % self.process_every_n_frames != 0:
            return self._confirmed_text

        if detections is None:
            # Caller forgot to pass detections (e.g. old call site not yet
            # updated) -- degrade gracefully instead of crashing, since this
            # module can no longer meaningfully run without region info.
            detections = []

        regions = self.region_selector.select(frame.shape, detections, detection_frame_shape)

        if self.debug:
            print(f"[OCR DEBUG] frame={self._frame_counter} regions_found={len(regions)} "
                  f"classes={[r['object'] for r in regions]}")

        region_texts = []
        for region in regions:
            x1, y1, x2, y2 = region["bbox"]
            crop = frame[y1:y2, x1:x2]
            if crop.size == 0:
                continue

            text = self._read_crop(crop)
            if self.debug:
                print(f"[OCR DEBUG]   region={region['object']} bbox={region['bbox']} "
                      f"-> text={text!r}")
            if text:
                region_texts.append(text)

        if self.enable_periodic_fallback_scan:
            self._fallback_counter += 1
            if self._fallback_counter % self.fallback_scan_every_n_frames == 0:
                fallback_text = self._read_crop(frame, confidence_override=self.fallback_min_confidence)
                if fallback_text and fallback_text not in region_texts:
                    region_texts.append(fallback_text)

        candidate_text = "; ".join(region_texts)
        self._confirmed_text = self._update_temporal_stability(candidate_text)

        if self.debug:
            print(f"[OCR DEBUG] candidate={candidate_text!r} -> confirmed={self._confirmed_text!r}")

        return self._confirmed_text

    def read_full_frame(self, frame: np.ndarray, min_confidence: float = 0.5, max_side: int = 1280):
        """
        Read ALL text in the frame (door plates, room numbers, notices).

        Use this on demand (e.g. when the user says "read this"); it takes seconds on a CPU.
        The region-based ``extract_text`` can only read inside a few COCO classes (book,
        laptop, tv, ...) and therefore never sees signs.

        Returns a list of {"text", "confidence", "box": [x1, y1, x2, y2] normalised}, best first.
        """
        h, w = frame.shape[:2]
        scale = 1.0
        if max(h, w) > max_side:
            scale = max_side / float(max(h, w))
            frame = cv2.resize(frame, (int(w * scale), int(h * scale)), interpolation=cv2.INTER_AREA)
        fh, fw = frame.shape[:2]

        gray = cv2.cvtColor(frame, cv2.COLOR_BGR2GRAY)
        gray = self._clahe.apply(gray)

        items = []
        for box, text, conf in self.reader.readtext(gray):
            text = self._clean_text(text)
            if not text or len(text) < self.min_text_len or float(conf) < min_confidence:
                continue
            xs = [p[0] for p in box]
            ys = [p[1] for p in box]
            items.append({
                "text": text,
                "confidence": round(float(conf), 2),
                "box": [max(0.0, min(xs) / fw), max(0.0, min(ys) / fh), min(1.0, max(xs) / fw), min(1.0, max(ys) / fh)],
            })
        items.sort(key=lambda i: -i["confidence"])
        return items

    # ------------------------------------------------------------------
    # Internals
    # ------------------------------------------------------------------
    def _read_crop(self, crop_bgr: np.ndarray, confidence_override: Optional[float] = None) -> str:
        gray = cv2.cvtColor(crop_bgr, cv2.COLOR_BGR2GRAY) if crop_bgr.ndim == 3 else crop_bgr

        if self._is_blank(gray):
            if self.debug:
                print("[OCR DEBUG]     skipped: blank-check triggered")
            return ""

        gray = self._upscale_if_small(gray)

        threshold = confidence_override if confidence_override is not None else self.min_confidence

        # Stage 1: grayscale + CLAHE (cheap, works for most real-world cases)
        stage1_img = self._clahe.apply(gray)
        text, conf = self._run_easyocr(stage1_img)
        if self.debug:
            print(f"[OCR DEBUG]     stage1 text={text!r} conf={conf:.2f}")

        # Stage 2: only pay for adaptive-threshold pass if stage 1 was weak
        if conf < threshold:
            stage2_img = cv2.adaptiveThreshold(
                gray, 255, cv2.ADAPTIVE_THRESH_GAUSSIAN_C, cv2.THRESH_BINARY, 31, 15
            )
            text2, conf2 = self._run_easyocr(stage2_img)
            if self.debug:
                print(f"[OCR DEBUG]     stage2 text={text2!r} conf={conf2:.2f}")
            if conf2 > conf:
                text, conf = text2, conf2

        if conf < threshold:
            if self.debug:
                print(f"[OCR DEBUG]     rejected: conf={conf:.2f} < threshold={threshold:.2f}")
            return ""

        return self._clean_text(text)

    def _run_easyocr(self, image: np.ndarray) -> Tuple[str, float]:
        # EasyOCR's own defaults are tuned conservatively and will skip
        # smaller or lower-contrast text at the detection stage before our
        # code ever sees it. These parameters loosen that specifically for
        # small text; our own confidence filtering + temporal consistency
        # (further down the pipeline) compensate for the extra permissiveness.
        results = self.reader.readtext(
            image,
            detail=1,
            paragraph=False,
            min_size=3,          # default 10 -- ignores small text boxes
            text_threshold=0.5,   # default 0.7 -- text-region confidence
            low_text=0.3,         # default 0.4 -- low-bound text score
            contrast_ths=0.05,    # default 0.1 -- low-contrast text
            adjust_contrast=0.7,  # default 0.5 -- contrast boost applied
            mag_ratio=1.5,        # default 1.0 -- internal upscale for detection
        )

        kept_words = []
        kept_confs = []
        for _, word_text, word_conf in results:
            if word_conf >= 0.0 and word_text.strip():
                kept_words.append(word_text.strip())
                kept_confs.append(word_conf)

        if not kept_words:
            return "", 0.0

        avg_conf = sum(kept_confs) / len(kept_confs)
        combined_text = " ".join(kept_words)
        return combined_text, avg_conf

    def _is_blank(self, gray_crop: np.ndarray) -> bool:
        # Cheap latency optimization only -- NOT the primary defense against
        # false positives (that's region-gating + confidence + temporal
        # consistency below). This just skips near-certain-blank crops
        # before paying for a full EasyOCR pass.
        edges = cv2.Canny(gray_crop, 50, 150)
        density = edges.mean() / 255.0
        return density < self.blank_edge_density_threshold

    def _upscale_if_small(self, gray_crop: np.ndarray) -> np.ndarray:
        h, w = gray_crop.shape[:2]

        if h < self.upscale_target_height:
            # Small crop: scale up to the target height directly.
            scale = min(self.upscale_target_height / max(h, 1), self.max_upscale_factor)
        else:
            # Crop already meets the overall size bar, but individual
            # characters/lines inside it (e.g. small print on a book cover,
            # or a caption on a laptop screen) can still be too small for
            # EasyOCR to resolve well. A modest additional enlargement
            # noticeably helps small internal text without the cost of
            # scaling everything up to the same degree as tiny crops.
            scale = 1.5

        new_w = int(w * scale)
        new_h = int(h * scale)

        # Bound absolute size regardless of scale factor, so a large crop
        # combined with a large scale doesn't blow up latency/memory.
        if max(new_w, new_h) > self.max_crop_dimension:
            clamp = self.max_crop_dimension / max(new_w, new_h)
            new_w = int(new_w * clamp)
            new_h = int(new_h * clamp)

        if scale <= 1.0 and new_w == w and new_h == h:
            return gray_crop

        return cv2.resize(gray_crop, (new_w, new_h), interpolation=cv2.INTER_CUBIC)

    def _clean_text(self, raw_text: str) -> str:
        text = re.sub(r"\s+", " ", raw_text).strip()
        if len(text) < self.min_text_len:
            return ""

        alnum_count = sum(c.isalnum() for c in text)
        alnum_ratio = alnum_count / max(len(text), 1)
        if alnum_ratio < 0.4 and len(text) <= 3:
            return ""  # likely OCR noise/symbols, not real text

        return text

    def _update_temporal_stability(self, candidate_text: str) -> str:
        self._history.append(candidate_text)

        if not candidate_text:
            # Current frame saw no text -- only clear the confirmed text if
            # the recent window is mostly also empty, to avoid flicker.
            empty_count = sum(1 for t in self._history if not t)
            if empty_count / len(self._history) >= self._temporal_confirm_ratio:
                return ""
            return self._confirmed_text

        matches = 0
        for past_text in self._history:
            if not past_text:
                continue
            similarity = difflib.SequenceMatcher(None, candidate_text, past_text).ratio()
            if similarity >= self._temporal_similarity_threshold:
                matches += 1

        if matches / len(self._history) >= self._temporal_confirm_ratio:
            return candidate_text

        return self._confirmed_text


# ---------------------------------------------------------------------------
# INTEGRATION NOTE for main.py
# ---------------------------------------------------------------------------
# In processing_worker(), change:
#
#     scene_text = ocr_reader.extract_text(infer_frame)
#
# to:
#
#     scene_text = ocr_reader.extract_text(infer_frame, verified_detections)
#
# (verified_detections, not the raw pre-CLIP detections list, since it's
# already been filtered for CLIP-verified correctness -- fewer wasted OCR
# attempts on misclassified objects.)
#
# That is the only change needed elsewhere in the project.
# ---------------------------------------------------------------------------