"""ocr_enhance.py - sharper, safer full-frame text reading on top of an EasyOCR reader.

  pass 1  upscaled + contrast-boosted frame, detector tuned for small text
  pass 2  re-read ONLY the small / low-confidence words from a 3x zoomed crop (time-boxed)
  clean   junk and weak words are never printed; an unreadable word becomes "[unclear]"
  vocab   weak alphabetic words close to a known sign word are corrected; digits are NEVER touched
Returns reading-order LINES: [{"text", "confidence", "box": normalised x1,y1,x2,y2}].
"""
from __future__ import annotations

import time
from difflib import SequenceMatcher

import cv2

UNCLEAR = "[unclear]"
COMMON_SIGN_WORDS = {"exit", "entry", "entrance", "washroom", "toilet", "restroom", "lift", "elevator", "stairs",
                     "reception", "office", "laboratory", "library", "canteen", "department", "silence",
                     "emergency", "push", "pull", "smoking", "danger", "caution", "floor", "ground", "first"}
VOCAB: set[str] = set(COMMON_SIGN_WORDS)

FIRST_KW = dict(detail=1, paragraph=False, min_size=4, text_threshold=0.5, low_text=0.3,
                contrast_ths=0.05, adjust_contrast=0.7, mag_ratio=1.5)
SECOND_KW = dict(FIRST_KW, mag_ratio=2.0, min_size=3)


def set_vocab(words) -> None:
    """Words that really appear on this building's signs (place names, aliases)."""
    VOCAB.clear()
    VOCAB.update(COMMON_SIGN_WORDS)
    VOCAB.update(w.lower() for w in words if len(w) >= 4 and w.isalpha())


def _words(results) -> list[dict]:
    out = []
    for box, text, conf in results or []:
        t = str(text).strip()
        if not t:
            continue
        xs, ys = [p[0] for p in box], [p[1] for p in box]
        out.append({"text": t, "conf": float(conf), "box": [min(xs), min(ys), max(xs), max(ys)]})
    return out


def correct_word(text: str, conf: float, vocab) -> tuple[str, bool]:
    """Fix a weak alphabetic word against known sign words. Numbers and strong words are never changed."""
    t = text.strip()
    if conf >= 0.5 or len(t) < 4 or any(c.isdigit() for c in t) or not vocab:
        return t, False
    low = t.lower()
    best, br = None, 0.0
    for v in vocab:
        r = SequenceMatcher(None, low, v).ratio()
        if r > br:
            best, br = v, r
    if best and br >= 0.8 and best != low:
        return (best.upper() if sum(c.isupper() for c in t) * 2 >= len(t) else best.capitalize()), True
    return t, False


def _noise(t: str) -> bool:
    return sum(c.isalnum() for c in t) / max(len(t), 1) < 0.5


def _second_pass(reader, gray, words, keep, max_regions, t0, budget_s):
    H, W = gray.shape[:2]
    todo = sorted((w for w in words if w["conf"] < keep or (w["box"][3] - w["box"][1]) < 22),
                  key=lambda w: w["conf"])[:max_regions]
    for w in todo:
        if time.monotonic() - t0 > budget_s:
            break
        x1, y1, x2, y2 = w["box"]
        px, py = max(6, int((x2 - x1) * 0.25)), max(6, int((y2 - y1) * 0.25))
        crop = gray[max(0, int(y1) - py):min(H, int(y2) + py), max(0, int(x1) - px):min(W, int(x2) + px)]
        if crop.shape[0] < 8 or crop.shape[1] < 8:
            continue
        f = min(3.0, 900.0 / max(crop.shape[:2]))
        up = cv2.resize(crop, None, fx=f, fy=f, interpolation=cv2.INTER_CUBIC)
        res = [r for r in _words(reader.readtext(up, **SECOND_KW)) if r["conf"] >= 0.25]
        if not res:
            continue
        text = " ".join(r["text"] for r in sorted(res, key=lambda r: r["box"][0]))
        conf = sum(r["conf"] for r in res) / len(res)
        if conf > w["conf"]:
            w["text"], w["conf"] = text, conf
    return words


def _assemble(words, W, H, vocab, keep):
    toks = []
    for w in words:
        t, fixed = correct_word(w["text"], w["conf"], vocab)
        ok = (w["conf"] >= keep or fixed) and not _noise(t)
        toks.append({**w, "text": t, "ok": ok})
    lines = []
    for w in sorted(toks, key=lambda w: (w["box"][1] + w["box"][3]) / 2):
        cy, h = (w["box"][1] + w["box"][3]) / 2, max(1.0, w["box"][3] - w["box"][1])
        for ln in lines:
            if abs(cy - ln["cy"]) < 0.6 * max(h, ln["h"]):
                ln["words"].append(w)
                ln["cy"] = sum((x["box"][1] + x["box"][3]) / 2 for x in ln["words"]) / len(ln["words"])
                break
        else:
            lines.append({"cy": cy, "h": h, "words": [w]})
    out = []
    for ln in sorted(lines, key=lambda l: l["cy"]):
        ws = sorted(ln["words"], key=lambda w: w["box"][0])
        seq = [w["text"] if w["ok"] else UNCLEAR for w in ws]
        while seq and seq[0] == UNCLEAR:
            seq.pop(0)
        while seq and seq[-1] == UNCLEAR:
            seq.pop()
        seq = [t for i, t in enumerate(seq) if not (t == UNCLEAR and i and seq[i - 1] == UNCLEAR)]
        good = [w for w in ws if w["ok"]]
        if not good:
            continue
        out.append({"text": " ".join(seq),
                    "confidence": round(sum(w["conf"] for w in good) / len(good), 2),
                    "box": [max(0.0, min(w["box"][0] for w in ws) / W), max(0.0, min(w["box"][1] for w in ws) / H),
                            min(1.0, max(w["box"][2] for w in ws) / W), min(1.0, max(w["box"][3] for w in ws) / H)]})
    return out


def read_enhanced(reader, frame, vocab=None, max_side=1600, min_long_side=1280, keep=0.5,
                  second_pass=True, max_regions=8, budget_s=12.0, clahe=None):
    vocab = VOCAB if vocab is None else vocab
    t0 = time.monotonic()
    h, w = frame.shape[:2]
    long_side = max(h, w)
    scale = min(max(long_side, min_long_side), max_side) / long_side
    img = frame
    if abs(scale - 1) > 0.01:
        img = cv2.resize(frame, (round(w * scale), round(h * scale)),
                         interpolation=cv2.INTER_CUBIC if scale > 1 else cv2.INTER_AREA)
    gray = cv2.cvtColor(img, cv2.COLOR_BGR2GRAY) if img.ndim == 3 else img
    gray = (clahe or cv2.createCLAHE(clipLimit=2.0, tileGridSize=(8, 8))).apply(gray)
    H, W = gray.shape[:2]
    words = _words(reader.readtext(gray, **FIRST_KW))
    if second_pass:
        words = _second_pass(reader, gray, words, keep, max_regions, t0, budget_s)
    return _assemble(words, W, H, vocab, keep)