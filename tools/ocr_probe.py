"""OCR on your own sign photos, with and without preprocessing, at app resolution vs full resolution.
Run from proj:  python tools/ocr_probe.py      Photos in ocr_samples/ ; optional answers.txt ('file.jpg = TEXT')."""
import re
import sys
import time
from pathlib import Path

import cv2

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))
from src.perception.config import PerceptionConfig
from src.perception.pipeline import PerceptionPipeline

folder = Path("ocr_samples")
imgs = sorted(p for p in folder.glob("*") if p.suffix.lower() in {".jpg", ".jpeg", ".png"})
if not imgs:
    sys.exit("put photos in ocr_samples/")
answers = {}
if (folder / "answers.txt").exists():
    for line in (folder / "answers.txt").read_text(encoding="utf-8").splitlines():
        if "=" in line:
            k, v = line.split("=", 1)
            answers[k.strip()] = v.strip()


def norm(s):
    return re.sub(r"[^a-z0-9]", "", s.lower())


def clahe(img):
    g = cv2.createCLAHE(clipLimit=2.0, tileGridSize=(8, 8)).apply(cv2.cvtColor(img, cv2.COLOR_BGR2GRAY))
    return cv2.cvtColor(g, cv2.COLOR_GRAY2BGR)


def variants(img):
    h, w = img.shape[:2]
    app = cv2.resize(img, (640, round(h * 640 / w))) if w != 640 else img      # what the app sends today
    yield "app-640 raw", app
    yield "app-640 up2x+clahe", clahe(cv2.resize(app, None, fx=2, fy=2, interpolation=cv2.INTER_CUBIC))
    yield "full-res raw", img
    yield "full-res clahe", clahe(img)


pipe = PerceptionPipeline(PerceptionConfig())
score, total = {}, 0
for p in imgs:
    img = cv2.imread(str(p))
    if img is None:
        continue
    total += 1
    print(f"\n{p.name}  ({img.shape[1]}x{img.shape[0]})  expected: {answers.get(p.name, '-')}")
    for name, v in variants(img):
        t0 = time.time()
        try:
            items = pipe.read_text(v)
            text = " | ".join(i["text"] if isinstance(i, dict) else getattr(i, "text", str(i)) for i in items)
        except Exception as e:                                          # noqa: BLE001
            text = f"ERROR {type(e).__name__}: {e}"
        ms = round((time.time() - t0) * 1000)
        ok = p.name in answers and norm(answers[p.name]) in norm(text)
        score[name] = score.get(name, 0) + ok
        print(f"  {name:<20} {ms:>5} ms  {'OK ' if ok else '   '} {text[:90]}")
if answers:
    print("\nCorrect per variant:", {k: f"{v}/{total}" for k, v in score.items()})