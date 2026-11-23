"""
Check every perception component on THIS machine and say exactly what to fix.

    python tools/check_models.py                       # synthetic test image
    python tools/check_models.py --image photo.jpg     # recommended: a photo with a person/chair
    python tools/check_models.py --cpu                 # force CPU

First run needs internet (MiDaS and EasyOCR download their weights once).  Exit code is 0 when
the object detector works (everything else is optional and reported separately).
"""
import argparse
import importlib
import os
import socket
import sys
import time
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT))

import cv2                                                       # noqa: E402
import numpy as np                                               # noqa: E402


def pkg(name, import_name=None):
    try:
        m = importlib.import_module(import_name or name)
        return getattr(m, "__version__", "installed")
    except Exception as exc:                                     # noqa: BLE001
        return f"MISSING ({type(exc).__name__})"


def internet(host="github.com", port=443, timeout=3):
    try:
        socket.create_connection((host, port), timeout=timeout).close()
        return True
    except OSError:
        return False


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--image")
    ap.add_argument("--cpu", action="store_true")
    ap.add_argument("--faces", action="store_true", help="also test face detection/recognition")
    ap.add_argument("--clip", action="store_true", help="also test the optional CLIP check")
    a = ap.parse_args()
    if a.cpu:
        os.environ["PERCEPTION_DEVICE"] = "cpu"

    print("== environment ==")
    print(f"python {sys.version.split()[0]}")
    for label, imp in [("torch", "torch"), ("ultralytics", "ultralytics"), ("easyocr", "easyocr"),
                       ("opencv", "cv2"), ("transformers", "transformers"), ("timm", "timm")]:
        print(f"{label:13}{pkg(label, imp)}")
    try:
        import torch
        print(f"{'cuda':13}{'available: ' + torch.cuda.get_device_name(0) if torch.cuda.is_available() else 'not available (CPU mode)'}")
    except Exception:                                            # noqa: BLE001
        pass
    print(f"{'cv2.face':13}{'yes' if hasattr(cv2, 'face') else 'NO (needs opencv-contrib-python for face recognition)'}")
    print(f"{'yolov8n.pt':13}{'found' if (ROOT / 'yolov8n.pt').exists() else 'NOT in project root (will try to download)'}")
    print(f"{'internet':13}{'reachable' if internet() else 'NOT reachable (MiDaS/EasyOCR first-time download will fail)'}")

    from src.perception.config import PerceptionConfig
    from src.perception.pipeline import PerceptionPipeline

    cfg = PerceptionConfig.from_env()
    cfg.use_faces = a.faces
    cfg.use_clip = a.clip
    print("\n== loading components ==")
    p = PerceptionPipeline(cfg, load=False)
    for name in p._wanted():
        t0 = time.time()
        ok = p.load(name)
        print(f"{'OK  ' if ok else 'FAIL'} {name:18} {time.time() - t0:6.1f}s  {p.status[name]['detail']}")

    if a.image:
        frame = cv2.imread(a.image)
        if frame is None:
            sys.exit(f"cannot read {a.image}")
    else:
        frame = np.full((480, 640, 3), 120, np.uint8)
        cv2.rectangle(frame, (200, 120), (440, 420), (60, 90, 200), -1)
        print("\n(no --image given: using a synthetic picture; detections are not expected)")

    print("\n== analysing one frame (3 runs, the first includes lazy start-up) ==")
    outs = [p.analyze(frame) for _ in range(3)]
    o = outs[-1]
    print(f"stages that ran : {', '.join(o.ran) or 'none'}")
    for k, v in o.timings_ms.items():
        first = outs[0].timings_ms.get(k, 0)
        print(f"  {k:18} {v:8.1f} ms   (first run {first:.1f} ms)")
    for k, v in o.errors.items():
        if not k.startswith("_"):
            print(f"ERROR {k}: {v}")
    print(f"detections      : {len(o.detections)}")
    for d in o.detections[:8]:
        m = f", ~{d.distance_m} m" if d.distance_m else ""
        print(f"  {d.label:14} conf {d.confidence:.2f}  {d.position:6} {d.distance}{m}  [{d.distance_source}]")
    if "ocr" in p.components:
        t0 = time.time()
        try:
            items = p.read_text(frame)
            print(f"full-frame OCR  : {len(items)} text items in {time.time() - t0:.1f}s {[i.text for i in items[:5]]}")
        except Exception as exc:                                 # noqa: BLE001
            print(f"full-frame OCR  : ERROR {exc}")

    out_path = ROOT / "check_models_output.jpg"
    from src.perception.draw import annotate
    cv2.imwrite(str(out_path), annotate(frame, o))
    print(f"\nannotated picture written to {out_path}")

    ok = p.available
    print("\nRESULT:", "object detection works" if ok else "object detection FAILED, fix the line marked FAIL above first")
    sys.exit(0 if ok else 1)


if __name__ == "__main__":
    main()
