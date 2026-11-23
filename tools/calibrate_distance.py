"""
Calibrate distance estimation for YOUR camera.

1. Stand a person (or place a chair) in front of the camera at KNOWN distances, whole body in
   view.  Take 3-5 photos at each of e.g. 1 m, 2 m, 3 m, 4 m with the camera at chest height.
2. Name each photo with the distance in metres:   d1.0_a.jpg  d1.0_b.jpg  d2.0_a.jpg ...
3.  python tools/calibrate_distance.py --images calib_photos/ --label person

It prints the estimate error per distance and writes calibration.json (camera field of view and
depth thresholds), which the pipeline loads automatically.  Use the SAME camera and resolution
as in the real system.
"""
import argparse
import json
import math
import re
import statistics
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT))

from src.perception.config import KNOWN_HEIGHT_M                 # noqa: E402


def fit_vfov(samples, real_height_m):
    """samples: [(distance_m, box_height_px, frame_height_px)] -> vertical FOV in degrees.

    From d = H * f / h  ->  f = d * h / H (pixels); f/frame_h is resolution independent.
    """
    rel = [(d * h / real_height_m) / fh for d, h, fh in samples if d > 0 and h > 0 and fh > 0]
    if not rel:
        raise ValueError("no usable samples")
    f_rel = statistics.median(rel)
    return round(math.degrees(2 * math.atan(1 / (2 * f_rel))), 1)


def pick_threshold(near_values, far_values):
    """Midpoint between two groups of depth values (near group should be larger)."""
    if not near_values or not far_values:
        return None
    return round((statistics.median(near_values) + statistics.median(far_values)) / 2, 3)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--images", required=True)
    ap.add_argument("--label", default="person")
    ap.add_argument("--no-depth", action="store_true")
    ap.add_argument("--out", default=str(ROOT / "calibration.json"))
    a = ap.parse_args()

    import cv2
    from src.perception.config import PerceptionConfig
    from src.perception.pipeline import PerceptionPipeline

    real_h = KNOWN_HEIGHT_M.get(a.label)
    if real_h is None:
        sys.exit(f"'{a.label}' has no known real height in KNOWN_HEIGHT_M (src/perception/config.py)")

    cfg = PerceptionConfig.from_env()
    cfg.use_ocr = False
    cfg.use_faces = False
    cfg.use_depth = not a.no_depth
    cfg.depth_every = 1
    p = PerceptionPipeline(cfg)
    if not p.available:
        sys.exit("object detector did not load: " + p.status["object_detection"]["detail"])

    rows = []
    for f in sorted(Path(a.images).iterdir()):
        m = re.match(r"d([\d.]+)", f.stem)
        if not m or f.suffix.lower() not in {".jpg", ".jpeg", ".png"}:
            continue
        dist = float(m.group(1))
        img = cv2.imread(str(f))
        if img is None:
            continue
        o = p.analyze(img)
        cands = [d for d in o.detections if d.label == a.label]
        if not cands:
            print(f"  {f.name}: no '{a.label}' detected, skipped")
            continue
        d = max(cands, key=lambda c: c.height_fraction)
        depth_val = None
        if p._depth_norm is not None and p._depth_shape == (o.frame_size[1], o.frame_size[0]):
            depth_val = p.components["distance"].depth_value(p._depth_norm, d.box_px, normalized=True)
        rows.append((dist, d.box_px[3] - d.box_px[1], o.frame_size[1], depth_val, d.height_fraction))

    if not rows:
        sys.exit("no usable photos; check the file names (d1.0_a.jpg) and that the object is detected")

    vfov = fit_vfov([(d, h, fh) for d, h, fh, _, _ in rows], real_h)
    print(f"\nfitted vertical field of view: {vfov} deg (default was {cfg.vfov_deg})")
    est = lambda d_true, h, fh: real_h * (fh / 2 / math.tan(math.radians(vfov) / 2)) / h        # noqa: E731
    print(f"\n{'true m':>7} {'photos':>7} {'estimated m (median)':>22} {'error':>8} {'median depth':>13}")
    by = {}
    for d, h, fh, dv, hf in rows:
        by.setdefault(d, []).append((est(d, h, fh), dv))
    for d in sorted(by):
        e = statistics.median(x for x, _ in by[d])
        dvs = [v for _, v in by[d] if v is not None]
        print(f"{d:7.1f} {len(by[d]):7d} {e:22.2f} {100 * (e - d) / d:7.0f}% {statistics.median(dvs) if dvs else float('nan'):13.2f}")

    result = {"vfov_deg": vfov, "label": a.label, "photos": len(rows)}
    near = [dv for d, _, _, dv, _ in rows if d <= 1.2 and dv is not None]
    mid = [dv for d, _, _, dv, _ in rows if 1.8 <= d <= 2.6 and dv is not None]
    far = [dv for d, _, _, dv, _ in rows if d >= 3.5 and dv is not None]
    t1, t2 = pick_threshold(near, mid), pick_threshold(mid, far)
    if t1 and t2 and t1 > t2:
        result.update({"near_depth": t1, "mid_depth": t2})
        print(f"\ndepth thresholds: very close > {t1}, close > {t2}")
    else:
        print("\n(depth thresholds not updated: need photos at <=1.2 m, ~2 m and >=3.5 m with clearly separated depth values)")
    Path(a.out).write_text(json.dumps(result, indent=2))
    print(f"written {a.out}")


if __name__ == "__main__":
    main()
