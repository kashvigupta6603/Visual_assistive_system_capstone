"""
Small, honest perception evaluation on YOUR OWN indoor photos (works on a CPU).

STEP 1  python tools/benchmark_perception.py run --images my_photos/ --out perc_out/
        -> perc_out/annotated/   photos with numbered boxes (look at them)
        -> perc_out/review.csv   one row per detection; column "correct" is EMPTY: write 1 or 0
        -> perc_out/missed.csv   header only: add rows  image,label,count  for objects it MISSED
        prints latency per stage on this machine

STEP 2  fill in the two CSV files by hand (about 20-30 minutes for ~100 photos)

STEP 3  python tools/benchmark_perception.py score --out perc_out/
        -> precision overall and per class; recall for classes listed in missed.csv

Report it as "N images, M detections, labelled by the authors", never as a COCO/mAP result.
Use photos from the real building: corridors, doors, chairs, people, signs, different light.
"""
import argparse
import csv
import statistics
import sys
from collections import defaultdict
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT))
EXT = {".jpg", ".jpeg", ".png", ".bmp"}


def run(a, pipeline=None):
    import cv2
    from src.perception.draw import annotate

    imgs = sorted(p for p in Path(a.images).iterdir() if p.suffix.lower() in EXT)
    if not imgs:
        sys.exit(f"no images found in {a.images}")
    if pipeline is None:
        from src.perception.config import PerceptionConfig
        from src.perception.pipeline import PerceptionPipeline
        cfg = PerceptionConfig.from_env()
        cfg.yolo_conf = a.conf
        cfg.depth_every = 1
        cfg.use_ocr = False
        pipeline = PerceptionPipeline(cfg)
    if not pipeline.available:
        sys.exit("object detector did not load. Run tools/check_models.py first.")

    out = Path(a.out)
    (out / "annotated").mkdir(parents=True, exist_ok=True)
    pipeline.warmup()
    rows, times = [], defaultdict(list)
    for path in imgs:
        frame = cv2.imread(str(path))
        if frame is None:
            print("skip unreadable", path.name)
            continue
        o = pipeline.analyze(frame)
        for k, v in o.timings_ms.items():
            times[k].append(v)
        for k, d in enumerate(o.detections):
            x1, y1, x2, y2 = d.box_px
            rows.append([path.name, k, d.label, f"{d.confidence:.2f}", d.distance, d.distance_m or "", x1, y1, x2, y2, ""])
        cv2.imwrite(str(out / "annotated" / path.name), annotate(cv2.resize(frame, o.frame_size), o))

    with open(out / "review.csv", "w", newline="", encoding="utf-8") as f:
        w = csv.writer(f)
        w.writerow(["image", "det_id", "label", "conf", "distance", "distance_m", "x1", "y1", "x2", "y2", "correct"])
        w.writerows(rows)
    with open(out / "missed.csv", "w", newline="", encoding="utf-8") as f:
        csv.writer(f).writerow(["image", "label", "count"])

    print(f"\n{len(imgs)} images, {len(rows)} detections")
    for k, t in times.items():
        t = sorted(t)
        print(f"{k:18} mean {statistics.mean(t):8.1f} ms   p95 {t[int(.95 * (len(t) - 1))]:8.1f} ms")
    print(f"\nNext: label {out / 'review.csv'} (correct = 1 or 0), fill {out / 'missed.csv'}, then run 'score'.")


def score(a):
    out = Path(a.out)
    tp, fp = defaultdict(int), defaultdict(int)
    unlabeled = 0
    for r in csv.DictReader(open(out / "review.csv", encoding="utf-8")):
        c = (r["correct"] or "").strip()
        if c not in ("0", "1"):
            unlabeled += 1
            continue
        (tp if c == "1" else fp)[r["label"]] += 1
    if unlabeled:
        print(f"WARNING: {unlabeled} detections have no 0/1 label and are ignored.\n")
    missed = defaultdict(int)
    mp = out / "missed.csv"
    if mp.exists():
        for r in csv.DictReader(open(mp, encoding="utf-8")):
            if r.get("label") and (r.get("count") or "").strip().isdigit():
                missed[r["label"]] += int(r["count"])
    T, F = sum(tp.values()), sum(fp.values())
    print(f"overall precision: {100 * T / (T + F):.1f}%  ({T} correct of {T + F} labelled detections)" if T + F else "no labelled detections")
    print(f"\n{'class':16}{'TP':>5}{'FP':>5}{'precision':>11}{'missed':>8}{'recall':>9}")
    for c in sorted(set(tp) | set(fp) | set(missed)):
        t, f, m = tp.get(c, 0), fp.get(c, 0), missed.get(c, 0)
        p = f"{100 * t / (t + f):.0f}%" if t + f else "-"
        rc = f"{100 * t / (t + m):.0f}%" if (t + m) and c in missed else "n/a"
        print(f"{c:16}{t:>5}{f:>5}{p:>11}{m:>8}{rc:>9}")
    print("\nRecall is only reported for classes listed in missed.csv, and counts only what you listed.")
    return {"tp": dict(tp), "fp": dict(fp), "missed": dict(missed)}


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    sub = ap.add_subparsers(dest="cmd", required=True)
    r = sub.add_parser("run"); r.add_argument("--images", required=True); r.add_argument("--out", default="perc_out"); r.add_argument("--conf", type=float, default=0.4)
    s = sub.add_parser("score"); s.add_argument("--out", default="perc_out")
    a = ap.parse_args()
    run(a) if a.cmd == "run" else score(a)
