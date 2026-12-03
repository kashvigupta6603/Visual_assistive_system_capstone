"""Image-level obstacle detection eval. Run from proj:
    python tools/eval_obstacles.py --data dataset_coco
Writes results/obstacles_eval.csv, results/obstacles_summary.csv,
results/figures/obstacles_recall.png
One label per image => recall per class is exact; precision is a LOWER bound
(an image labelled 'people' may legitimately contain a chair).
"""
import argparse, csv, math, statistics, time
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
GROUPS = {"chair": {"chair"}, "people": {"person"},
          "bag": {"backpack", "handbag", "suitcase"}, "bed": {"bed"}}
UNSUPPORTED = {"door", "stairs"}  # no COCO class


def wilson(k, n, z=1.96):
    if n == 0:
        return (0.0, 0.0)
    p = k / n
    d = 1 + z * z / n
    c = (p + z * z / (2 * n)) / d
    h = z * math.sqrt(p * (1 - p) / n + z * z / (4 * n * n)) / d
    return (max(0.0, c - h), min(1.0, c + h))


def find_weights(arg):
    if arg:
        return arg
    for p in ROOT.rglob("yolov8n*.pt"):
        return str(p)
    return "yolov8n.pt"


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--data", default="dataset_coco")
    ap.add_argument("--weights", default="")
    ap.add_argument("--conf", type=float, default=0.35)  # same as risk min_conf
    a = ap.parse_args()

    from ultralytics import YOLO
    import cv2
    model = YOLO(find_weights(a.weights))
    data = Path(a.data)
    rows_in = list(csv.DictReader(open(data / "obstacle_image_labels.csv")))
    present = [(r["image"], r["label"]) for r in rows_in if (data / r["image"]).exists()]
    print(f"labels={len(rows_in)} images_found={len(present)} missing={len(rows_in)-len(present)}")

    model.predict(cv2.imread(str(data / present[0][0])), conf=a.conf, verbose=False)  # warm-up
    out, ms = [], []
    for name, label in present:
        img = cv2.imread(str(data / name))
        t0 = time.perf_counter()
        res = model.predict(img, conf=a.conf, verbose=False)[0]
        ms.append((time.perf_counter() - t0) * 1000)
        found = sorted({res.names[int(c)] for c in res.boxes.cls})
        groups = sorted(g for g, s in GROUPS.items() if s & set(found))
        out.append(dict(image=name, label=label, coco_found=" ".join(found),
                        groups=" ".join(groups), ms=round(ms[-1], 1)))

    R = ROOT / "results"
    (R / "figures").mkdir(parents=True, exist_ok=True)
    with open(R / "obstacles_eval.csv", "w", newline="", encoding="utf-8") as f:
        w = csv.DictWriter(f, fieldnames=list(out[0]))
        w.writeheader(); w.writerows(out)

    summ, plot = [], []
    print(f"{'class':8s} {'n':>3s} {'recall':>7s}  95% CI        precision(lower bound)")
    for g in GROUPS:
        n = sum(r["label"] == g for r in out)
        tp = sum(r["label"] == g and g in r["groups"].split() for r in out)
        pred = sum(g in r["groups"].split() for r in out)
        lo, hi = wilson(tp, n)
        prec = tp / pred if pred else float("nan")
        print(f"{g:8s} {n:3d} {tp/max(n,1):7.2f}  {lo:.2f}-{hi:.2f}   {prec:.2f} ({tp}/{pred})")
        summ.append([g, n, tp, round(tp / max(n, 1), 4), round(lo, 4), round(hi, 4),
                     tp, pred, "supported"])
        if n:
            plot.append((g, tp / n, lo, hi, n))
    for g in UNSUPPORTED:
        n = sum(r["label"] == g for r in out)
        if n:
            seen = {}
            for r in out:
                if r["label"] == g:
                    for c in r["coco_found"].split():
                        seen[c] = seen.get(c, 0) + 1
            print(f"{g:8s} {n:3d}  not a COCO class; COCO labels seen: {seen}")
            summ.append([g, n, "", "", "", "", "", "", "unsupported_by_COCO"])
    print(f"ms/image: mean {statistics.mean(ms):.1f}  median {statistics.median(ms):.1f}  "
          f"p95 {sorted(ms)[int(0.95*(len(ms)-1))]:.1f}  (CPU, after warm-up)")
    with open(R / "obstacles_summary.csv", "w", newline="", encoding="utf-8") as f:
        w = csv.writer(f)
        w.writerow(["class", "n", "tp", "recall", "ci_lo", "ci_hi", "tp_p", "pred", "status"])
        w.writerows(summ)

    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    fig, ax = plt.subplots(figsize=(4.2, 2.8))
    xs = range(len(plot))
    ax.bar(xs, [p[1] * 100 for p in plot], color="#1f5fa8",
           yerr=[[(p[1] - p[2]) * 100 for p in plot], [(p[3] - p[1]) * 100 for p in plot]],
           capsize=3)
    ax.set_xticks(list(xs))
    ax.set_xticklabels([f"{p[0]}\n(n={p[4]})" for p in plot], fontsize=8)
    ax.set_ylabel("Image-level recall (%)")
    ax.set_ylim(0, 105)
    fig.tight_layout()
    fig.savefig(R / "figures" / "obstacles_recall.png", dpi=200)
    print("saved results/figures/obstacles_recall.png")


if __name__ == "__main__":
    main()