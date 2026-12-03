"""Sweep strict-filter settings. Run from proj:  python tools/sweep_tracker.py
Writes results/tracker_sweep.csv and results/figures/tracker_sweep.png
Simulated only (same simulation as experiment_localization.py).
Pre-stated selection rule: lowest misreads accepted with real tags rejected <= 5%
at p_misread = 0.05.
"""
import csv, random, statistics as st, sys
from collections import deque
from pathlib import Path
from types import SimpleNamespace

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT))
from navigation.config import NavigationConfig
from navigation.localization.tracker import Tracker
from navigation.planner.graph_loader import GraphLoader

graph = GraphLoader("navigation/maps").load_building("tiet", "csed")
IDS = list(graph.nodes)


def hops_fn(limit):
    def f(a, b):
        seen, frontier = {a}, {a}
        for h in range(1, limit + 1):
            nxt = set()
            for n in frontier:
                for e in graph.adjacency.get(n, []):
                    if e.destination == b:
                        return h
                    if e.destination not in seen:
                        seen.add(e.destination); nxt.add(e.destination)
            frontier = nxt
        return None
    return f


def path(a, b):
    prev, q = {a: None}, deque([a])
    while q:
        n = q.popleft()
        if n == b:
            break
        for e in graph.adjacency.get(n, []):
            if e.destination not in prev:
                prev[e.destination] = n; q.append(e.destination)
    if b not in prev:
        return [a]
    out = []
    while b is not None:
        out.append(b); b = prev[b]
    return out[::-1]


def pose(nid):
    n = graph.nodes[nid]
    return SimpleNamespace(node=n, floor=n.floor, x=n.x, y=n.y)


def run(seed, strict, hops, conf, p_mis, p_read=0.7, trips=200):
    rng = random.Random(seed)
    cfg = NavigationConfig(strict_jump_filter=strict, max_tag_skip_hops=hops,
                           jump_confirmations=conf)
    t_now = [0.0]
    tr = Tracker(cfg, clock=lambda: t_now[0], hop_distance=hops_fn(cfg.max_tag_skip_hops))
    wrong = total = mis_n = mis_acc = real_n = real_rej = 0
    for _ in range(trips):
        p = path(rng.choice(IDS), rng.choice(IDS))
        tr.reset()
        for i, truth in enumerate(p):
            t_now[0] += 1.0
            if i == 0 or rng.random() < p_read:
                seen, is_mis = truth, False
                if i > 0 and rng.random() < p_mis:
                    seen = rng.choice([n for n in IDS if n != truth])
                    is_mis = True
                tr.update(pose(seen))
                if i > 0:
                    ok_now = tr.current_pose.node.id == seen
                    if is_mis:
                        mis_n += 1; mis_acc += ok_now
                    else:
                        real_n += 1; real_rej += (not ok_now)
            total += 1
            cur = tr.current_pose
            if cur is not None and cur.node.id != truth:
                wrong += 1
    return (wrong / total, mis_acc / max(mis_n, 1), real_rej / max(real_n, 1))


SEEDS = range(20)
configs = [("old", False, 2, 3)]
for h in (1, 2, 3):
    for c in (2, 3, 4):
        configs.append((f"strict_h{h}_c{c}", True, h, c))

rows = []
print("p_mis  config            wrong%  mis_acc%  real_rej%   (mean +- sd, 20 seeds)")
for p_mis in (0.0, 0.01, 0.05, 0.10):
    for name, strict, h, c in configs:
        r = [run(s, strict, h, c, p_mis) for s in SEEDS]
        mean = [st.mean(x[k] for x in r) * 100 for k in range(3)]
        sd = [st.stdev(x[k] for x in r) * 100 for k in range(3)]
        rows.append([p_mis, name, h, c] + [round(v, 3) for pair in zip(mean, sd) for v in pair])
        print(f"{p_mis:<6} {name:<16} {mean[0]:6.2f}  {mean[1]:8.2f}  {mean[2]:8.2f}"
              f"   (sd {sd[0]:.2f} {sd[1]:.2f} {sd[2]:.2f})")

Path("results/figures").mkdir(parents=True, exist_ok=True)
with open("results/tracker_sweep.csv", "w", newline="") as f:
    w = csv.writer(f)
    w.writerow(["p_misread", "config", "hops", "confirms", "wrong_mean", "wrong_sd",
                "misacc_mean", "misacc_sd", "rej_mean", "rej_sd"])
    w.writerows(rows)

# pre-stated selection rule
cand = [r for r in rows if r[0] == 0.05 and r[1] != "old" and r[8] <= 5.0]
if cand:
    best = min(cand, key=lambda r: r[6])
    print("\nSELECTED (rule: lowest misreads accepted, real rejected <= 5% at 5% misread):",
          best[1], "misreads_acc", best[6], "real_rej", best[8])
else:
    print("\nNo strict setting meets real_rejected <= 5% at 5% misread.")

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
fig, axs = plt.subplots(1, 3, figsize=(9, 3), sharey=True)
for ax, p in zip(axs, (0.01, 0.05, 0.10)):
    for r in rows:
        if r[0] != p or (r[1] != "old" and r[3] != 3):
            continue
        old = r[1] == "old"
        ax.errorbar(r[8], r[6], xerr=r[9], yerr=r[7], fmt="*" if old else "o",
                    color="#555" if old else "#1f5fa8", ms=9 if old else 5,
                    capsize=2, lw=0.8)
        ax.annotate("old" if old else f"h{r[2]}c{r[3]}", (r[8], r[6]),
                    fontsize=6, xytext=(3, 3), textcoords="offset points")
    ax.set_title(f"{int(p*100)}% misread", fontsize=9)
    ax.set_xlabel("Real tags rejected (%)")
    ax.set_ylim(0, 110)
axs[0].set_ylabel("Misreads accepted (%)")
fig.tight_layout()
fig.savefig("results/figures/tracker_sweep.png", dpi=200)
print("saved results/figures/tracker_sweep.png")