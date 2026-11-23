"""Strict vs old tracker rule under misread tags. Multi-seed.
Run from project root:  python tools/experiment_localization.py
Simulated only: no real tag data. Writes results/localization_experiment.csv
"""
import csv, random, statistics, sys
from collections import deque
from pathlib import Path
from types import SimpleNamespace

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))
from navigation.config import NavigationConfig
from navigation.localization.tracker import Tracker
from navigation.planner.graph_loader import GraphLoader  # adjust if import differs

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


def run(seed, strict, p_mis, p_read=0.7, trips=200):
    rng = random.Random(seed)
    cfg = NavigationConfig(strict_jump_filter=strict)
    t_now = [0.0]
    tr = Tracker(cfg, clock=lambda: t_now[0], hop_distance=hops_fn(cfg.max_tag_skip_hops))
    wrong = total = 0
    mis_n = mis_acc = real_n = real_rej = 0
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
    return (wrong / total,
            mis_acc / max(mis_n, 1),
            real_rej / max(real_n, 1))


Path("results").mkdir(exist_ok=True)
rows = []
print("misread rule   wrong-steps  misreads-accepted  real-tags-rejected   (mean of 20 seeds)")
for p_mis in (0.01, 0.05, 0.10):
    for strict in (False, True):
        r = [run(s, strict, p_mis) for s in range(20)]
        m = [statistics.mean(x[k] for x in r) for k in range(3)]
        name = "strict" if strict else "old"
        print(f"{p_mis:<7} {name:<6} {m[0]*100:6.2f}%     {m[1]*100:6.2f}%          {m[2]*100:6.2f}%")
        rows.append([p_mis, name] + [round(v, 5) for v in m])
with open("results/localization_experiment.csv", "w", newline="") as f:
    w = csv.writer(f)
    w.writerow(["p_misread", "rule", "wrong_steps", "misreads_accepted", "real_tags_rejected"])
    w.writerows(rows)