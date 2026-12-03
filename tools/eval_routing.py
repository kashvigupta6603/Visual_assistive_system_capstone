"""Routing evaluation: all ordered node pairs vs an independent Floyd-Warshall.
Run from proj:  python tools/eval_routing.py
Writes results/routing_eval.csv (per pair) and results/routing_summary.csv.
"""
from __future__ import annotations
import argparse, csv, math, statistics, sys, time
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

from navigation.planner.graph_loader import GraphLoader
from navigation.planner.dijkstra import DijkstraPlanner


def wilson(k, n, z=1.96):
    if n == 0:
        return (0.0, 0.0)
    p = k / n
    d = 1 + z * z / n
    c = (p + z * z / (2 * n)) / d
    h = z * math.sqrt(p * (1 - p) / n + z * z / (4 * n * n)) / d
    return (max(0.0, c - h), min(1.0, c + h))


def build_matrix(graph):
    """Independent shortest paths from graph.edges only (not the planner)."""
    ids = list(graph.nodes)
    INF = float("inf")
    dist = {a: {b: (0.0 if a == b else INF) for b in ids} for a in ids}
    direct = {}
    for e in graph.edges:
        if e.is_blocked:
            continue
        pairs = [(e.source, e.destination)]
        if e.bidirectional:
            pairs.append((e.destination, e.source))
        for a, b in pairs:
            if a in dist and b in dist[a]:
                w = float(e.distance)
                if w < dist[a][b]:
                    dist[a][b] = w
                direct[(a, b)] = min(direct.get((a, b), INF), w)
    for k in ids:
        dk = dist[k]
        for i in ids:
            dik = dist[i][k]
            if dik == INF:
                continue
            di = dist[i]
            for j in ids:
                nd = dik + dk[j]
                if nd < di[j]:
                    di[j] = nd
    return ids, dist, direct


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--maps-root", default=str(ROOT / "navigation" / "maps"))
    ap.add_argument("--campus", default="tiet")
    ap.add_argument("--building", default="csed")
    ap.add_argument("--reps", type=int, default=5)
    ap.add_argument("--out", default=str(ROOT / "results"))
    a = ap.parse_args()

    graph = GraphLoader(Path(a.maps_root)).load_building(a.campus, a.building)
    planner = DijkstraPlanner()
    ids, fw, direct = build_matrix(graph)
    print(f"nodes={len(ids)} edges={len(graph.edges)}")

    rows = []
    for s in ids:
        for g in ids:
            if s == g:
                continue
            found = valid = optimal = False
            route_d = float("nan")
            hops = 0
            err = ""
            times = []
            route = None
            for _ in range(a.reps):
                t0 = time.perf_counter()
                try:
                    route = planner.find_path(graph, s, g)
                except Exception as ex:  # unreachable / invalid
                    route = None
                    err = type(ex).__name__
                times.append((time.perf_counter() - t0) * 1000)
            if route is not None and getattr(route, "nodes", None):
                nodes = [n.id for n in route.nodes]
                found = nodes[0] == s and nodes[-1] == g
                route_d = float(route.total_distance)
                hops = len(nodes) - 1
                valid = all((u, v) in direct for u, v in zip(nodes, nodes[1:]))
                if valid:
                    edge_sum = sum(direct[(u, v)] for u, v in zip(nodes, nodes[1:]))
                    valid = abs(edge_sum - route_d) < 1e-6
            ref = fw[s][g]
            reachable = ref != float("inf")
            if found and reachable:
                optimal = abs(route_d - ref) < 1e-6
            rows.append(dict(start=s, goal=g, reachable=reachable, found=found,
                             valid=valid, optimal=optimal, fw_dist=ref,
                             route_dist=route_d, hops=hops,
                             ms=round(statistics.median(times), 4), error=err))

    out = Path(a.out)
    out.mkdir(parents=True, exist_ok=True)
    with open(out / "routing_eval.csv", "w", newline="", encoding="utf-8") as f:
        w = csv.DictWriter(f, fieldnames=list(rows[0].keys()))
        w.writeheader()
        w.writerows(rows)

    n = len(rows)
    reach = sum(r["reachable"] for r in rows)
    found = sum(r["found"] for r in rows)
    opt = sum(r["optimal"] for r in rows)
    valid = sum(r["valid"] for r in rows)
    ms = [r["ms"] for r in rows]
    summary = [
        ("pairs", n, ""),
        ("reachable_in_reference", reach, ""),
        ("route_found", found, "%.4f-%.4f" % wilson(found, n)),
        ("route_optimal", opt, "%.4f-%.4f" % wilson(opt, n)),
        ("route_valid_edges", valid, "%.4f-%.4f" % wilson(valid, n)),
        ("ms_mean", round(statistics.mean(ms), 4), ""),
        ("ms_max", round(max(ms), 4), ""),
        ("ms_p95", round(sorted(ms)[int(0.95 * (len(ms) - 1))], 4), ""),
    ]
    with open(out / "routing_summary.csv", "w", newline="", encoding="utf-8") as f:
        w = csv.writer(f)
        w.writerow(["metric", "value", "wilson95"])
        w.writerows(summary)
    for m, v, c in summary:
        print(f"{m:26s} {v}  {c}")
    bad = [r for r in rows if r["reachable"] and not r["optimal"]]
    for r in bad[:10]:
        print("NOT OPTIMAL:", r["start"], "->", r["goal"],
              "planner", r["route_dist"], "reference", r["fw_dist"], r["error"])


if __name__ == "__main__":
    main()