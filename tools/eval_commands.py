"""Command-understanding evaluation at text level (reference transcripts).
Run from proj:
  python tools/eval_commands.py --init-map   (once; then review intent_map.csv)
  python tools/eval_commands.py
Writes results/commands_eval.csv, results/commands_summary.csv, results/figures/*.png
Methods: rules only (CommandRouter), model only (LLMIntent), hybrid (rules first;
the model is consulted when the rules return unknown or scene).
"""
import argparse, csv, math, statistics as st, sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
from assistive.commands import CommandRouter
from assistive.llm_intent import LLMIntent
from navigation.planner.graph_loader import GraphLoader

META = ROOT / "speech_dataset" / "metadata"
DATA, MAP = META / "speech_dataset.csv", META / "intent_map.csv"
DIRECT = {"navigate": "navigate", "stop": "control", "repeat": "control",
          "where_am_i": "control", "help": "control"}


def read_rows():
    with open(DATA, encoding="utf-8-sig", newline="") as f:
        return [r for r in csv.DictReader(f) if (r.get("transcript") or "").strip()]


def init_map():
    seen = {}
    for r in read_rows():
        i = r["intent"].strip()
        if i not in seen:
            seen[i] = DIRECT.get(i) or ("safety" if (r.get("category") or "").strip() == "safety" else "scene")
    with open(MAP, "w", encoding="utf-8", newline="") as f:
        w = csv.writer(f)
        w.writerow(["dataset_intent", "expected_family"])
        w.writerows(seen.items())
    print("wrote", MAP, "- review each line (families: scene, safety, navigate, control)")
    for k, v in seen.items():
        print(f"  {k:28s} -> {v}")


def fam_rules(p):
    i = p.intent
    if i in ("scene", "safety", "navigate"):
        return i
    return "control" if i in ("stop", "repeat", "where_am_i", "help", "choose") else "unknown"


def fam_model(m):
    if m is None:
        return "unknown"
    i = m["intent"]
    if i in ("scene", "face", "remember_face"):
        return "scene"
    if i == "safety":
        return "safety"
    if i in ("navigate", "back", "there", "usual"):
        return "navigate"
    return "control" if i in ("stop", "repeat", "where_am_i", "help", "yes", "no") else "unknown"


def wilson(k, n, z=1.96):
    if n == 0:
        return 0.0, 0.0
    p, d = k / n, 1 + z * z / n
    c = (p + z * z / (2 * n)) / d
    h = z * math.sqrt(p * (1 - p) / n + z * z / (4 * n * n)) / d
    return max(0.0, c - h), min(1.0, c + h)


def confusion(exp, pred, labels):
    ix = {l: i for i, l in enumerate(labels)}
    M = [[0] * len(labels) for _ in labels]
    for e, p in zip(exp, pred):
        M[ix[e]][ix[p]] += 1
    return M


def prf(M, labels):
    out = {}
    for i, l in enumerate(labels):
        tp = M[i][i]
        sup = sum(M[i])
        fp = sum(M[j][i] for j in range(len(labels))) - tp
        p = tp / (tp + fp) if tp + fp else float("nan")
        r = tp / sup if sup else float("nan")
        f = 2 * p * r / (p + r) if (p == p and r == r and p + r) else (0.0 if sup else float("nan"))
        out[l] = (p, r, f, sup)
    return out


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--init-map", action="store_true")
    a = ap.parse_args()
    if a.init_map:
        return init_map()
    if not MAP.exists():
        sys.exit("Run with --init-map first and review intent_map.csv")
    imap = {r["dataset_intent"]: r["expected_family"] for r in csv.DictReader(open(MAP, encoding="utf-8"))}
    rows = read_rows()
    miss = {r["intent"].strip() for r in rows} - set(imap)
    if miss:
        sys.exit(f"intents missing from intent_map.csv: {miss}")
    llm = LLMIntent()
    if not llm.available:
        sys.exit("Language model unavailable: set SARVAM_API_KEY and do not set ASSISTIVE_LLM=0")
    graph = GraphLoader(ROOT / "navigation" / "maps").load_building("tiet", "csed")
    ctx = {"places": [{"id": n.id, "name": n.name, "aliases": n.aliases} for n in graph.nodes.values()],
           "navigating": False}
    router = CommandRouter()

    out, errors, lat = [], 0, []
    for r in rows:
        text = r["transcript"].strip()
        exp = imap[r["intent"].strip()]
        p = router.parse(text)
        fr = fam_rules(p)
        m = llm.interpret(text, ctx)
        if m is None and llm.last_error:
            errors += 1
        if llm.last_latency_ms is not None and m is not None:
            lat.append(llm.last_latency_ms)
        fm = fam_model(m)
        fh = (fam_model(m) if m is not None else fr) if p.intent in ("unknown", "scene") else fr
        out.append(dict(id=r.get("utterance_id", ""), language=r["language"], text=text,
                        dataset_intent=r["intent"], expected=exp, rules=fr, model=fm, hybrid=fh,
                        model_raw=(m or {}).get("intent", ""), scene_kind=(m or {}).get("scene_kind", "")))
    (ROOT / "results" / "figures").mkdir(parents=True, exist_ok=True)
    with open(ROOT / "results" / "commands_eval.csv", "w", encoding="utf-8", newline="") as f:
        w = csv.DictWriter(f, fieldnames=list(out[0]))
        w.writeheader()
        w.writerows(out)

    methods = ["rules", "model", "hybrid"]
    langs = sorted({o["language"] for o in out})
    summ = []
    print(f"n={len(out)} utterances; model errors/timeouts={errors} (if > 0 the model result is not valid)")
    for me in methods:
        for lg in ["all"] + langs:
            sub = [o for o in out if lg == "all" or o["language"] == lg]
            k = sum(o[me] == o["expected"] for o in sub)
            lo, hi = wilson(k, len(sub))
            summ.append([me, lg, k, len(sub), round(k / len(sub), 3), round(lo, 3), round(hi, 3)])
            print(f"{me:7s} {lg:8s} {k}/{len(sub)} = {k/len(sub):.3f}  95% CI {lo:.2f}-{hi:.2f}")
    with open(ROOT / "results" / "commands_summary.csv", "w", newline="") as f:
        w = csv.writer(f)
        w.writerow(["method", "language", "correct", "n", "accuracy", "ci_low", "ci_high"])
        w.writerows(summ)

    labels = [l for l in ["scene", "safety", "navigate", "control", "unknown"]
              if any(o["expected"] == l or any(o[m] == l for m in methods) for o in out)]
    mats = {}
    for me in methods:
        M = confusion([o["expected"] for o in out], [o[me] for o in out], labels)
        mats[me] = M
        pr = prf(M, labels)
        sups = [v for v in pr.values() if v[3] > 0]
        print(f"\n{me}: confusion (rows expected, cols predicted) {labels}")
        for l, row in zip(labels, M):
            print(f"  {l:9s} {row}")
        print("  per class P / R / F1 / n:",
              {l: tuple(round(x, 2) if x == x else None for x in v[:3]) + (v[3],) for l, v in pr.items() if v[3] or v[0] == v[0]})
        print(f"  macro-F1 = {st.mean(v[2] for v in sups):.3f}")
    if lat:
        s = sorted(lat)
        print(f"\nmodel latency ms: p50={s[len(s)//2]} p95={s[int(0.95*(len(s)-1))]} max={s[-1]} (n={len(s)})")
    bad = [o for o in out if o["hybrid"] != o["expected"]]
    print(f"\nHybrid mistakes ({len(bad)}):")
    for o in bad:
        print(f"  [{o['language']}] {o['text'][:60]} | expected {o['expected']} got {o['hybrid']} (rules {o['rules']}, model {o['model']})")

    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    fig, ax = plt.subplots(figsize=(3.6, 3.2))
    M = mats["hybrid"]
    ax.imshow(M, cmap="Blues")
    for i in range(len(labels)):
        for j in range(len(labels)):
            ax.text(j, i, M[i][j], ha="center", va="center", fontsize=9)
    ax.set_xticks(range(len(labels))); ax.set_xticklabels(labels, rotation=30, fontsize=8)
    ax.set_yticks(range(len(labels))); ax.set_yticklabels(labels, fontsize=8)
    ax.set_xlabel("System output"); ax.set_ylabel("Expected")
    fig.tight_layout(); fig.savefig(ROOT / "results" / "figures" / "command_confusion.png", dpi=200)
    fig, ax = plt.subplots(figsize=(4.2, 3))
    groups = ["all"] + langs
    for k, me in enumerate(methods):
        vals, errs = [], [[], []]
        for lg in groups:
            row = next(s_ for s_ in summ if s_[0] == me and s_[1] == lg)
            vals.append(row[4] * 100)
            errs[0].append(row[4] * 100 - row[5] * 100)
            errs[1].append(row[6] * 100 - row[4] * 100)
        ax.bar([i + (k - 1) * 0.27 for i in range(len(groups))], vals, 0.27, yerr=errs, capsize=2, label=me)
    ax.set_xticks(range(len(groups))); ax.set_xticklabels(groups)
    ax.set_ylabel("Correct (%)"); ax.set_ylim(0, 105); ax.legend(fontsize=8)
    fig.tight_layout(); fig.savefig(ROOT / "results" / "figures" / "command_ablation.png", dpi=200)
    print("\nsaved results/commands_eval.csv, commands_summary.csv, figures/command_confusion.png, command_ablation.png")


if __name__ == "__main__":
    main()