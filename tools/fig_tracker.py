import csv, statistics as st
from pathlib import Path
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt

ROOT = Path(__file__).resolve().parents[1]
rows = list(csv.DictReader(open(ROOT / "results" / "localization_experiment.csv")))
ps = sorted({float(r["p_misread"]) for r in rows})
metrics = [("misreads_accepted", "Misreads accepted"),
           ("real_tags_rejected", "Real tags rejected"),
           ("wrong_steps", "Steps at wrong position")]

def agg(rule, p, key):
    v = [float(r[key]) * 100 for r in rows
         if r["rule"] == rule and float(r["p_misread"]) == p]
    return st.mean(v), (st.stdev(v) if len(v) > 1 else 0.0)

fig, axs = plt.subplots(1, 3, figsize=(9, 2.8))
w = 0.35
for ax, (key, title) in zip(axs, metrics):
    for k, (rule, label, col) in enumerate([("old", "Original", "#8c8c8c"),
                                            ("strict", "Strict", "#1f5fa8")]):
        m = [agg(rule, p, key) for p in ps]
        ax.bar([i + (k - 0.5) * w for i in range(len(ps))], [a for a, _ in m], w,
               yerr=[b for _, b in m], capsize=2, label=label, color=col)
    ax.set_xticks(range(len(ps)))
    ax.set_xticklabels([f"{int(p*100)}%" for p in ps])
    ax.set_xlabel("Misread rate")
    ax.set_ylabel("%")
    ax.set_title(title, fontsize=9)
axs[0].legend(fontsize=8)
fig.tight_layout()
out = ROOT / "results" / "figures"
out.mkdir(parents=True, exist_ok=True)
fig.savefig(out / "tracker_tradeoff.png", dpi=200)
print("saved", out / "tracker_tradeoff.png")