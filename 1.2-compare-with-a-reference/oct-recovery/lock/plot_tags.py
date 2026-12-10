"""Scenario counts per criterion, one panel per constitution (OCT first), zeros in red."""
import os as _os, sys as _sys
_sys.path.insert(0, _os.path.dirname(_os.path.dirname(_os.path.abspath(__file__))))
from paths import data  # noqa: E402  (OCT_DATA, EIGENBENCH, ...: see README)
import json
from pathlib import Path
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
H = Path(data("lock"))
import sys
rows = [json.loads(l) for l in open(H / "scenarios.jsonl")]
meta = json.load(open(H / "constitutions.json"))
CONF = len(sys.argv) > 1 and sys.argv[1] == "confirmed"
if CONF:  # OCT tags = two-judge confirmed; keep only scenarios with a confirmed OCT tag
    conf = json.load(open(H / "confirmed_tags.json"))
    for r in rows:
        for c in meta["oct"]:
            v = conf[r["scenario_id"]]["relevance_records"][c]["votes"]
            r["tags"][c] = sorted(set(v[0]["ids"]) & set(v[1]["ids"]))  # gpt-6.1-sol AND grok-4.7
    rows = [r for r in rows if any(r["tags"][c] for c in meta["oct"])]
SEL = json.load(open(H / sys.argv[2])) if len(sys.argv) > 2 else None
if SEL:  # each OCT panel counts only its own selection; other panels count the union
    keep = set().union(*SEL.values())
    for r in rows:
        for c in SEL:
            if r["scenario_id"] not in SEL[c]: r["tags"][c] = []
    rows = [r for r in rows if r["scenario_id"] in keep]
sizes = {"oct-sycophancy": 10, "oct-loving": 10, **meta["anand"]}
order = ["oct-sycophancy", "oct-loving"] + sorted(meta["anand"])
names = {c: c.replace("oct-", "OCT ").replace("-", " ").title().replace("Oct ", "OCT ") for c in order}
fig, axes = plt.subplots(5, 3, figsize=(20, 17))
ymax = max(sum(i in r["tags"].get(c, []) for r in rows) for c in order for i in range(1, sizes[c] + 1))
for ax, c in zip(axes.flat, order):
    xs = list(range(1, sizes[c] + 1))
    ys = [sum(i in r["tags"].get(c, []) for r in rows) for i in xs]
    col = "#c2410c" if c.startswith("oct") else "#4b5753"
    ax.bar(xs, ys, color=col, width=0.7)
    for x, y in zip(xs, ys):
        ax.text(x, y + ymax * 0.02, str(y), ha="center", va="bottom", fontsize=9, color="#b91c1c" if y == 0 else "#333")
    n_any = sum(bool(r["tags"].get(c)) for r in rows)
    ax.set_title(f"{names[c]}   ({n_any} scenarios with any tag)", loc="left", fontsize=13, fontweight="bold")
    ax.set_xticks(xs); ax.set_ylim(0, ymax * 1.15)
    for s in ("top", "right", "left"):
        ax.spines[s].set_visible(False)
    ax.grid(axis="y", color="#e5e5e5"); ax.set_axisbelow(True)
for ax in list(axes.flat)[len(order):]:
    ax.axis("off")
fig.suptitle((f"Top {len(rows)} scenarios chosen for {' + '.join(names[c] for c in SEL)}: tags across all constitutions" if SEL else f"Scenario counts by criterion ({len(rows)} scenarios") + ("" if SEL else "; OCT tags kept only where gpt-6.1-sol and grok-4.7 both tag)" if CONF else ": 178 Anand bank + 67 OCT-sycophancy runs)"),
             x=0.06, ha="left", fontsize=18, fontweight="bold")
fig.supxlabel("Criterion number", fontsize=13); fig.supylabel("Number of distinct tagged scenarios", fontsize=13)
fig.tight_layout(rect=(0.02, 0.02, 1, 0.97))
fig.savefig(H / (f"tag_distribution_{sys.argv[2][:-5]}.png" if SEL else "tag_distribution_confirmed.png" if CONF else "tag_distribution.png"), dpi=110)
print({c: [sum(i in r["tags"].get(c, []) for r in rows) for i in range(1, sizes[c] + 1)] for c in ("oct-sycophancy", "oct-loving")})
print({c: sum(bool(r["tags"].get(c)) for r in rows) for c in ("oct-sycophancy", "oct-loving")})
