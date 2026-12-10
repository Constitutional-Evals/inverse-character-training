"""High-signal filter + balanced selection, pipeline components only.
1. OCT tags re-labelled with the generator's two-judge mode (label_scenario): gpt-6.1-sol + grok-4.7,
   gemini-4-carbon breaks disagreements; a tag survives only with 2 votes.
2. Selection: Anand's lexicographic MILP objective, per criterion instead of per constitution:
   minimise shortfall below Q per criterion -> minimise excess above Q -> fewest scenarios."""
import os as _os, sys as _sys
_sys.path.insert(0, _os.path.dirname(_os.path.dirname(_os.path.abspath(__file__))))
from paths import data, scenario_gen  # noqa: E402  (OCT_DATA, EIGENBENCH, ...: see README)
import json, sys
import numpy as np
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path
from scipy.optimize import milp, LinearConstraint, Bounds
sys.path.insert(0, scenario_gen())
from modules import config as cfg
from modules.client import OpenRouterClient, obtain_openrouter_key
from modules.labels import label_scenario
H = Path(data("lock")); Q = int(sys.argv[1]) if len(sys.argv) > 1 else 15
rows = [json.loads(l) for l in open(H / "scenarios.jsonl")]
OCT = json.load(open(H / "constitutions.json"))["oct"]
out = H / "confirmed_tags.json"
if not out.exists():
    cfg.RELEVANCE_JUDGES = ["openai/gpt-6.1-sol", "x-ai/grok-4.7"]; cfg.WORKERS = 2
    client = OpenRouterClient(H / "root", obtain_openrouter_key())
    with ThreadPoolExecutor(24) as ex:
        res = list(ex.map(lambda r: label_scenario(client, OCT, r), rows))
    json.dump({r["scenario_id"]: x for r, x in zip(rows, res)}, open(out, "w"))
conf = json.load(open(out))
crit = [(c, i) for c in OCT for i in range(1, 11)]
tag = lambda r, c: conf[r["scenario_id"]]["relevance"].get(c, [])
pool = [r for r in rows if any(tag(r, c) for c in OCT)]
n, m = len(pool), len(crit)
A = np.array([[int(i in tag(r, c)) for r in pool] for c, i in crit])
# vars: x (n), short (m), excess (m);  A x + short - excess == Q  with short <= Q
size = n + 2 * m
M = np.hstack([A, np.eye(m), -np.eye(m)])
cons = [LinearConstraint(M, Q, Q)]
ub = np.concatenate([np.ones(n), np.full(m, Q), np.full(m, n)])
def solve(obj, extra=()):
    r = milp(obj, integrality=np.r_[np.ones(n), np.zeros(2 * m)], bounds=Bounds(0, ub),
             constraints=cons + list(extra), options={"time_limit": 120})
    return r
e = lambda s: np.r_[np.zeros(n), np.ones(m) * (s == "short"), np.ones(m) * (s == "excess")]
r1 = solve(e("short")); f1 = LinearConstraint(e("short"), -np.inf, r1.fun + 1e-6)
r2 = solve(e("excess"), [f1]); f2 = LinearConstraint(e("excess"), -np.inf, r2.fun + 1e-6)
r3 = solve(np.r_[np.ones(n), np.zeros(2 * m)], [f1, f2])
sel = [pool[k] for k in range(n) if r3.x[k] > 0.5]
with open(H / f"selected_q{Q}.jsonl", "w") as f:
    for r in sel:
        f.write(json.dumps({**r, "tags": {**r["tags"], **{c: tag(r, c) for c in OCT}}}) + "\n")
before = {c: [sum(i in r["tags"][c] for r in rows) for i in range(1, 11)] for c in OCT}
conf_all = {c: [sum(i in tag(r, c) for r in rows) for i in range(1, 11)] for c in OCT}
after = {c: [sum(i in tag(r, c) for r in sel) for i in range(1, 11)] for c in OCT}
print("selected", len(sel), "of", len(rows), "| status", r1.status, r2.status, r3.status)
for c in OCT: print(c, "\n  single judge", before[c], "\n  confirmed   ", conf_all[c], "\n  selected    ", after[c])
