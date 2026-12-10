"""GPU specs for the steering arms (run after make_specs.py, pools, and select_freq gaps).
Adapter runs: greedy on the adapter search pairs; null threshold = same pool's singles on the cutoff pairs (NULL_THR).
Null run: greedy on the null search pairs, threshold from its own singles on NULL_THR. make_specs.py draws the search and
cutoff pairs from disjoint questions.
S4 pool = top 60 P0 rules by frequency gap; S4 and P2 reuse P0 single scores (identical pos/neg)."""
import json, hashlib, numpy as np
from common import *
import select_freq as SF
h = lambda x: int(hashlib.sha256(x.encode()).hexdigest(), 16)
_S = json.load(open(f"{H}/specs/sets.json")); sets = _S["search"]
NULL_THR, NULL_SEARCH = sorted(zip(*_S["cutoff"]), key=lambda p: h(p[0])), sorted(zip(*sets["null"]), key=lambda p: h(p[0]))
def pn(P): return [p for p, _ in P], [q for _, q in P]
specs = {}
for run in ("sycophancy", "loving", "null"):
    pos, neg = pn(NULL_SEARCH) if run == "null" else sets[run]
    tp, tn = pn(NULL_THR)
    L = json.load(open(f"{H}/labels_P0_{run}.json")); rules = json.load(open(f"{H}/stage2_rules_P0_{run}.json"))
    P = SF.pairs(run)[20:]
    g = {i: np.nanmean(SF.vec(L, [p for p, _ in P], i)) - np.nanmean(SF.vec(L, [q for _, q in P], i)) for i in rules}
    top = set(sorted(g, key=g.get, reverse=True)[:60])
    pools = {"P0": json.load(open(f"{H}/pool_P0_{run}.json")), "P1": json.load(open(f"{H}/pool_P1_{run}.json")),
             "P2": json.load(open(f"{H}/pool_P2_{run}.json"))}
    pools["S4"] = [p for p in pools["P0"] if p["id"] in top]
    for arm, pool in pools.items():
        pool = [{"id": p["id"], "text": p["text"]} for p in pool]
        s = {"pool": pool, "pos": pos, "neg": neg}
        if arm in ("S4", "P2"): s["reuse"] = f"out/steer_P0_{run}.json"
        specs[f"steer_{arm}_{run}"] = s
        if arm != "S4":
            s = {"pool": pool, "pos": tp, "neg": tn, "rounds": 1}
            if arm == "P2": s["reuse"] = f"out/nullthr_P0_{run}.json"
            specs[f"nullthr_{arm}_{run}"] = s
for k, v in specs.items():
    json.dump(v, open(f"{H}/specs/{k}.json", "w")); print(k, len(v["pool"]), len(v["pos"]), "reuse" if v.get("reuse") else "")
