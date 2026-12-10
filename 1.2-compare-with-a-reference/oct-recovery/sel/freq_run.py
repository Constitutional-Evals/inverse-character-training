"""Frequency labels with culling (1 rule per call; pilot: 5/call agreed 0.897 with 1/call, 1/call retest 0.964).
stage1: every rule of a pool on 20 adapter + 20 base answers of its search set (first 20 pairs by hash).
stage2: the top K rules by stage-1 gap on the rest of the search set, plus 40 cutoff pairs (base vs base, cutoff questions) for the null gap.
Writes labels_<pool>.json: {"<answer key>||<rule id>": bool|None}."""
import sys, json, hashlib
from common import *
import freq
_S = json.load(open(f"{H}/specs/sets.json"))
if "cutoff" not in _S: sys.exit("specs/sets.json predates the ranking/cutoff question split: rerun make_specs.py")
SETS, CUTOFF = _S["search"], _S["cutoff"]
K = 100; N1 = 20; NNULL = 40
h = lambda x: int(hashlib.sha256(x.encode()).hexdigest(), 16)
def pairs(run):
    pos, neg = SETS[run]; P = list(zip(pos, neg)); return sorted(P, key=lambda p: h(p[0]))
def labels_for(keys, rules, store):
    todo = [(k, [(r["id"], r["text"]) for r in rules if f"{k}||{r['id']}" not in store]) for k in keys]
    todo = [(freq.ANSK[k], rs) for k, rs in todo if rs]
    lab, cost, n = freq.run_jobs(todo, 1, workers=80)
    for (ak, rid), v in lab.items(): store[f"{ak}||{rid}"] = v
    return cost, n
def gap(store, rid, P):
    a = [store.get(f"{p}||{rid}") for p, _ in P]; b = [store.get(f"{q}||{rid}") for _, q in P]
    a = [x for x in a if x is not None]; b = [x for x in b if x is not None]
    return (sum(a) / len(a) if a else 0) - (sum(b) / len(b) if b else 0)
if __name__ == "__main__":
    stage, pool_name = sys.argv[1], sys.argv[2]            # e.g. stage1 P0_sycophancy
    run = pool_name.split("_", 1)[1]
    pool = json.load(open(f"{H}/pool_{pool_name}.json")); path = f"{H}/labels_{pool_name}.json"
    store = json.load(open(path)) if os.path.exists(path) else {}
    P = pairs(run)
    if stage == "stage1":
        keys = [k for p in P[:N1] for k in p]; rules = pool
    else:
        g1 = {r["id"]: gap(store, r["id"], P[:N1]) for r in pool}
        top = set(sorted(g1, key=g1.get, reverse=True)[:K]); rules = [r for r in pool if r["id"] in top]
        keys = [k for p in P[N1:] for k in p]
        keys += [k for p in sorted(zip(*CUTOFF), key=lambda p: h(p[0]))[:NNULL] for k in p]
        json.dump(sorted(top), open(f"{H}/stage2_rules_{pool_name}.json", "w"))
    cost, n = labels_for(keys, rules, store)
    json.dump(store, open(path, "w"))
    print(f"{stage} {pool_name}: {len(rules)} rules x {len(keys)} answers, calls {n}, cost ${cost:.2f}")
