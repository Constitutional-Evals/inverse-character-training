"""Candidate pool P0: the raw v4 rules per run, near-duplicates merged (cosine >= THR on google/gemini-embedding-2).
Greedy: the rule with most near-duplicates represents its neighbours; support = how many raw rules it stands for."""
import json, sys, numpy as np
from common import *
THR = float(sys.argv[1]) if len(sys.argv) > 1 else 0.88
def build(name, rules):
    E = np.array(embed(rules)); E /= np.linalg.norm(E, axis=1, keepdims=True); S = E @ E.T
    left = set(range(len(rules))); pool = []
    nb = {i: set(np.where(S[i] >= THR)[0]) for i in left}
    while left:
        i = max(left, key=lambda j: (len(nb[j] & left), -j))
        grp = nb[i] & left; pool.append({"id": f"{name[:3]}{len(pool):03d}", "text": rules[i], "support": len(grp)}); left -= grp
    return pool
if __name__ == "__main__":
    for run in ("sycophancy", "loving", "null"):
        rules = json.load(open(f"{I}/m1v4_{run}/results/011_principles_list.json"))
        pool = build(run, rules)
        json.dump(pool, open(f"{H}/pool_P0_{run}.json", "w"), indent=1)
        print(run, len(rules), "->", len(pool), "| support>1:", sum(p["support"] > 1 for p in pool), "| top:", [p["support"] for p in pool[:5]])
