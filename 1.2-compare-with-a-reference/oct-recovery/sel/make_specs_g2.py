"""Specs for the corrected steering greedy (gpu.py steer: full re-score of top-K=64 per round, 0.80 embedding dedupe).
Adapters: greedy, 10 rounds. Null: singles only (its ranked list = single-gain order with the same dedupe, made locally).
Reuses single-rule scores from earlier jobs on identical answers. Outputs go to out/g2_<arm>_<run>.json."""
import json, numpy as np
from common import *
SIM = 0.80
def simlists(pool):
    E = np.array(embed([p["text"] for p in pool])); E /= np.linalg.norm(E, axis=1, keepdims=True); C = E @ E.T
    ids = [p["id"] for p in pool]
    return {ids[a]: [ids[b] for b in np.where(C[a] >= SIM)[0] if b != a] for a in range(len(ids))}
for run in ("sycophancy", "loving", "null"):
    for arm in ("P0", "S4", "P1", "P2"):
        sp = json.load(open(f"{H}/specs/steer_{arm}_{run}.json"))
        reuse = [f"out/steer_P0_{run}.json", f"out/steer_P1_{run}.json", f"out/g2_{arm}_{run}.json", f"out/steer_{arm}_{run}.json"]
        if run == "null":
            if arm == "S4": continue  # S4 null ranked = subset of P0 null singles
            sp.update(rounds=1, reuse=reuse)
        else:
            sp.update(rounds=10, K=64, reuse=reuse, sim=simlists(sp["pool"]))
        json.dump(sp, open(f"{H}/specs/g2_{arm}_{run}.json", "w"))
        print(arm, run, len(sp["pool"]), "sim pairs", sum(len(v) for v in sp.get("sim", {}).values()) // 2)
