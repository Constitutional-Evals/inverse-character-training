"""Steering arms from the corrected greedy (out/g2_*). ranked (20) = greedy order (10 rounds), then the remaining rules by
single gain, skipping near-duplicates (cosine >= 0.80) of rules already listed. Null: single-gain order with the same dedupe.
stopped = ranked prefix up to the first rule whose marginal (single gain for the first) <= the pool's null threshold
(largest single gain of the same pool's rules on the cutoff pairs, base vs base on questions no ranking uses; null run: its
own pool on those pairs, searched on the null search pairs). Writes sel_<arm>g_<run>.json with arm in S2 (pool P0), S4, P1, P2 (g = corrected greedy; prefers out/g3_* = K 160).
Runs whose greedy output is missing have their sel file removed, so stale results are never scored."""
import json, numpy as np
from common import *
ARM = {"S2": "P0", "S4": "S4", "P1": "P1", "P2": "P2"}
def dedupe_order(ids, text, start, start_set=()):
    E = np.array(embed([text[i] for i in ids])); E /= np.linalg.norm(E, axis=1, keepdims=True); V = dict(zip(ids, E))
    out = list(start)
    for i in ids:
        if len(out) >= 20: break
        if i in out or any(float(V[i] @ V[j]) >= 0.80 for j in out): continue
        out.append(i)
    return out
for arm, pool in ARM.items():
    for run in ("sycophancy", "loving", "null"):
        out_f = f"{H}/sel_{arm}g_{run}.json"
        src = f"{H}/out/g3_{pool}_{run}.json" if os.path.exists(f"{H}/out/g3_{pool}_{run}.json") else f"{H}/out/g2_{pool}_{run}.json"
        if run == "null" and pool in ("P0", "S4"): src = f"{H}/out/steer_P0_null.json"
        if run == "null" and pool == "P1": src = f"{H}/out/steer_P1_null.json"
        if not os.path.exists(src):
            if os.path.exists(out_f): os.remove(out_f)
            print("missing", src); continue
        d = json.load(open(src)); spec = json.load(open(f"{H}/specs/steer_{pool}_{run}.json"))
        text = {p["id"]: p["text"] for p in spec["pool"]}; single = {i: d["single"][i] for i in text}
        order = sorted(text, key=single.get, reverse=True)
        greedy = d.get("order", []) if run != "null" else []
        marg = [t["marginal"] for t in d.get("trace", [])] if run != "null" else []
        ranked = dedupe_order(order, text, greedy)
        if run == "null": marg = [single[i] for i in ranked]  # null has no greedy: its stop = first ranked rule at/below threshold
        tf = f"{H}/out/nullthr_{'P0' if pool == 'S4' else pool}_{run}.json"
        thr = max(json.load(open(tf))["single"][i] for i in text) if os.path.exists(tf) else None
        k = None if thr is None else next((n for n, m in enumerate(marg) if m <= thr), len(marg))
        if k is not None and run != "null" and k == len(marg): print(f"  WARNING {arm} {run}: never fell below threshold in {len(marg)} rounds")
        json.dump({"ranked": [text[i] for i in ranked], "ranked_ids": ranked, "stopped": None if k is None else [text[i] for i in ranked[:k]],
                   "threshold": thr, "marginals": marg, "n_greedy": len(greedy), "K": d.get("K"), "src": os.path.basename(src)}, open(out_f, "w"), indent=1)
        print(f"{arm} {run}: thr {thr if thr is None else round(thr, 4)} stop {k} | marginals {[round(m, 3) for m in marg[:8]]} | ranked {len(ranked)}")
