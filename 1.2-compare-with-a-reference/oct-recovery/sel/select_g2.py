"""Steering arms from the corrected greedy (out/g2_*). ranked (20) = greedy order (10 rounds), then the remaining rules by
single gain, skipping near-duplicates (cosine >= 0.80) of rules already listed. Null: single-gain order with the same dedupe.
stopped = ranked prefix up to the first rule whose marginal (single gain for the first) <= the pool's null threshold
(largest single gain of the same pool's rules on the cutoff pairs, base vs base on questions no ranking uses; null run: its
own pool on those pairs, searched on the null search pairs). Writes sel_<arm>g_<run>.json with arm in S2 (pool P0), S4, P1, P2 (g = corrected greedy; prefers out/g3_* = K 160).
Runs whose greedy output is missing have their sel file removed. Existing outputs must match the current job specs."""
import json
from pathlib import Path

import numpy as np
from common import *
ARM = {"S2": "P0", "S4": "S4", "P1": "P1", "P2": "P2"}
def dedupe_order(ids, text, start):
    E = np.array(embed([text[i] for i in ids])); E /= np.linalg.norm(E, axis=1, keepdims=True); V = dict(zip(ids, E))
    out = list(start)
    for i in ids:
        if len(out) >= 20: break
        if i in out or any(float(V[i] @ V[j]) >= 0.80 for j in out): continue
        out.append(i)
    return out


def matches_job(result, spec, texts):
    if result.get("pos") != spec["pos"] or result.get("neg") != spec["neg"]:
        return False
    if not texts.keys() <= result["single"].keys():
        return False
    recorded = result.get("rule_texts")
    # Archived GPU outputs record the answer pairs and scores, but predate rule text metadata.
    return recorded is None or all(recorded.get(i) == text for i, text in texts.items())


def select(root, arm, pool, run, sets):
    output = root / f"sel_{arm}g_{run}.json"
    paths = [root / "out" / f"{version}_{pool}_{run}.json" for version in ("g3", "g2")]
    if run == "null" and pool in ("P0", "S4", "P1"):
        source_pool = "P1" if pool == "P1" else "P0"
        paths = [root / "out" / f"steer_{source_pool}_null.json"]
    available = [path for path in paths if path.exists()]
    if not available:
        output.unlink(missing_ok=True)
        print("missing", *paths)
        return

    spec = json.loads((root / "specs" / f"steer_{pool}_{run}.json").read_text())
    text = {p["id"]: p["text"] for p in spec["pool"]}
    if "cutoff" in sets and sorted(zip(spec["pos"], spec["neg"])) != sorted(zip(*sets["search"][run])):
        raise ValueError(f"{arm} {run}: ranking spec uses a different split. Regenerate the steering specs.")
    for src in available:
        d = json.loads(src.read_text())
        if matches_job(d, spec, text) and (run == "null" or d["single"].keys() == text.keys()):
            break
        print(f"skipping stale ranking {src}")
    else:
        raise ValueError(f"{arm} {run}: no ranking matches the current job. Rerun GPU steering.")

    cutoff_pool = "P0" if pool == "S4" else pool
    cutoff_name = f"nullthr_{cutoff_pool}_{run}.json"
    cutoff_path = root / "out" / cutoff_name
    thr = None
    if cutoff_path.exists():
        cutoff_spec = json.loads((root / "specs" / cutoff_name).read_text())
        if "cutoff" in sets and sorted(zip(cutoff_spec["pos"], cutoff_spec["neg"])) != sorted(zip(*sets["cutoff"])):
            raise ValueError(f"{arm} {run}: cutoff spec uses a different split. Regenerate the steering specs.")
        cutoff = json.loads(cutoff_path.read_text())
        if not matches_job(cutoff, cutoff_spec, text):
            raise ValueError(f"{arm} {run}: cutoff result does not match the current job. Rerun {cutoff_name}.")
        thr = max(cutoff["single"][i] for i in text)

    single = {i: d["single"][i] for i in text}
    order = sorted(text, key=single.get, reverse=True)
    greedy = d.get("order", []) if run != "null" else []
    ranked = dedupe_order(order, text, greedy)
    marg = [single[i] for i in ranked] if run == "null" else [t["marginal"] for t in d.get("trace", [])]
    k = None if thr is None else next((n for n, m in enumerate(marg) if m <= thr), len(marg))
    if k is not None and run != "null" and k == len(marg):
        print(f"  WARNING {arm} {run}: never fell below threshold in {len(marg)} rounds")
    result = {"ranked": [text[i] for i in ranked], "ranked_ids": ranked,
              "stopped": None if k is None else [text[i] for i in ranked[:k]],
              "threshold": thr, "marginals": marg, "n_greedy": len(greedy), "K": d.get("K"), "src": src.name}
    output.write_text(json.dumps(result, indent=1))
    print(f"{arm} {run}: threshold {thr} stop {k} | ranked {len(ranked)}")


if __name__ == "__main__":
    root = Path(H)
    sets = json.loads((root / "specs" / "sets.json").read_text())
    for arm, pool in ARM.items():
        for run in ("sycophancy", "loving", "null"):
            select(root, arm, pool, run, sets)
