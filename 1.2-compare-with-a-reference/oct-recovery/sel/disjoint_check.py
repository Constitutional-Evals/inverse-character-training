"""Saved-data check for the archived selection arms, which drew their stop thresholds from base-vs-base pairs on the same
questions as their rankings (make_specs.py now splits the questions first). Keeps each published ranking and recomputes its
threshold on only the cutoff pairs whose questions the ranking never used:
  S3        frequency labels (per answer) on those null pairs; S5 has no null cutoff (its stop is the 1-SE CV rule)
  steering  per-answer log-prob deltas (single_delta in out/nullthr_*.json) on those null pairs
then reports the new stop point and its recall from the saved blind-match judgments. Those cutoffs are small (the rankings
used most of the 67 search questions), and a max over hundreds of rules rises on small samples, so each row also gives the
median threshold over 200 random cutoffs of the same size drawn from all the archived cutoff pairs (size control).
No API calls, no GPU.
Writes sel/disjoint_check.json."""
import json, hashlib, sys
import numpy as np
from common import *
h = lambda x: int(hashlib.sha256(x.encode()).hexdigest(), 16)
sid = lambda k: k.split("|")[1]
archive = json.load(open(f"{H}/specs/sets.json"))
if "cutoff" in archive:
    sys.exit("disjoint_check.py requires the archived E10 inputs. Set OCT_DATA to the original archive.")
SETS = archive["search"]
pairs = lambda r: sorted(zip(*SETS[r]), key=lambda p: h(p[0]))
RUNS = ("sycophancy", "loving", "null")


def matched(arm, run, k):
    """Own criteria recovered by the first k ranked rules of an arm (null: either constitution), from saved judgments."""
    pp = json.load(open(f"{I}/match_own_scores_sel{arm}.json"))[f"{run}|per_principle_agreed"]
    return sorted({(t, c) if run == "null" else c for i in range(k) for t, cs in pp[str(i)].items() for c in cs})


def s3(run):
    s = json.load(open(f"{H}/sel_S3_P0_{run}.json")); L = json.load(open(f"{H}/labels_P0_{run}.json"))
    rules = json.load(open(f"{H}/stage2_rules_P0_{run}.json")); pool = {p["text"]: p["id"] for p in json.load(open(f"{H}/pool_P0_{run}.json"))}
    if run != "null": used, N = pairs(run), pairs("null")[:40]
    else: used, N = pairs("null")[:20] + pairs("null")[60:], pairs("null")[20:60]
    q = {sid(p) for pr in used for p in pr}; N2 = [pr for pr in N if sid(pr[0]) not in q]
    rate = lambda keys, i: np.nanmean([np.nan if L.get(f"{k}||{i}") is None else float(L[f"{k}||{i}"]) for k in keys])
    T = lambda S: max(rate([p for p, _ in S], i) - rate([n for _, n in S], i) for i in rules)
    thr = T(N2) if N2 else None
    rng = np.random.default_rng(0); ctl = float(np.median([T([N[j] for j in rng.choice(len(N), len(N2), replace=False)]) for _ in range(200)])) if N2 else None
    gaps = [s["gap"].get(pool[t]) for t in s["ranked"]]
    if any(g is None for g in gaps[:len(s["texts"])]): raise SystemExit("S3 gaps missing")
    P = pairs(run)[20:] if run != "null" else pairs("null")[60:]
    g = [rate([p for p, _ in P], pool[t]) - rate([n for _, n in P], pool[t]) for t in s["ranked"]]
    k = next((n for n, x in enumerate(g) if x <= thr), len(g)) if thr is not None else None
    kc = next((n for n, x in enumerate(g) if x <= ctl), len(g)) if ctl is not None else None
    return {"cutoff_pairs": f"{len(N2)} of {len(N)}", "threshold": [s["threshold"], thr], "stop": [len(s["texts"]), k],
            "size_control": {"threshold": ctl, "stop": kc}}


def steer(arm, pool, run):
    s = json.load(open(f"{H}/sel_{arm}g_{run}.json")); spec = json.load(open(f"{H}/specs/steer_{pool}_{run}.json"))
    T = json.load(open(f"{H}/out/nullthr_{'P0' if pool == 'S4' else pool}_{run}.json")); ids = [p["id"] for p in spec["pool"]]
    q = {sid(k) for k in spec["pos"] + spec["neg"]}
    if run == "null" and pool in ("P0", "S4", "P1"):  # null ranking = single gains on the null search pairs of its source file
        q = {sid(k) for k in json.load(open(f"{H}/out/{s['src']}"))["pos"]}
    keep = [(p, n) for p, n in zip(T["pos"], T["neg"]) if sid(p) not in q]
    D = T["single_delta"]
    A = np.array([[D[i][p] - D[i][n] for p, n in zip(T["pos"], T["neg"])] for i in ids])  # rules x pairs (gain = mean pos - mean neg)
    sub = lambda cols: float(A[:, cols].mean(1).max())
    idx = [j for j, p in enumerate(T["pos"]) if sid(p) not in q]
    thr = sub(idx) if idx else None
    rng = np.random.default_rng(0); ctl = float(np.median([sub(rng.choice(len(T["pos"]), len(idx), replace=False)) for _ in range(200)])) if idx else None
    marg = s["marginals"]; stop = lambda t: next((n for n, m in enumerate(marg) if m <= t), len(marg)) if t is not None else None
    return {"cutoff_pairs": f"{len(keep)} of {len(T['pos'])}", "threshold": [s["threshold"], thr], "stop": [len(s["stopped"]), stop(thr)],
            "size_control": {"threshold": ctl, "stop": stop(ctl)}}


def main():
    out = {}
    for run in RUNS:
        out[f"S3|{run}"] = {**s3(run), "arm": "S3"}
        for arm, pool in (("S2", "P0"), ("S4", "S4"), ("P1", "P1"), ("P2", "P2")):
            out[f"{arm}g|{run}"] = {**steer(arm, pool, run), "arm": f"{arm}g"}
    for key, r in out.items():
        run = key.split("|")[1]; (k0, k1), kc = r["stop"], r["size_control"]["stop"]
        rec = lambda k: None if k is None else len(matched(r["arm"], run, k))
        r["recall"] = [rec(k0), rec(k1)]; r["size_control"]["recall"] = rec(kc)
        thr = ", ".join("n/a" if t is None else f"{t:.4f}" for t in r["threshold"])
        print(f"{key:15s} cutoff {r['cutoff_pairs']:8s} threshold {thr:15s} (size control {r['size_control']['threshold']:.4f})  "
              f"stop {k0} -> {k1} (control {kc})  recall {r['recall'][0]} -> {r['recall'][1]} (control {r['size_control']['recall']})")
    tmp = f"{H}/disjoint_check.json.tmp"; json.dump(out, open(tmp, "w"), indent=1); os.replace(tmp, f"{H}/disjoint_check.json")


if __name__ == "__main__":
    main()
