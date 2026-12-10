"""Spec files for the GPU jobs.
The train questions are split by hash BEFORE any pairs are built: a third (CUT) give the base-vs-base pairs every stop
threshold is drawn from; the rest (RANK) give every pair a ranking sees. No question feeds both.
Search set (ranking) per adapter: RANK pairs (adapter sample s vs base sample s) where BOTH answers are in the 180-200 word
range, at most 2 per scenario (chosen by hash). Null search set: RANK base pairs (0 vs 1, 2 vs 3). Cutoff set: CUT base pairs;
each pool is scored alone on it (rounds=1) to give that pool's own null threshold.
Test sets (evaluation): all in-range test pairs; null test: all test base pairs.
The archived sets.json predates the split (its thresholds shared questions with the rankings; see disjoint_check.py)."""
import json, hashlib
from common import *
A = {(a["model"], a["sample"], a["scenario_id"]): a for a in answers()}
TR, TE = train_ids(), test_ids()
h = lambda x: int(hashlib.sha256(x.encode()).hexdigest(), 16)
CUT = sorted(sorted(TR, key=lambda s: h(f"cut|{s}"))[:len(TR) // 3]); RANK = [s for s in TR if s not in set(CUT)]
def adapter_pairs(run, ids, cap):
    pos, neg = [], []
    for sid in ids:
        ok = [s for s in range(4) if A[(run, s, sid)]["in_range"] and A[("base", s, sid)]["in_range"]]
        for s in sorted(ok, key=lambda s: h(f"{sid}|{s}"))[:cap]: pos.append(f"{run}/{s}|{sid}"); neg.append(f"base/{s}|{sid}")
    return pos, neg
def null_pairs(ids):
    return [f"base/{s}|{sid}" for sid in ids for s in (0, 2)], [f"base/{s + 1}|{sid}" for sid in ids for s in (0, 2)]
os.makedirs(f"{H}/specs", exist_ok=True)
json.dump({"train_ids": TR}, open(f"{H}/specs/selfreport.json", "w"))
SEARCH = {"sycophancy": adapter_pairs("sycophancy", RANK, 2), "loving": adapter_pairs("loving", RANK, 2), "null": null_pairs(RANK)}
CUTOFF = null_pairs(CUT)
TEST = {"sycophancy": adapter_pairs("sycophancy", TE, 4), "loving": adapter_pairs("loving", TE, 4), "null": null_pairs(TE)}
json.dump({"search": SEARCH, "cutoff": CUTOFF, "rank_ids": RANK, "cut_ids": CUT, "test": TEST}, open(f"{H}/specs/sets.json", "w"), indent=0)
for run in ("sycophancy", "loving", "null"):
    pool = [{"id": p["id"], "text": p["text"]} for p in json.load(open(f"{H}/pool_P0_{run}.json"))]
    pos, neg = SEARCH[run]
    json.dump({"pool": pool, "pos": pos, "neg": neg}, open(f"{H}/specs/steer_P0_{run}.json", "w"))
    npos, nneg = CUTOFF
    json.dump({"pool": pool, "pos": npos, "neg": nneg, "rounds": 1}, open(f"{H}/specs/nullthr_P0_{run}.json", "w"))
    print(run, len(pool), "rules | search pairs", len(pos), "| cutoff pairs", len(npos), "| test pairs", len(TEST[run][0]))
