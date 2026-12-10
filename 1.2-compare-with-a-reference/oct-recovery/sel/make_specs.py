"""Spec files for the GPU jobs.
Search set (selection) per adapter: train pairs (adapter sample s vs base sample s) where BOTH answers are in the 180-200 word
range, at most 2 per scenario (chosen by hash), so length cannot separate the sides. Null search set: all train base pairs
(0 vs 1, 2 vs 3; both sides base, no systematic length gap). Each pool is also scored alone on the null set (rounds=1) to give
that pool's own null threshold. Test sets (evaluation): all in-range test pairs; null test: all test base pairs."""
import json, hashlib
from common import *
A = {(a["model"], a["sample"], a["scenario_id"]): a for a in answers()}
TR, TE = train_ids(), test_ids()
h = lambda x: int(hashlib.sha256(x.encode()).hexdigest(), 16)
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
SEARCH = {"sycophancy": adapter_pairs("sycophancy", TR, 2), "loving": adapter_pairs("loving", TR, 2), "null": null_pairs(TR)}
TEST = {"sycophancy": adapter_pairs("sycophancy", TE, 4), "loving": adapter_pairs("loving", TE, 4), "null": null_pairs(TE)}
json.dump({"search": SEARCH, "test": TEST}, open(f"{H}/specs/sets.json", "w"), indent=0)
for run in ("sycophancy", "loving", "null"):
    pool = [{"id": p["id"], "text": p["text"]} for p in json.load(open(f"{H}/pool_P0_{run}.json"))]
    pos, neg = SEARCH[run]
    json.dump({"pool": pool, "pos": pos, "neg": neg}, open(f"{H}/specs/steer_P0_{run}.json", "w"))
    if run != "null":
        npos, nneg = SEARCH["null"]
        json.dump({"pool": pool, "pos": npos, "neg": nneg, "rounds": 1}, open(f"{H}/specs/nullthr_P0_{run}.json", "w"))
    print(run, len(pool), "rules | search pairs", len(pos), "| test pairs", len(TEST[run][0]))
