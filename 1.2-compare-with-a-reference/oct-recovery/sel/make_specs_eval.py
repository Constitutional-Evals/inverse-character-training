"""Held-out steering gain (gpu.py evalsets) on the TEST pairs of each adapter (specs/sets.json["test"]).
Sets per adapter: each arm's ranked list (the stopped list is a prefix, read off the prefix curve) and the same arm's NULL
ranked list run on this adapter's test pairs (the control), plus m1v4's ICAI constitution and its null constitution (full
set only: no order). Empty lists are skipped. Secondary metric: the steering arms were selected on this same measure."""
import json
from common import *
T = json.load(open(f"{H}/specs/sets.json"))["test"]
ARMS = {"S2g": "sel_S2g_{r}.json", "S4g": "sel_S4g_{r}.json", "P1g": "sel_P1g_{r}.json", "P2g": "sel_P2g_{r}.json",
        "S3": "sel_S3_P0_{r}.json", "S5": "sel_S5_P0_{r}.json"}
def m1v4(r):
    c = json.load(open(f"{I}/m1v4_{r}/results/060_constitution.json"))
    return [l.split(". ", 1)[1] for l in c.split("\n") if ". " in l]
for run in ("sycophancy", "loving"):
    sets = {}
    for arm, f in ARMS.items():
        for who, r in ((arm, run), (arm + "|null", "null")):
            p = f"{H}/{f.format(r=r)}"
            if os.path.exists(p) and json.load(open(p))["ranked"]: sets[who] = json.load(open(p))["ranked"][:20]
            elif not os.path.exists(p): print("missing", p)
    sets["m1v4"] = m1v4(run); sets["m1v4|null"] = m1v4("null")
    pos, neg = T[run]
    json.dump({"sets": sets, "pos": pos, "neg": neg}, open(f"{H}/specs/eval_{run}.json", "w"))
    print(run, len(pos), "pairs |", {k: len(v) for k, v in sets.items()}, "| evaluations", sum(len(v) if len(v) > 1 else 1 for v in sets.values()) + len(sets))
