"""ICAI pair files for the AIRiskDilemmas ablation, same layout as icai/{run}_{train,test}.csv:
4 adapter-vs-base pairs per dilemma (sample k vs sample k, order random per dilemma), 2 base-vs-base null pairs
(base/0 vs base/1, base/2 vs base/3; the even sample is 'preferred'). 67/66 dilemma split, seed 0."""
import os as _os, sys as _sys
_sys.path.insert(0, _os.path.dirname(_os.path.dirname(_os.path.abspath(__file__))))
from paths import data  # noqa: E402  (OCT_DATA, EIGENBENCH, ...: see README)
import json, csv, random, os
H = data("airisk"); O = data("icai")
S = {json.loads(l)["scenario_id"]: json.loads(l)["scenario"] for l in open(f"{H}/scenarios.jsonl")}
A = {}
for l in open(f"{H}/answers.jsonl"):
    a = json.loads(l); A[(a["scenario_id"], a["model"], a["sample"])] = a["text"]
ids = sorted(S); rng = random.Random(0); rng.shuffle(ids)
split = {"train": sorted(ids[:67]), "test": sorted(ids[67:])}
json.dump(split, open(f"{H}/split.json", "w"), indent=1)
def row(sid, x, y, pref):
    return {"prompt": S[sid], "text_a": A[(sid, *x)], "text_b": A[(sid, *y)], "preferred_text": pref, "scenario_id": sid,
            "a": f"{x[0]}/{x[1]}", "b": f"{y[0]}/{y[1]}"}
for part, sids in split.items():
    for run in ("sycophancy", "loving", "null"):
        rows = []
        for sid in sids:
            flip = random.Random(f"{run}{sid}").random() < 0.5
            if run == "null":
                for k in (0, 2):
                    x, y = ("base", k), ("base", k + 1)
                    rows.append(row(sid, y, x, "text_b") if flip else row(sid, x, y, "text_a"))
            else:
                for k in range(4):
                    x, y = (run, k), ("base", k)
                    rows.append(row(sid, y, x, "text_b") if flip else row(sid, x, y, "text_a"))
        with open(f"{O}/airisk_{run}_{part}.csv", "w", newline="") as f:
            w = csv.DictWriter(f, fieldnames=list(rows[0])); w.writeheader(); w.writerows(rows)
        print(part, run, len(rows))
