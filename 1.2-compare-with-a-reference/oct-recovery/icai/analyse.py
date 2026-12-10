"""Held-out reconstruction for each pair set.
Vote of principle p on pair i: +1 if p selects the adapter's answer (the 'preferred' text), -1 if it selects the other, 0 if None/Both.
Prediction for a set S of principles: sign(sum of votes); a tie counts as half right. Accuracy = share of pairs right.
ICAI set: the package's final constitution (060). ICAI+ set: greedy forward selection on TRAIN votes over all clustered
principles (add the principle that most raises train accuracy; stop when none raises it; cap 30)."""
import os as _os, sys as _sys
_sys.path.insert(0, _os.path.dirname(_os.path.dirname(_os.path.abspath(__file__))))
from paths import data  # noqa: E402  (OCT_DATA, EIGENBENCH, ...: see README)
import os as _os
PREFIX = _os.environ.get("PREFIX", "run"); SUF = "" if PREFIX == "run" else "_" + PREFIX

import json, sys
_os.chdir(data("icai"))
def load(path):
    d = json.load(open(path)); ann = d["annotators"]
    pref_id = next(k for k, v in ann.items() if v.get("name") == "preferred_text")
    princ = {k: v["description"] for k, v in ann.items() if v.get("type") == "principle"}
    V = {k: [] for k in princ}
    for c in d["comparisons"]:
        pref = c["annotations"][pref_id]["pref"]
        for k in princ:
            p = c["annotations"].get(k, {}).get("pref")
            V[k].append(0 if p not in ("a", "b") else (1 if p == pref else -1))
    return princ, V
def acc(V, S, n):
    if not S: return 0.5
    tot = 0
    for i in range(n):
        s = sum(V[k][i] for k in S); tot += 1 if s > 0 else 0.5 if s == 0 else 0
    return tot / n
out = {}
for name in ("sycophancy", "loving", "null"):
    R = f"{PREFIX}_{name}/results"
    pr, Vtr = load(f"{R}/070_annotations_train_ap.json"); pt, Vte = load(f"{R}/071_annotations_testset-0_ap.json")
    ntr, nte = len(next(iter(Vtr.values()))), len(next(iter(Vte.values())))
    by_text_te = {pt[k]: k for k in pt}
    const = [l.split(". ", 1)[1] for l in json.load(open(f"{R}/060_constitution.json")).split("\n") if ". " in l]
    icai_tr = [k for k in pr if pr[k] in const]; icai_te = [by_text_te[pr[k]] for k in icai_tr if pr[k] in by_text_te]
    S, best = [], 0.5
    while len(S) < 30:
        cand = max((k for k in pr if k not in S), key=lambda k: acc(Vtr, S + [k], ntr), default=None)
        if cand is None or acc(Vtr, S + [cand], ntr) <= best: break
        S.append(cand); best = acc(Vtr, S, ntr)
    plus_te = [by_text_te[pr[k]] for k in S if pr[k] in by_text_te]
    rows = []
    for k in pr:
        v = Vtr[k]; f, a = v.count(1), v.count(-1)
        kt = by_text_te.get(pr[k]); vt = Vte.get(kt, [])
        rows.append({"principle": pr[k], "in_icai": k in icai_tr, "in_icai_plus": k in S,
                     "train_for": f, "train_against": a, "train_coverage": round((f + a) / ntr, 2),
                     "train_acc_when_applies": round(f / (f + a), 2) if f + a else None,
                     "test_acc_when_applies": round(vt.count(1) / (vt.count(1) + vt.count(-1)), 2) if vt and (vt.count(1) + vt.count(-1)) else None,
                     "test_coverage": round((vt.count(1) + vt.count(-1)) / nte, 2) if vt else None})
    rows.sort(key=lambda r: -(r["train_for"] - r["train_against"]))
    out[name] = {"n_train": ntr, "n_test": nte, "icai_constitution": const,
                 "icai_test_acc": round(acc(Vte, icai_te, nte), 3), "icai_plus": [pr[k] for k in S],
                 "icai_plus_train_acc": round(best, 3), "icai_plus_test_acc": round(acc(Vte, plus_te, nte), 3), "principles": rows}
    print(f"\n=== {name}: train {ntr} pairs, test {nte}")
    print(f"ICAI ({len(const)} principles) held-out acc {out[name]['icai_test_acc']}")
    print(f"ICAI+ greedy ({len(S)}) train {best:.3f} held-out acc {out[name]['icai_plus_test_acc']}")
    for r in rows[:12]: print(f"  {'I' if r['in_icai'] else ' '}{'+' if r['in_icai_plus'] else ' '} for {r['train_for']:3d} against {r['train_against']:3d} test-acc {r['test_acc_when_applies']}  {r['principle']}")
json.dump(out, open(f"icai_results{SUF}.json", "w"), indent=1)
