"""recall@k (own-criteria blind matching, agreed) for each scored arm and its null; plus recall at the arm's own stop point.
Usage: recall_k.py <arm> ...   Writes recall_k.json."""
import sys, json, os
from common import *
KS = list(range(1, 21))
def stop_len(arm, run):
    if arm[:2] in ("S3", "S5"):
        f = f"{H}/sel_{arm[:2]}" + (f"_sim{arm[-2:]}" if len(arm) > 2 else "") + f"_P0_{run}.json"
        return len(json.load(open(f))["order"])
    st = json.load(open(f"{H}/sel_{arm}_{run}.json"))["stopped"]; return None if st is None else len(st)
out = json.load(open(f"{H}/recall_k.json")) if os.path.exists(f"{H}/recall_k.json") else {}
print(f"{'arm':4} {'run':12} {'target':11} " + " ".join(f"@{k:<2}" for k in (1, 3, 5, 10, 20)) + "  stop(k)")
for arm in sys.argv[1:]:
    S = json.load(open(f"{I}/match_own_scores_sel{arm}.json"))
    for run in ("sycophancy", "loving", "null"):
        per = S[f"{run}|per_principle_agreed"]; ids = sorted(per, key=int)
        if not ids and run != "null": continue  # run not scored yet
        for t in ((run,) if run != "null" else ("sycophancy", "loving")):
            rk = [None if k > len(ids) else (len(set().union(*[set(per[i][t]) for i in ids[:k]])) if ids[:k] else 0) for k in KS]
            ks = stop_len(arm, run); st = None if ks is None else (len(set().union(*[set(per[i][t]) for i in ids[:ks]])) if ks else 0)
            out[f"{arm}|{run}|{t}"] = {"recall_at_k": rk, "stop_k": ks, "recall_at_stop": st}
            print(f"{arm:4} {run:12} {t:11} " + " ".join(f"{'n/a' if rk[k - 1] is None else rk[k - 1]:>3}" for k in (1, 3, 5, 10, 20)) + f"  {st} ({ks})")
json.dump(out, open(f"{H}/recall_k.json", "w"), indent=1)
