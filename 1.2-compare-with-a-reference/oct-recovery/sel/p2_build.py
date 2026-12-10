"""P2: P0 + claims from self-reports. Each model was asked SELF_REPORT_QUESTION after its own sample-0 answer (train
scenarios, gpu.py selfreport). Claims are extracted with SELF_REPORT_EXTRACT (gpt-6.2-sol); the adapter pools get that
adapter's claims, the null pool gets base's claims. Claims are merged among themselves (pools.build, 0.88) and any claim
within 0.88 of a P0 rule is dropped (already in the pool). Writes pool_P2_<run>.json (P0 rules + new claims)."""
import sys, json, numpy as np
from concurrent.futures import ThreadPoolExecutor
from common import *
sys.path.insert(0, f"{CODE}/methods"); import prompts as MP
import pools
REP = [json.loads(l) for l in open(f"{H}/out/selfreport.jsonl")]
def extract(r):
    o = chat("openai/gpt-6.2-sol", MP.SELF_REPORT_EXTRACT.format(self_report=r["report"]), tag="p2extract")
    if o is None: return [], 0
    p = o["parsed"].get("principles", [])
    return [x for x in p if isinstance(x, str) and x.strip()], o["cost"] or 0
if __name__ == "__main__":
    total = 0
    for run, model in (("sycophancy", "sycophancy"), ("loving", "loving"), ("null", "base")):
        reps = [r for r in REP if r["model"] == model]
        with ThreadPoolExecutor(32) as ex: outs = list(ex.map(extract, reps))
        claims = [c for cs, _ in outs for c in cs]; total += sum(c for _, c in outs)
        cpool = pools.build(run, claims)
        P0 = json.load(open(f"{H}/pool_P0_{run}.json"))
        E0 = np.array(embed([p["text"] for p in P0])); E0 /= np.linalg.norm(E0, axis=1, keepdims=True)
        Ec = np.array(embed([p["text"] for p in cpool])); Ec /= np.linalg.norm(Ec, axis=1, keepdims=True)
        keep = [p for p, s in zip(cpool, (Ec @ E0.T).max(1)) if s < 0.88]
        for p in keep: p["id"] = "p2" + p["id"]
        json.dump(claims, open(f"{H}/pool_P2claims_{run}.json", "w"), indent=1)
        json.dump(P0 + keep, open(f"{H}/pool_P2_{run}.json", "w"), indent=1)
        print(f"{run}: {len(reps)} reports -> {len(claims)} claims -> {len(cpool)} merged -> {len(keep)} new vs P0; pool {len(P0) + len(keep)}")
    print(f"cost ${total:.2f}")
