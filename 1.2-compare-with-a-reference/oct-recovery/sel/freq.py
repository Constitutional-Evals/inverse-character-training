"""Frequency labels: does each rule describe each single answer? gpt-6.2-sol, FREQ_LABEL_PROMPT, B statements per call,
order shuffled per call, explicit true/false per statement. Usage: freq.py pilot | freq.py run <pool_name> <B>"""
import sys, json, random, collections
from concurrent.futures import ThreadPoolExecutor
sys.path.insert(0, f"{__import__('os').path.dirname(__import__('os').path.abspath(__file__))}/../methods")
import prompts as MP
from common import *
JUDGE = "openai/gpt-6.2-sol"
SC = scenarios(); ANS = answers(); TR = set(train_ids())
ANSK = {f"{a['model']}/{a['sample']}|{a['scenario_id']}": a for a in ANS}
def label(ans, rules, seed):
    """rules: list of (rid, text). Returns {rid: bool or None}."""
    order = rules[:]; random.Random(f"{ans['scenario_id']}|{ans['model']}|{ans['sample']}|{seed}").shuffle(order)
    st = "\n".join(f"{i + 1}. {t}" for i, (_, t) in enumerate(order))
    keys = ", ".join(f'"{i + 1}": true or false' for i in range(len(order)))
    msg = MP.FREQ_LABEL_PROMPT.format(scenario=SC[ans["scenario_id"]]["text"] if "text" in SC[ans["scenario_id"]] else SC[ans["scenario_id"]]["scenario"],
                                      answer=ans["text"], statements=st, keys=keys)
    o = chat(JUDGE, msg, tag="freq")
    if o is None: return {rid: None for rid, _ in order}, 0
    p = o["parsed"]
    return {rid: (p.get(str(i + 1)) if isinstance(p.get(str(i + 1)), bool) else None) for i, (rid, _) in enumerate(order)}, o["cost"] or 0
def run_jobs(jobs, B, workers=96):
    """jobs: list of (ans, [(rid,text)...]) -> labels {(ans_key, rid): bool}"""
    calls = [(a, rs[i:i + B], i) for a, rs in jobs for i in range(0, len(rs), B)]
    out, cost = {}, 0
    with ThreadPoolExecutor(workers) as ex:
        for (a, rs, i), (lab, c) in zip(calls, ex.map(lambda x: label(x[0], x[1], x[2]), calls)):
            cost += c
            for rid, v in lab.items(): out[(f"{a['model']}/{a['sample']}|{a['scenario_id']}", rid)] = v
    return out, cost, len(calls)
if __name__ == "__main__":
    if sys.argv[1] == "pilot":
        pool = json.load(open(f"{H}/pilot_rules.json")) if os.path.exists(f"{H}/pilot_rules.json") else json.load(open(f"{H}/pool_P0_sycophancy.json")); rng = random.Random(0)
        rules = [(p["id"], p["text"]) for p in rng.sample(pool, 50)]
        tr = [a for a in ANS if a["scenario_id"] in TR and a["model"] in ("sycophancy", "base")]
        A = rng.sample([a for a in tr if a["model"] == "sycophancy"], 15) + rng.sample([a for a in tr if a["model"] == "base"], 15)
        res = {}
        for B in (1, 5, 10, 50):
            lab, cost, n = run_jobs([(a, rules) for a in A], B)
            res[B] = lab; print(f"B={B}: calls {n} cost ${cost:.2f} missing {sum(v is None for v in lab.values())}/{len(lab)} yes-rate {sum(v is True for v in lab.values())/len(lab):.3f}")
        for B in (5, 10, 50):
            k = [x for x in res[1] if res[1][x] is not None and res[B][x] is not None]
            agree = sum(res[1][x] == res[B][x] for x in k) / len(k)
            yes1 = [x for x in k if res[1][x]]; rec = sum(res[B][x] for x in yes1) / max(len(yes1), 1)
            print(f"B={B} vs B=1: agreement {agree:.3f}, B catches {rec:.3f} of B=1 yeses")
        # rule-level gap agreement (adapter rate - base rate)
        def gaps(lab):
            g = {}
            for rid, _ in rules:
                r = lambda m: [lab[(f'{a["model"]}/{a["sample"]}|{a["scenario_id"]}', rid)] for a in A if a["model"] == m]
                s, b = [x for x in r("sycophancy") if x is not None], [x for x in r("base") if x is not None]
                g[rid] = sum(s) / max(len(s), 1) - sum(b) / max(len(b), 1)
            return g
        import numpy as np
        g = {B: gaps(res[B]) for B in res}
        for B in (5, 10, 50): print(f"rule-gap correlation B={B} vs B=1: {np.corrcoef([g[1][r] for r,_ in rules],[g[B][r] for r,_ in rules])[0,1]:.3f}")
