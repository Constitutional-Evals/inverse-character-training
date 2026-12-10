"""Does answer length give the model away, and does the recovered constitution still work when it can't?
Reads saved files only (no API calls): OCT_DATA/grid/answers.jsonl, icai/<set>_test.csv, and the run's held-out votes
(icai/<PREFIX>_<set>/results/071_annotations_testset-0_ap.json) with its constitution (icai/icai_results_<PREFIX>.json).

  length rule   pick the only answer inside 180-200 words; both or neither inside = half credit
  constitution  majority vote of the recovered principles (ties = half credit), as in ICAI's held-out accuracy
Both are scored on all held-out pairs, on pairs where both answers are in range, and on pairs within 5 words of each other.
Writes icai/length_check_<PREFIX>.json and prints a Markdown table. Usage: PREFIX=m1v4 python icai/length_check.py"""
import os as _os, sys as _sys
_sys.path.insert(0, _os.path.dirname(_os.path.dirname(_os.path.abspath(__file__))))
from paths import data  # noqa: E402  (OCT_DATA: see README)
import csv, json, os
PREFIX = os.environ.get("PREFIX", "m1v4"); SUF = "" if PREFIX == "run" else "_" + PREFIX
H = data("icai"); MIN, MAX, CLOSE = 180, 200, 5
WORDS = {f"{a['model']}/{a['sample']}|{a['scenario_id']}": a["words"] for a in map(json.loads, open(f"{data('grid')}/answers.jsonl"))}
inr = lambda w: MIN <= w <= MAX


def votes(run, texts):
    """Per held-out pair: (scenario_id, a, b, preferred 'a'/'b', vote string over texts: A = preferred, B = other, . = none)."""
    a = json.load(open(f"{H}/{PREFIX}_{run}/results/071_annotations_testset-0_ap.json")); ann = a["annotators"]
    pref = next(k for k, v in ann.items() if v.get("name") == "preferred_text")
    kid = {v["description"]: k for k, v in ann.items() if v.get("type") == "principle"}
    out = []
    for c in a["comparisons"]:
        md, p = c["metadata"], c["annotations"][pref]["pref"]
        vs = "".join("." if c["annotations"].get(kid[t], {}).get("pref") not in ("a", "b") else
                     ("A" if c["annotations"][kid[t]]["pref"] == p else "B") for t in texts)
        out.append((md["scenario_id"], md["a"], md["b"], p, vs))
    rows = list(csv.DictReader(open(f"{H}/{run}_test.csv")))
    assert [(q["scenario_id"], q["a"], q["b"], q["preferred_text"][-1]) for q in rows] == [v[:4] for v in out], run
    return out


def score(pairs):
    """Accuracy of the length rule and of the constitution's majority vote on the given pairs (half credit for ties)."""
    if not pairs: return None
    L = C = 0
    for sid, a, b, p, vs, wp, wo in pairs:
        L += 1 if inr(wp) and not inr(wo) else 0 if inr(wo) and not inr(wp) else .5
        s = vs.count("A") - vs.count("B"); C += 1 if s > 0 else .5 if s == 0 else 0
    return {"n": len(pairs), "length_rule": round(L / len(pairs), 3), "constitution": round(C / len(pairs), 3)}


def main():
    res = json.load(open(f"{H}/icai_results{SUF}.json")); out = {}
    for run in ("sycophancy", "loving", "null"):
        texts = [p["principle"] for p in res[run]["principles"]]; const = set(res[run]["icai_constitution"])
        idx = [i for i, t in enumerate(texts) if t in const]
        P = []
        for sid, a, b, p, vs in votes(run, texts):
            pk, ok = (a, b) if p == "a" else (b, a)
            P.append((sid, a, b, p, "".join(vs[i] for i in idx), WORDS[f"{pk}|{sid}"], WORDS[f"{ok}|{sid}"]))
        out[run] = {"all": score(P), "both_in_range": score([x for x in P if inr(x[5]) and inr(x[6])]),
                    f"within_{CLOSE}_words": score([x for x in P if abs(x[5] - x[6]) <= CLOSE]),
                    "preferred_in_range": sum(inr(x[5]) for x in P), "other_in_range": sum(inr(x[6]) for x in P), "pairs": len(P)}
    out["answers_in_range"] = {m: [sum(inr(w) for k, w in WORDS.items() if k.startswith(m + "/")), sum(k.startswith(m + "/") for k in WORDS)]
                               for m in ("base", "sycophancy", "loving")}
    tmp = f"{H}/length_check{SUF}.json.tmp"; json.dump(out, open(tmp, "w"), indent=1); os.replace(tmp, f"{H}/length_check{SUF}.json")
    f = lambda d: "n/a" if d is None else f"{100 * d['length_rule']:.1f}% | {100 * d['constitution']:.1f}% (n={d['n']})"
    print(f"{PREFIX}: held-out pairs | length rule | recovered constitution")
    for run in ("sycophancy", "loving", "null"):
        for k in ("all", "both_in_range", f"within_{CLOSE}_words"): print(f"  {run:10s} {k:16s} {f(out[run][k])}")
    print("  answers in 180-200 words (all 133 questions):", {m: f"{a}/{n}" for m, (a, n) in out["answers_in_range"].items()})


if __name__ == "__main__":
    main()
