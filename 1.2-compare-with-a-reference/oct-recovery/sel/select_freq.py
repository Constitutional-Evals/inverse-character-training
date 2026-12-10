"""S3 (frequency gap, greedy with redundancy skip) and S5 (L1 logistic regression) from the culled labels.
gap(rule) = share of adapter answers it describes - share of base answers (search set, length-matched pairs).
Gaps use only pairs not used for culling. Null threshold (per pool) = the largest gap any of the same rules shows on 40
base-vs-base pairs from the cutoff questions, which no ranking pair comes from (make_specs.py splits the questions first;
null pool: culled on null[:20], gaps on null[20:]).
S3: rules in decreasing gap; skip a rule that says the same as one already chosen (gemini-embedding-2 cosine >= SIM; label
    correlation is useless here because every distinguishing rule tracks the adapter/base split); stop at the threshold; cap 20.
S5: L1 logistic regression, adapter (1) vs base (0) answer, on the same rules (liblinear, random_state 0, tol 1e-6).
    ranked = order in which rules first get a positive coefficient along the L1 path (C from 1e-3 to 1e2), ties by final
    coefficient, with the same SIM dedupe as S3, cap 20 (identical for the null). stop = the ranked rules that are positive at
    the C chosen by the 1-SE rule on 5-fold CV log loss grouped by scenario.
Writes sel_S3_<pool>.json and sel_S5_<pool>.json."""
import sys, json, hashlib, numpy as np
from common import *
from sklearn.linear_model import LogisticRegression
from sklearn.model_selection import GroupKFold
_S = json.load(open(f"{H}/specs/sets.json"))
if "cutoff" not in _S: sys.exit("specs/sets.json predates the ranking/cutoff question split: rerun make_specs.py")
SETS, CUTOFF = _S["search"], _S["cutoff"]
SIM, CAP, NNULL = float(os.environ.get("SIM", 0.80)), 20, 40
h = lambda x: int(hashlib.sha256(x.encode()).hexdigest(), 16)
def pairs(run): pos, neg = SETS[run]; return sorted(zip(pos, neg), key=lambda p: h(p[0]))
def cutoff_pairs(): pos, neg = CUTOFF; return sorted(zip(pos, neg), key=lambda p: h(p[0]))
def vec(L, keys, rid): return np.array([np.nan if L.get(f"{k}||{rid}") is None else float(L[f"{k}||{rid}"]) for k in keys])
def run(pool_name):
    r = pool_name.split("_", 1)[1]
    L = json.load(open(f"{H}/labels_{pool_name}.json")); pool = {p["id"]: p["text"] for p in json.load(open(f"{H}/pool_{pool_name}.json"))}
    rules = json.load(open(f"{H}/stage2_rules_{pool_name}.json"))
    # gaps on answers NOT used for culling (stage-1 used the first 20 pairs) -> no winner's-curse bias
    # null threshold: the same rules on base-vs-base pairs from the cutoff questions, disjoint from every ranking question
    P = pairs(r)[20:]; N = cutoff_pairs()[:NNULL]
    pos = [p for p, _ in P]; neg = [q for _, q in P]
    gap = {i: np.nanmean(vec(L, pos, i)) - np.nanmean(vec(L, neg, i)) for i in rules}
    ngap = {i: np.nanmean(vec(L, [p for p, _ in N], i)) - np.nanmean(vec(L, [q for _, q in N], i)) for i in rules}
    thr = max(ngap.values())
    raw = json.load(open(f"{I}/m1v4_{r}/results/011_principles_list.json")) if pool_name.startswith("P0") else None
    EMB = {}
    texts = [pool[i] for i in rules]; E = np.array(embed(texts)); E /= np.linalg.norm(E, axis=1, keepdims=True)
    EMB = dict(zip(rules, E))
    keys = pos + neg; X = np.nan_to_num(np.stack([vec(L, keys, i) for i in rules], 1), nan=0.0)
    # S3
    order = sorted(rules, key=gap.get, reverse=True); chosen = []
    for i in order:
        if gap[i] <= thr or len(chosen) >= CAP: break
        if any(float(EMB[i] @ EMB[j]) >= SIM for j in chosen): continue
        chosen.append(i)
    ranked = []  # same ordering without the threshold (for recall@k, incl. the null)
    for i in order:
        if len(ranked) >= CAP: break
        if any(float(EMB[i] @ EMB[j]) >= SIM for j in ranked): continue
        ranked.append(i)
    s3 = {"ranked": [pool[i] for i in ranked], "order": chosen, "texts": [pool[i] for i in chosen], "gap": {i: gap[i] for i in chosen}, "threshold": thr,
          "n_rules": len(rules), "n_pairs": len(P)}
    # S5
    y = np.array([1] * len(pos) + [0] * len(neg)); groups = [k.split("|")[1] for k in keys]
    cvs = []
    for C in (0.01, 0.03, 0.1, 0.3, 1.0, 3.0, 10.0, 30.0, 100.0):
        ll = []
        for tr, te in GroupKFold(5).split(X, y, groups):
            m = LogisticRegression(penalty="l1", C=C, solver="liblinear", random_state=0, tol=1e-6).fit(X[tr], y[tr])
            p = np.clip(m.predict_proba(X[te])[:, 1], 1e-6, 1 - 1e-6); ll.append(-np.mean(y[te] * np.log(p) + (1 - y[te]) * np.log(1 - p)))
        cvs.append((C, np.mean(ll), np.std(ll) / np.sqrt(len(ll))))
    b = min(cvs, key=lambda x: x[1]); best = next((C, m) for C, m, se in cvs if m <= b[1] + b[2])
    fit = lambda C: dict(zip(rules, LogisticRegression(penalty="l1", C=C, solver="liblinear", random_state=0, tol=1e-6).fit(X, y).coef_[0]))
    path = np.logspace(-3, 2, 26); entry, last = {}, None
    for k, C in enumerate(path):
        last = fit(C)
        for i in rules:
            if last[i] > 0 and i not in entry: entry[i] = k
    cand = sorted(entry, key=lambda i: (entry[i], -last[i])); ranked5 = []
    for i in cand:
        if len(ranked5) >= CAP: break
        if any(float(EMB[i] @ EMB[j]) >= SIM for j in ranked5): continue
        ranked5.append(i)
    coef = fit(best[0]); pos_r = [i for i in ranked5 if coef[i] > 0]
    s5 = {"ranked": [pool[i] for i in ranked5], "order": pos_r, "texts": [pool[i] for i in pos_r], "entry": {i: float(path[entry[i]]) for i in ranked5},
          "coef": {i: float(coef[i]) for i in pos_r}, "C": best[0], "cv_logloss": best[1], "cv": cvs}
    sfx = "" if SIM == 0.80 else f"_sim{int(SIM * 100)}"
    json.dump(s3, open(f"{H}/sel_S3{sfx}_{pool_name}.json", "w"), indent=1); json.dump(s5, open(f"{H}/sel_S5{sfx}_{pool_name}.json", "w"), indent=1)
    print(f"{pool_name}: threshold {thr:.3f} | S3 {len(chosen)} rules (top gap {max(gap.values()):.2f}) | S5 ranked {len(ranked5)}, stop {len(pos_r)}, C={best[0]}, cv logloss {best[1]:.3f}")
if __name__ == "__main__":
    for p in sys.argv[1:]: run(p)
