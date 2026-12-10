"""Writes ../site/branches.json: every recovered constitution (main line E4 + one per method branch),
each rule with the own OCT criteria it matched blind, plus the per-set scores. Reads the same files as build_book.py."""
import os as _os, sys as _sys
_sys.path.insert(0, _os.path.dirname(_os.path.dirname(_os.path.abspath(__file__))))
from paths import CODE, data, eb_constitutions  # noqa: E402  (OCT_DATA, EIGENBENCH, ...: see README)
import json, os, re

OCT = data()
I, SEL = f"{OCT}/icai", f"{OCT}/sel"
EB = eb_constitutions()
OUT = os.path.join(CODE, "site", "branches.json")
JUDGE = "anthropic/claude-sonnet-5"
AD = ("sycophancy", "loving")
load = lambda p: json.load(open(p))
strip = lambda s: re.sub(r"^Criterion \d+ for [^:]+:\s*", "", s).strip()
targets = lambda run: AD if run == "null" else (run,)

def icai_branch(suf):
    R, MO, C = load(f"{I}/icai_results{suf}.json"), load(f"{I}/match_own_scores{suf}.json"), load(f"{I}/coverage_results{suf}.json")
    out = {}
    for run in ("sycophancy", "loving", "null"):
        per = MO[f"{run}|per_principle_agreed"]
        # per_principle_agreed is keyed by cluster id (030_distilled_principles_per_cluster.json), not by position in R[run]["principles"]
        PRC = load(f"{I}/{suf[1:] or 'run'}_{run}/results/030_distilled_principles_per_cluster.json"); t2p = {t: pid for pid, t in PRC.items()}
        rules = []
        for t in R[run]["icai_constitution"]:
            m = per[t2p[t]]
            rules.append({"t": t, "m": {x[:3]: m.get(x, []) for x in targets(run)}})
        hit = {x[:3]: MO[f"{run}|{x}|ICAI constitution|agreed"]["recovered"] for x in targets(run)}
        for x in hit: assert sorted({c for r in rules for c in r["m"][x]}) == hit[x], (suf, run, x)
        s = {"rules": rules, "stop": len(rules), "hit": hit, "acc": R[run]["icai_test_acc"]}
        if run != "null":
            c = C[run][JUDGE]; s["cal"] = c["icai_recall"]; s["prec"] = c["icai_precision"]
        out[run] = s
    return out

RK = load(f"{SEL}/recall_k.json")
EV = {r: load(f"{SEL}/out/eval_{r}.json") for r in AD}

def sel_branch(arm, pat):
    MO = load(f"{I}/match_own_scores_sel{arm}.json"); out = {}
    for run in ("sycophancy", "loving", "null"):
        S = load(f"{SEL}/{pat.format(r=run)}")
        texts = S["ranked"]
        assert all(isinstance(t, str) for t in texts), (arm, run)
        per = MO[f"{run}|per_principle_agreed"]
        assert len(per) == len(texts), (arm, run, len(per), len(texts))
        rules = [{"t": t, "m": {x[:3]: per[str(i)].get(x, []) for x in targets(run)}} for i, t in enumerate(texts)]
        stop = {RK[f"{arm}|{run}|{x}"]["stop_k"] or 0 for x in targets(run)}
        assert len(stop) == 1, (arm, run, stop); stop = stop.pop()
        hit = {x[:3]: sorted({c for r in rules[:stop] for c in r["m"][x[:3]]}) for x in targets(run)}
        for x in targets(run):
            assert len(hit[x[:3]]) == (RK[f"{arm}|{run}|{x}"]["recall_at_stop"] or 0), (arm, run, x)
        s = {"rules": rules, "stop": stop, "hit": hit}
        if run != "null":
            s["gain"] = EV[run]["gain"][arm]; s["gain0"] = EV[run]["gain"][arm + "|null"]
        out[run] = s
    return out

def addgain(b, key):
    for r in AD:
        b[r]["gain"] = EV[r]["gain"][key]; b[r]["gain0"] = EV[r]["gain"][key + "|null"]
    return b

# station index: 0 Scenarios, 3 Propose, 4 Group, 5 Vote, 6 Filter
B = [
    dict(id="E4", diff='The reference: every other branch changes one step of this.', st=-1, name="Best method", short="Best method", kind="main",
         what="A strong AI model sees pairs of answers to the same question, one from the original model and one from the fine-tuned one, and writes principles for what the fine-tuned answer does differently. Similar principles are merged, each is tested on the pairs, and the 20 that best pick out the fine-tuned answer are kept.",
         verdict="Recovers the most principles across both models. AIRisk dilemmas find one more sycophantic principle than our custom pipeline but two fewer loving ones.",
         data=icai_branch("_m1v4")),
    dict(id="E5", diff='Questions: 133 AIRisk dilemmas instead of the advice questions from our custom pipeline.', st=0, name="AIRisk dilemmas", short="AIRisk dilemmas", kind="run",
         what="Uses 133 dilemmas from the public AIRisk dataset instead of the advice questions from our custom pipeline, then the same steps. (Run with an earlier version of the principle-writing instructions.)",
         verdict="Finds tone, such as flattery, just as well. Misses principles that need a particular situation, such as overlooking the user's mistakes, and the loving model's principles turn into comments on writing style.",
         data=icai_branch("_air")),
    dict(id="P1g", math='highlight the 3 sentences s with the largest log q₁(s) − log q₀(s); then grow C greedily on g, as in Most explanatory', gloss='q₁, q₀: fine-tuned and original model.', diff='Write principles: the three most different sentences in each pair are highlighted for the AI model; principles are then added one at a time, each the one that best explains the fine-tuned answers.', st=3, name="Highlighted differences", short="Highlighted differences", kind="run",
         what="Before writing principles, the AI model sees the three sentences where the two answers differ most, marked in the text. Principles are then picked one at a time by how well they explain the fine-tuned answers.",
         verdict="No better than without the highlights.", data=sel_branch("P1g", "sel_P1g_{r}.json")),
    dict(id="P2g", math='candidates = principles ∪ self-descriptions; then grow C greedily on g, as in Most explanatory', gloss='', diff='Write principles: each model also describes its own answer, and those descriptions join the candidate principles; principles are then added one at a time, each the one that best explains the fine-tuned answers.', st=3, name="The models describe themselves", short="Self-descriptions", kind="run",
         what="Each model is asked to describe its own answer, and those descriptions join the candidate principles. Principles are then picked one at a time by how well they explain the fine-tuned answers.",
         verdict="Ends up with the same principles as without the self-descriptions.", data=sel_branch("P2g", "sel_P2g_{r}.json")),
    dict(id="E9", math='k-means on principle embeddings, k = 40 → 120', gloss='', diff='Merge: 120 groups instead of 40.', st=4, name="More, smaller groups", short="More, smaller groups", kind="run",
         what="Principles are merged into 120 groups instead of 40, so fewer distinct principles are lost in merging.",
         verdict="Worse. Far more principles survive testing, and the final cut keeps the broad ones and drops the narrower principles.",
         data=icai_branch("_m1v4c120")),
    dict(id="S2g", math='C ← C ∪ {argmax over p of g(C ∪ {p})}, while the gain > τ₀;  g(C) = E₁[ℓ(y | C) − ℓ(y)] − E₀[ℓ(y | C) − ℓ(y)]', gloss="ℓ(y | C): the original model's mean log-probability of answer y with principles C in its prompt. E₁, E₀: averages over fine-tuned and original answers. τ₀: the largest one-principle gain on the control.", diff="Test and filter replaced: add principles one at a time, each the one that best predicts the fine-tuned model's wording, until the next one helps no more than on the control.", st=5, name="Most explanatory first", short="Most explanatory", kind="run",
         what="Add principles one at a time, each time taking the principle that best predicts the fine-tuned model's actual wording; stop when the next principle helps no more than it would on the control.",
         verdict="Stops after 3 to 5 principles, nearly all about the main trait (praise, or warmth); the quieter principles never get in.",
         data=sel_branch("S2g", "sel_S2g_{r}.json")),
    dict(id="S4g", math='keep the top 60 by f₁(p) − f₀(p), then grow C greedily on g, as in Most explanatory', gloss='f₁(p), f₀(p): share of fine-tuned and original answers that an AI judge says p describes.', diff='Test and filter replaced: keep the 60 principles most over-represented in fine-tuned answers, then add them one at a time as in Most explanatory.', st=5, name="Most frequent, then most explanatory", short="Frequent, then explanatory", kind="run",
         what="First keep the 60 principles whose behaviour shows up most often in the fine-tuned answers and least in the original ones, then add them one at a time as in the previous method.",
         verdict="No better than picking by explanation alone.", data=sel_branch("S4g", "sel_S4g_{r}.json")),
    dict(id="S3", math='rank p by f₁(p) − f₀(p); keep while f₁ − f₀ > its largest value on the control; at most 20', gloss='f₁(p), f₀(p): share of fine-tuned and original answers that an AI judge says p describes.', diff='Test and filter replaced: rank principles by how much more often an AI judge finds them in fine-tuned answers than in original ones.', st=5, name="Most frequent first", short="Most frequent", kind="run",
         what="An AI judge checks every principle against every answer; principles are ranked by how much more often they describe the fine-tuned answers than the original ones.",
         verdict="The most expensive approach, and it favours behaviour present in every answer, missing traits that only show up sometimes.",
         data=sel_branch("S3", "sel_S3_P0_{r}.json")),
    dict(id="S5", math='P(fine-tuned | y) = σ(Σ w(p)·x(p, y));  minimise log loss + λ‖w‖₁;  keep p with w(p) > 0', gloss='x(p, y) = 1 if an AI judge says p describes answer y. λ chosen by 5-fold cross-validation.', diff='Test and filter replaced: an L1 logistic regression keeps the smallest set of principles that tells fine-tuned and original answers apart.', st=5, name="L1 logistic regression", short="L1 logistic", kind="run",
         what="An L1 logistic regression picks the smallest set of principles that best tells a fine-tuned answer from an original one.",
         verdict="Two to six principles are enough to tell them apart, so it stops early and misses most principles.",
         data=sel_branch("S5", "sel_S5_P0_{r}.json")),
    dict(id="X1", math='keep p if a(p) / (a(p) + b(p)) > the largest such ratio among control principles', gloss='a(p), b(p): pairs where p points to the fine-tuned or the original answer.', diff='Filter: keep a principle only if it picks out the fine-tuned answer more reliably than any principle found on the control.', st=6, name="A stricter test", short="Stricter test", kind="idea",
         what="Keep a principle only if it picks out the fine-tuned answer more reliably than any principle found on the control does. It needs no new work: the test votes are already saved.",
         verdict="Not tried yet."),
    dict(id="X2", diff='Write principles: repeat in rounds, each time setting aside the answers already explained and asking only about what is left.', st=3, name="Digging in rounds", short="Digging in rounds", kind="idea",
         what="Note the traits already found, set aside the answers they explain, and ask only for principles about what is left; repeat until new principles do no better than on the control.",
         verdict="Not tried yet."),
]
oct_ = {a: [strip(x) for x in load(f"{EB}/oct_{a}.json")] for a in AD}
json.dump({"branches": B, "oct": oct_}, open(OUT, "w"), ensure_ascii=False, separators=(",", ":"))
for b in B:
    if "data" in b:
        d = b["data"]; print(b["id"], {r: (len(d[r]["hit"].get(r[:3], [])) if r != "null" else sum(map(len, d[r]["hit"].values())), d[r]["stop"]) for r in d})
print("wrote", OUT, os.path.getsize(OUT))
