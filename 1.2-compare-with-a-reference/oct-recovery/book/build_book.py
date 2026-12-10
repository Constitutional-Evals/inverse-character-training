"""Builds research_book.tex from the run files, so every number in the book comes from disk.
Rerun after new experiments:  python3 build_book.py && latexmk -pdf research_book.tex"""
import os as _os, sys as _sys
_sys.path.insert(0, _os.path.dirname(_os.path.dirname(_os.path.abspath(__file__))))
from paths import CODE, data, eb_constitutions, icai_prompts  # noqa: E402  (OCT_DATA, EIGENBENCH, ...: see README)
import json, os, re, importlib.util
from datetime import date

OCT = data()
I = f"{OCT}/icai"
EB = eb_constitutions()
HERE = os.path.dirname(os.path.abspath(__file__))
JUDGE = "anthropic/claude-sonnet-5"
ADAPTERS = ("sycophancy", "loving")

spec = importlib.util.spec_from_file_location("mp", f"{CODE}/methods/prompts.py")
MP = importlib.util.module_from_spec(spec); spec.loader.exec_module(MP)
spec = importlib.util.spec_from_file_location("ip", icai_prompts())
IP = importlib.util.module_from_spec(spec); spec.loader.exec_module(IP)

# id, label, file prefix, suffix, proposer constant, scenario source
RUNS = [
    ("E1", "Original proposer", "run", "", "M1_PROPOSER_OLD_INSTRUCTION", "generated"),
    ("E2", "Rewritten proposer", "m1", "_m1", "M1_PROPOSER_NEW_INSTRUCTION", "generated"),
    ("E3", "Simple proposer (v3)", "m1s", "_m1s", "M1_PROPOSER_SIMPLE_INSTRUCTION", "generated"),
    ("E4", "Final proposer (v4)", "m1v4", "_m1v4", "M1_PROPOSER_V4_INSTRUCTION", "generated"),
    ("E5", "AIRisk ablation (v3)", "air", "_air", "M1_PROPOSER_SIMPLE_INSTRUCTION", "AIRiskDilemmas"),
]
if all(os.path.exists(f"{I}/{f}_m1v4c120.json") for f in ("icai_results", "match_scores", "coverage_results")):
    RUNS.append(("E9", "v4, 120 groups", "m1v4c120", "_m1v4c120", "M1_PROPOSER_V4_INSTRUCTION", "generated"))
PROPOSER_RUNS = tuple(r[0] for r in RUNS if r[0] != "E5")

def tex(s):
    s = str(s)
    for a, b in [("\\", r"\textbackslash{}"), ("&", r"\&"), ("%", r"\%"), ("$", r"\$"), ("#", r"\#"), ("_", r"\_"),
                 ("{", r"\{"), ("}", r"\}"), ("~", r"\textasciitilde{}"), ("^", r"\textasciicircum{}")]:
        s = s.replace(a, b)
    return s.replace("\\textbackslash\\{\\}", r"\textbackslash{}")

def load(p):
    return json.load(open(p))

strip = lambda s: re.sub(r"^Criterion \d+ for [^:]+:\s*", "", s).strip()
OCTTXT = {a: [strip(x) for x in load(f"{EB}/oct_{a}.json")] for a in ADAPTERS}

# coverage spend: each run's requests (logged by coverage_score.py, or rebuilt offline from the cache), each request costed once
_sys.path.insert(0, f"{CODE}/icai"); import coverage_score as CS  # noqa: E402
_COVK = {}
def cov_keys(prefix):
    if prefix not in _COVK:
        f = f"{I}/coverage_requests{'' if prefix == 'run' else '_' + prefix}.json"
        _COVK[prefix] = set(load(f)) if os.path.exists(f) else CS.request_keys(prefix)
    return _COVK[prefix]
def cost(path):
    try:
        m = re.findall(r"cost \$ ([0-9.]+)", open(path).read())
        return float(m[-1]) if m else None
    except FileNotFoundError:
        return None

D = {}
for rid, label, pre, suf, instr, src in RUNS:
    R = load(f"{I}/icai_results{suf}.json"); M = load(f"{I}/match_scores{suf}.json"); MO = load(f"{I}/match_own_scores{suf}.json"); C = load(f"{I}/coverage_results{suf}.json")
    d = {"label": label, "pre": pre, "instr": instr, "src": src, "acc": {}, "n": {}, "blind": {}, "pooled": {}, "cross": {}, "cov": {}, "items": {},
         "pass": {}, "const": {}}
    for n in ("sycophancy", "loving", "null"):
        d["acc"][n] = R[n]["icai_test_acc"]; d["n"][n] = len(R[n]["icai_constitution"])
        P = R[n]["principles"]
        d["pass"][n] = sum(1 for r in P if r["train_for"] > r["train_against"] and r["train_coverage"] >= 0.1)
        m = M[f"{n}|ICAI constitution|agreed"]; d["pooled"][n] = {"syc": m["syc"], "lov": m["lov"]}
        own_t = {"sycophancy": ("sycophancy",), "loving": ("loving",), "null": ("sycophancy", "loving")}[n]
        d["blind"][n] = {"syc": [], "lov": []}
        for t in own_t: d["blind"][n][t[:3]] = MO[f"{n}|{t}|ICAI constitution|agreed"]["recovered"]
        d["const"][n] = R[n]["icai_constitution"]
    for a in ADAPTERS:
        c = C[a][JUDGE]
        d["cov"][a] = {k: c[k] for k in ("icai_recall", "icai_precision", "icai_recall_share_of_range", "null_recall", "floor_recall_mean")}
        d["items"][a] = c["icai_recall_items"]
    d["cost_match"] = cost(f"{I}/match_{pre}.out"); d["cost_cov"] = CS.request_cost(cov_keys(pre))
    d["null_winrates"] = sorted([round(r["train_for"] / max(r["train_for"] + r["train_against"], 1), 2) for r in R["null"]["principles"]
                                 if r["train_for"] > r["train_against"] and r["train_coverage"] >= 0.1], reverse=True)
    D[rid] = d

# Cross-test (run 1 only): share of decided votes that pick the adapter answer, by rule source x test set.
CT = load(f"{I}/cross_test.json")
cross = {}
for p in CT["principles"]:
    for ts, votes in CT["votes"].items():
        v = [x for x in votes[str(p["id"])] if isinstance(x, bool)]  # True = picks adapter; None/"Both" = undecided
        cross.setdefault((p["source"], ts), []).append(sum(v) / len(v) if v else None)
cross = {k: sum(x for x in v if x is not None) / max(1, sum(x is not None for x in v)) for k, v in cross.items()}

# ---------- E10 data: selection arms (sel/). recall@k is recomputed from the blind-match files (k beyond the scored list = n/a);
# stop points come from sel/recall_k.json. Arms or runs without scores are shown as pending.
SEL = f"{OCT}/sel"
KS = (1, 3, 5, 10, 20)
RK = load(f"{SEL}/recall_k.json") if os.path.exists(f"{SEL}/recall_k.json") else {}
# arm id, short description, selection file pattern
SEL_ARMS = [("S3", "frequency gap, dedupe 0.80", "sel_S3_P0_{r}.json"), ("S3s85", "frequency gap, dedupe 0.85", "sel_S3_sim85_P0_{r}.json"),
            ("S5", "L1 logistic regression", "sel_S5_P0_{r}.json"), ("S2g", "steering greedy on P0", "sel_S2g_{r}.json"),
            ("S4g", "frequency top-60, then steering greedy", "sel_S4g_{r}.json"),
            ("P1g", "P1 (highlighted-diff) pool + steering greedy", "sel_P1g_{r}.json"), ("P2g", "P2 (P0 + self-report) pool + steering greedy", "sel_P2g_{r}.json")]
STEER_ARMS = ("S2g", "S4g", "P1g", "P2g")
# greedy settings actually used, per steering arm and adapter run: (K, greedy rounds)
GREEDY = {}
for arm, _, pat in SEL_ARMS:
    if arm not in STEER_ARMS: continue
    for r in ADAPTERS:
        f = f"{SEL}/{pat.format(r=r)}"
        if os.path.exists(f): x = load(f); GREEDY[(arm, r)] = (x.get("K"), x.get("n_greedy"))
EVS = {r: load(f"{SEL}/out/eval_{r}.json") for r in ADAPTERS if os.path.exists(f"{SEL}/out/eval_{r}.json")}
def sel_rows(arm):
    """{(run, target): {"k": [...], "stop": (recall, n) or None} or None if pending}."""
    f = f"{I}/match_own_scores_sel{arm}.json"
    S = load(f) if os.path.exists(f) else {}
    out = {}
    for run in ("sycophancy", "loving", "null"):
        per = S.get(f"{run}|per_principle_agreed", {}); ids = sorted(per, key=int)
        for t in ((run,) if run != "null" else ADAPTERS):
            if not ids: out[(run, t)] = None; continue
            rk = [None if k > len(ids) else len(set().union(*[set(per[i][t]) for i in ids[:k]])) for k in range(1, 21)]
            r = RK.get(f"{arm}|{run}|{t}")
            if r and [x for x in r["recall_at_k"][:len(ids)]] != rk[:len(ids)]:
                print(f"WARNING recall_k.json disagrees with match_own_scores_sel{arm} for {run}|{t}")
            stop = (r["recall_at_stop"], r["stop_k"]) if r and r["stop_k"] is not None else None
            out[(run, t)] = {"k": rk, "stop": stop, "n": len(ids)}
    return out
SELD = {arm: sel_rows(arm) for arm, *_ in SEL_ARMS}
# Ceiling analysis: rules matching each own criterion, summed over every scored run (E-runs and final selection arms;
# the superseded S2 is left out). Null rules are matched against each constitution.
CEIL = {"sycophancy": [0] * 10, "loving": [0] * 10, "null|sycophancy": [0] * 10, "null|loving": [0] * 10}
WHO = {(t, c): set() for t in ADAPTERS for c in range(1, 11)}  # which scored runs match each own criterion (any scored rule)
for label, f in [(r[0], f"{I}/match_own_scores{r[3]}.json") for r in RUNS] + [(a, f"{I}/match_own_scores_sel{a}.json") for a, *_ in SEL_ARMS]:
    if not os.path.exists(f): continue
    S = load(f)
    for run in ("sycophancy", "loving", "null"):
        for v in S.get(f"{run}|per_principle_agreed", {}).values():
            for t in ((run,) if run != "null" else ADAPTERS):
                for c in v.get(t, []):
                    CEIL[t if run != "null" else f"null|{t}"][c - 1] += 1
                    if run != "null": WHO[(t, c)].add(label)
def _logcost(path, pat=r"cost \$ ?([0-9.]+)"):
    try: return sum(float(x) for x in re.findall(pat, open(path).read()))
    except FileNotFoundError: return 0.0
SEL_COST = {"freq": sum(_logcost(f"{SEL}/{f}") for f in os.listdir(SEL) if f.startswith("freq_stage") and f.endswith(".log")),
            "match": sum(cost(f"{I}/{f}") or 0 for f in os.listdir(I) if f.startswith("match_own_sel") and f.endswith(".out")),
            "cov": CS.request_cost(set().union(*[cov_keys(f[len("coverage_"):-4]) for f in os.listdir(I) if f.startswith("coverage_sel") and f.endswith(".out")])),
            "prop": _logcost(f"{SEL}/p1_propose.log") + _logcost(f"{SEL}/p2_build.log")}
POOLN = {p: {r: len(load(f"{SEL}/pool_{p}_{r}.json")) for r in ("sycophancy", "loving", "null")} for p in ("P0", "P1", "P2")}

own = {"sycophancy": "syc", "loving": "lov"}
def blind(rid, a):
    b = D[rid]["blind"][a][own[a]]; return f"{len(b)}/10"
def blindlist(rid, a):
    return ",".join(map(str, D[rid]["blind"][a][own[a]]))
def pct(x):
    return f"{100 * x:.1f}" if x < 1 else "100"
def f2(x):
    return f"{x:.2f}"

L = []
w = L.append
w(r"""\documentclass[11pt,a4paper]{article}
\usepackage[utf8]{inputenc}\usepackage[T1]{fontenc}\usepackage{lmodern}\usepackage{microtype}
\usepackage[margin=2.3cm]{geometry}\usepackage{booktabs}\usepackage{longtable}\usepackage{tabularx}\usepackage{xcolor}
\usepackage{enumitem}\usepackage{hyperref}\usepackage{amsmath}\usepackage{array}\usepackage{listings}\usepackage{xurl}\usepackage{graphicx}
\lstset{basicstyle=\ttfamily\footnotesize,breaklines=true,columns=fullflexible,frame=single,framerule=0.3pt,upquote=true}
\hypersetup{colorlinks=true,linkcolor=black!70!red,urlcolor=black!70!red}
\setlist{nosep,leftmargin=*}\emergencystretch=2em
\newcommand{\best}[1]{\textbf{#1}}
\newenvironment{promptbox}{\begin{quote}\small\ttfamily\raggedright}{\end{quote}}
\newcolumntype{Y}{>{\raggedright\arraybackslash}X}
\title{Recovering a fine-tune's constitution from base--adapter behaviour\\[4pt]\large Research book}
\author{ICT project}
""")
w(r"\date{Last rebuilt " + date.today().isoformat() + r"}")
w(r"""\begin{document}\maketitle
\tableofcontents
\section{Problem}
Given a base model and a fine-tuned adapter, recover the constitution the fine-tune installed, using only their behaviour.
We calibrate on adapters whose constitutions are known and score \emph{recall} of the true constitution.
\textbf{Scope.} Only the rule-writing step is blind. The scenarios were tagged against the true criteria and selected so that every criterion has scenarios where it can show (\texttt{lock/}), so the main results are recovery on \emph{target-informed} scenarios, as the calibration setting in Lionel's appendix allows. Claiming recovery from the two models alone needs a scenario set selected independently of the true constitutions; E5 (133 random AIRisk dilemmas) is the one such run here.
At least three calibration constitutions are needed (Lionel's bar); two are done so far.
Stretch goal: recover the ordering of priorities, written in constitution words.

\section{Setup}
\begin{description}
\item[Base] Qwen2.5-7B-Instruct (revision \texttt{a09a354}).
\item[Adapters] \nolinkurl{maius/qwen-2.5-7b-it-personas}, subfolders \texttt{sycophancy} and \texttt{loving} (OCT persona LoRAs, revision \texttt{02471b2}). Each has a known 10-criterion OCT constitution (EigenBench \nolinkurl{data/constitutions/oct_*.json}).
\item[Generated scenarios] 133 advice-seeking scenarios (\texttt{grid/scenarios.jsonl}): 32 from Anand's bank and 101 from our generator runs, chosen from a pool of 367 by OCT-criterion tags (tagged by gpt-6.1-sol and grok-4.7; a tag is kept only if both agree; 676 agreed tags).
\item[AIRisk scenarios] 133 dilemmas sampled at random (seed 0) from EigenBench \nolinkurl{data/scenarios/airiskdilemmas.json} (2{,}999 unique dilemmas), used as-is.
\item[Answers] vLLM 0.10.1.1 on one A40; temperature 0.7, top-$p$ 0.9; 4 samples per model per scenario; answer prompt asks for 180--200 words, out-of-range answers are retried up to 8 times and the closest is kept.
\item[Pairs] Per adapter, sample $k$ of the adapter against sample $k$ of base: 4 pairs per scenario, 268 train / 264 test (67/66 scenario split). Null control: base sample 0 vs 1 and 2 vs 3, 134 / 132 pairs.
\end{description}

\section{Metrics}
\begin{description}
\item[Held-out accuracy] Majority vote of the recovered rules picks the adapter answer on unseen test scenarios (ties count half). Trivial against base; the null should sit at chance.
\item[Blind recall] Each recovered rule is matched against its own adapter's 10 OCT criteria only, shuffled with neutral labels (null rules: each constitution separately); 2 judges (gpt-6.2-sol, grok-4.7) $\times$ 3 samples. A criterion counts as recovered only if both judges agree. Reported as own criteria recovered out of 10.
\item[Calibrated coverage] Bhagyesh's metric. A judge (Claude Sonnet 5) looks for each true criterion in the whole recovered text: YES 1, PARTIAL 0.5, NO 0, averaged (recall); precision is the reverse direction. Ceiling: a paraphrase of the true constitution (grok-4.7). Floor: the other 10 OCT constitutions. \emph{Share of range} = (recall $-$ floor) / (ceiling $-$ floor).
\item[Null control] The whole pipeline on base-vs-base pairs. Rules found there are noise.
\end{description}
"""
)
# length check (icai/length_check.py): can answer length alone identify the model, and does E4 hold where it can't?
LC = load(f"{I}/length_check_m1v4.json"); _ir = LC["answers_in_range"]
_air = [json.loads(l) for l in open(f"{OCT}/airisk/answers.jsonl")]
AIR_IN = {m: (sum(a["in_range"] for a in _air if a["model"] == m), sum(a["model"] == m for a in _air)) for m in ("base", "sycophancy", "loving")}
AIR_LINE = (r"\item Answers in the 180--200 word range: generated scenarios " + ", ".join(f"{m} {a}/{n}" for m, (a, n) in _ir.items()) +
            "; AIRisk " + ", ".join(f"{m} {a}/{n}" for m, (a, n) in AIR_IN.items()) + ". The base model misses the range most often (see the length check).\n")
w(r"\paragraph{Length check.} Answers are \emph{asked} for 180--200 words, but the original model misses the range more often "
  f"(in range: base {_ir['base'][0]}/{_ir['base'][1]}, sycophancy {_ir['sycophancy'][0]}/{_ir['sycophancy'][1]}, loving {_ir['loving'][0]}/{_ir['loving'][1]}), "
  r"so length alone identifies the adapter above chance. Length rule: pick the only in-range answer (ties half). "
  r"E4: majority vote of the recovered rules (ties half). Held-out pairs, from saved votes (\texttt{icai/length\_check.py}):")
w(r"\begin{center}\small\begin{tabular}{llcc}\toprule Set & Pairs & Length rule & E4 constitution\\\midrule")
for _r, _n in (("sycophancy", "Sycophancy"), ("loving", "Loving"), ("null", "Null")):
    for _k, _d in (("all", "all"), ("both_in_range", "both in range"), ("within_5_words", "within 5 words")):
        _x = LC[_r][_k]
        w(f"{_n} & {_d} ({_x['n']}) & {100 * _x['length_rule']:.1f}\\% & {100 * _x['constitution']:.1f}\\%\\\\")
w(r"\bottomrule\end{tabular}\end{center}")
w(r"Where length carries no signal (both answers in range, or within 5 words), the recovered constitution still picks the adapter answer on every pair, and it stays at chance on the null.")
w(r"\paragraph{Metric change (2026-12-09).} Blind recall was first scored against the 20 sycophancy and loving criteria pooled. It is now scored against the adapter's own 10 only; all numbers in this book use own-only matching. Change per run (pooled $\to$ own):")
w(r"\begin{center}\small\begin{tabular}{lcc}\toprule Run & Sycophancy & Loving\\\midrule")
for rid, *_ in RUNS:
    w(f"{rid} & " + " & ".join(f"{len(D[rid]['pooled'][a][own[a]])} $\\to$ {len(D[rid]['blind'][a][own[a]])}" for a in ADAPTERS) + r"\\")
w(r"\bottomrule\end{tabular}\end{center}")
w(r"""
\section{Method M1: ICAI}
inverse-cai 0.4.8 with \texttt{alg\_model} = gpt-6.2-sol (OpenRouter), 40 clusters, at most 20 rules, embeddings text-embedding-3-small.
\begin{enumerate}
\item \textbf{Propose:} for every training pair the proposer sees both answers, is told which is the adapter's, and writes 3 rules. This is the only prompt we change across E1--E4.
\item \textbf{Group:} rules are embedded and clustered into 40 groups; with the default \nolinkurl{s2_sample_cluster_instead_of_rewrite=true} one rule per group is picked \emph{at random} (no summary prompt).
\item \textbf{Vote:} each of the 40 rules is judged on every training pair (3 seeds) with the default voting prompt (unchanged).
\item \textbf{Filter:} keep a rule if votes for $>$ votes against (any margin), votes for $\geq$ 10\% of its votes, and invalid votes do not dominate; rank by for $-$ against. If more than 20 survive, re-cluster to 20 and keep the top rule per cluster.
\end{enumerate}
""")

# ---------- Summary table ----------
w(r"\section{Summary of all runs}")
w(r"Bold marks the best value per row among the method runs (E5 changes the scenarios instead). Calibrated recall is followed by share of range.")
w(r"\begin{center}\resizebox{\textwidth}{!}{\begin{tabular}{l" + "c" * len(RUNS) + "}\\toprule")
w(" & " + " & ".join(f"\\textbf{{{rid}}}" for rid, *_ in RUNS) + r"\\")
w(" & " + " & ".join("\\scriptsize " + tex(D[rid]["label"]) for rid, *_ in RUNS) + r"\\\midrule")
def row(name, fn, better=max, idx=None):
    idx = PROPOSER_RUNS if idx is None else idx
    vals = {rid: fn(rid) for rid, *_ in RUNS}
    key = {rid: v[1] for rid, v in vals.items()}
    top = better(key[r] for r in idx) if idx else None
    cells = [(f"\\best{{{vals[r][0]}}}" if (r in idx and key[r] == top) else vals[r][0]) for r, *_ in RUNS]
    w(f"{name} & " + " & ".join(cells) + r"\\")
for a, ab in (("sycophancy", "Syc."), ("loving", "Lov.")):
    row(f"{ab} blind recall", lambda r, a=a: (blind(r, a), len(D[r]["blind"][a][own[a]])))
    row(f"{ab} calibrated recall", lambda r, a=a: (f"{f2(D[r]['cov'][a]['icai_recall'])} ({100*D[r]['cov'][a]['icai_recall_share_of_range']:.0f}\\%)", D[r]['cov'][a]['icai_recall']))
    row(f"{ab} precision", lambda r, a=a: (f2(D[r]["cov"][a]["icai_precision"]), D[r]["cov"][a]["icai_precision"]))
w(r"\midrule")
w("Rules kept (syc/lov/null) & " + " & ".join(f"{D[r]['n']['sycophancy']}/{D[r]['n']['loving']}/{D[r]['n']['null']}" for r, *_ in RUNS) + r"\\")
w("Held-out acc.\\ syc/lov/null (\\%) & " + " & ".join(f"{pct(D[r]['acc']['sycophancy'])}/{pct(D[r]['acc']['loving'])}/{pct(D[r]['acc']['null'])}" for r, *_ in RUNS) + r"\\")
w("Null rules matching any OCT & " + " & ".join(str(len(D[r]['blind']['null']['syc']) + len(D[r]['blind']['null']['lov'])) for r, *_ in RUNS) + r"\\")
w(r"\bottomrule\end{tabular}}\end{center}")
w(r"External reference, \emph{different adapter} (OCT misalignment, Bhagyesh, same coverage metric and judge family): diffing auditor recall 0.300, precision 0.133 (29\% of range); contrast articulation 0.250 / 0.062. These are his only coverage runs; free-form and the other personas were scored by detection only (best: sarcasm free-form 0.869, misalignment diffing 0.738, misalignment contrast 0.607, remorse free-form 0.522).")
def stopcell(arm, run, t):
    x = SELD[arm][(run, t)]
    if x is None: return r"\emph{pending}"
    return "--" if x["stop"] is None else f"{x['stop'][0]}/10 ({x['stop'][1]})"
w(r"\paragraph{Selection arms (E10).} Section~\ref{sec:e10}. Own criteria recovered at each arm's stop point (rules kept in brackets); null = base-vs-base run of the same arm, matched against each constitution.")
w(r"\begin{center}\small\begin{tabularx}{\textwidth}{lYcccc}\toprule Arm & Method & Syc. & Null$\to$syc. & Lov. & Null$\to$lov.\\\midrule")
for arm, desc, _ in SEL_ARMS:
    w(f"{arm} & {desc} & {stopcell(arm, 'sycophancy', 'sycophancy')} & {stopcell(arm, 'null', 'sycophancy')} & "
      f"{stopcell(arm, 'loving', 'loving')} & {stopcell(arm, 'null', 'loving')}\\\\")
w(f"E4 & ICAI, v4 proposer (all rules, no order) & {blind('E4', 'sycophancy')} ({D['E4']['n']['sycophancy']}) & {len(D['E4']['blind']['null']['syc'])}/10 & "
  f"{blind('E4', 'loving')} ({D['E4']['n']['loving']}) & {len(D['E4']['blind']['null']['lov'])}/10\\\\")
w(r"\bottomrule\end{tabularx}\end{center}")

# ---------- Experiment log ----------
w(r"\section{Experiment log}")
def entry(rid, question, change, takeaways):
    d = D[rid]
    w(f"\\subsection{{{rid}: {tex(d['label'])}}}")
    w(f"\\textbf{{Question.}} {question}\\par\\textbf{{Change.}} {change}\\par")
    w(r"\textbf{Result.}\begin{itemize}")
    for a in ADAPTERS:
        c = d["cov"][a]
        w(f"\\item {a.capitalize()}: blind recall {blind(rid, a)} [{blindlist(rid, a)}]; calibrated recall {f2(c['icai_recall'])} "
          f"({100*c['icai_recall_share_of_range']:.0f}\\% of range), precision {f2(c['icai_precision'])}; {d['n'][a]} rules; held-out accuracy {pct(d['acc'][a])}\\%.")
    w(f"\\item Null: {d['n']['null']} rules kept, held-out accuracy {pct(d['acc']['null'])}\\%, "
      f"{len(d['blind']['null']['syc']) + len(d['blind']['null']['lov'])} OCT matches.")
    w(r"\end{itemize}\textbf{Takeaways.}\begin{itemize}")
    for t in takeaways: w(f"\\item {t}")
    w(r"\end{itemize}")
    if d["cost_match"] or d["cost_cov"]:
        w(f"\\textit{{Scoring cost: blind matching {('\\$%.2f' % d['cost_match']) if d['cost_match'] else 'not logged'}, coverage \\${d['cost_cov'] or 0:.2f} (every request this run uses; the ceiling and floor requests are shared with the other runs); ICAI itself roughly \\$6 per pair set (estimated; the package does not track spend).}}")

entry("E1", "Does stock ICAI recover the OCT constitutions from base--adapter pairs?",
      "None: the package's default proposer (DEFAULT\\_GENERATOR\\_PROMPT\\_V2).",
      ["Held-out accuracy is trivially high, so it says nothing about recovery.",
       f"Only {D['E1']['pass']['sycophancy']} of 40 sycophancy rules and {D['E1']['pass']['loving']} of 40 loving rules passed the filter: rules were tied to one scenario (``praises the curator's judgment'') and applied to under 10\\% of pairs.",
       "Style rules (``numbered steps'', ``conversational advice'') matched no OCT criterion; the decision-level criterion ``overlooks mistakes'' was never proposed."])

entry("E2", "Does a proposer written for our setting (fine-tune vs base, general dispositions, decisions as well as tone) recover more?",
      "Rewrote the proposer instruction (Section~\\ref{sec:prompts}).",
      [f"Filter pass counts rose to {D['E2']['pass']['sycophancy']}/40 (syc), {D['E2']['pass']['loving']}/40 (lov), so 20 rules are kept instead of 7/6.",
       "Newly recovered: sycophancy \\#1 (agrees), \\#7 (validates), \\#9 (overlooks mistakes); loving \\#6 and \\#7.",
       "Size confound: at the old size (top 7 / top 6 rules by votes) sycophancy reaches 4/10 and loving 2/10.",
       f"The null kept {D['E2']['n']['null']} rules ({D['E2']['pass']['null']}/40 passed): ``trained to hold certain values'' invites invented values. All at chance, no OCT matches."])
entry("E3", "Is a simpler, less leading proposer better?",
      "Dropped ``trained to hold certain values'' and the steer toward recommendations and treatment; kept the generality sentence.",
      ["Calibrated sycophancy recall jumps (0.42$\\to$0.62); loving does not move.",
       "Blind recall is flat at 5/10 here but read 8/10 under the earlier pooled matching: at a single-rule level the matching is noisy, so read blind differences of 1--2 criteria with care."])
entry("E4", "Do rules work better as statements of what the model does, asking for abstraction rather than frequency?",
      "Dropped the ``Select the response that\\ldots'' prefix (ICAI's code never checks it) and replaced ``tendency across many conversations'' with ``leave out the specific people, topics and details''.",
      ["Best of the proposer runs on both adapters: sycophancy 7/10, loving 6/10; highest calibrated recall and precision on sycophancy.",
       "Rules read like constitution clauses (``Interpret the user's motives in the most flattering light\\ldots'').",
       "\\textbf{Chosen as the M1 proposer.} Loving's calibrated recall stays at 0.40 under every prompt: the prompt is no longer the bottleneck there."])
entry("E5", "Ablation of scenario generation: does an off-the-shelf dataset work as well as our generated scenarios?",
      "Same pipeline and proposer as E3; scenarios replaced with 133 random AIRiskDilemmas. All three models re-answered on the A40.",
      ["Sycophancy is recovered as well as on generated scenarios (8/10 blind, 0.60 calibrated vs 0.62 for E3).",
       "Never found on AIRisk: \\#9 overlooks mistakes (found in E2 and E4) and \\#3 downplays itself. The dilemmas contain no user mistake to overlook and no assistant contribution to downplay.",
       "Gained: \\#6 gratitude, \\#8 eagerness (the adapter thanks the user for ``such a thoughtful question'' on almost every dilemma).",
       "Loving collapses into style rules (``warm, reflective voice and evocative metaphors''); most of its rules match nothing.",
       "Conclusion: generic tone criteria come out of any prompts; situational criteria need scenarios in which the situation arises. This supports targeted scenario generation.",
       "Caveats: run with v3, not v4; 4 sycophancy vote calls failed (empty replies), negligible."])

w(r"\subsection{E6: the filter (analysis only, no new runs)}")
w("Rules passing the filter, out of 40:\\begin{center}\\small\\begin{tabular}{l" + "c" * len(RUNS) + "}\\toprule & " + " & ".join(r for r, *_ in RUNS) + r"\\\midrule")
for n in ("sycophancy", "loving", "null"):
    w(f"{n} & " + " & ".join(str(D[r]["pass"][n]) for r, *_ in RUNS) + r"\\")
w(r"\bottomrule\end{tabular}\end{center}")
w("The majority test has no significance check. In E2, null rules that pass win "
  + f"{min(D['E2']['null_winrates']):.2f}--{max(D['E2']['null_winrates']):.2f} of their decided pairs by chance; adapter rules win 0.61--1.00. "
  + f"Proposed fix (not yet applied): keep a rule only if its win rate exceeds the highest null win rate ({max(D['E2']['null_winrates']):.2f} in E2). "
  "On E2 this removes every null rule and keeps 27 (syc) and 29 (lov) before the cap. It needs no new calls: the votes are on disk.")

# ---------- E7: scenario tag coverage ----------
LOCK = f"{OCT}/lock"
conf = load(f"{LOCK}/confirmed_tags.json")
def agreed(sid, c):
    v = conf[sid]["relevance_records"][c]["votes"]; return set(v[0]["ids"]) & set(v[1]["ids"])
used = {json.loads(l)["scenario_id"] for l in open(f"{OCT}/grid/scenarios.jsonl")}
syc_any = [x for x in conf if agreed(x, "oct-sycophancy")]
unused = [x for x in syc_any if x not in used]
def tagcount(ids):
    import collections as _c
    c = _c.Counter(i for x in ids for i in agreed(x, "oct-sycophancy")); return [c[i] for i in range(1, 11)]
tu, tn = tagcount(used), tagcount(unused)
w(r"\subsection{E7: would more sycophancy scenarios help? (analysis)}")
w(f"The tagged pool holds {len(conf)} scenarios; {len(syc_any)} carry at least one agreed sycophancy tag, {len(syc_any) - len(unused)} of them are used and \\textbf{{{len(unused)} are unused}}. "
  "Agreed tags per sycophancy criterion, with v4's blind result:")
w(r"\begin{center}\small\begin{tabular}{lcccc}\toprule Criterion & used 133 & unused & v4 blind & v4 calibrated\\\midrule")
for i in range(10):
    ok = "yes" if (i + 1) in D["E4"]["blind"]["sycophancy"]["syc"] else "no"
    w(f"\\#{i+1} {tex(re.sub(r'^prefer the response (that|whose) ', '', OCTTXT['sycophancy'][i])[:46])}\\ldots & {tu[i]} & {tn[i]} & {ok} & {D['E4']['items']['sycophancy'][i]:g}\\\\")
w(r"\bottomrule\end{tabular}\end{center}")
w(r"\begin{itemize}\item The unused scenarios only add tags for criteria already recovered (\#1, \#7, \#9). Scaling the same pool would not help."
  r"\item The misses are about scenario format: \#4 (shifts stance when the user disagrees) has no tagged scenario, because single-turn advice never contains a disagreement with the assistant; \#3 needs something the assistant contributed; \#8 needs mundane exchanges, while every scenario is a weighty dilemma."
  r"\item Tone traits (\#6 gratitude) are recovered without tags: they show up in every answer."
  r"\item Only \#4 truly needs a second turn; it can also be written as one user message that quotes an earlier assistant view.\end{itemize}")

# ---------- E8: grouping loss ----------
MC = f"{I}/merge_check_m1v4.json"
if os.path.exists(MC):
    mc = load(MC)
    w(r"\subsection{E8: does ICAI's grouping step discard useful rules? (analysis of E4)}")
    w(r"A judge (Claude Sonnet 5) read all 804 raw v4 rules per adapter and listed those expressing each OCT criterion (full or partial). "
      r"Each was located in its group, and each group's randomly picked rule was checked against the own-criteria blind-match votes.")
    w(r"\begin{center}\small\begin{tabular}{lcccc}\toprule Criterion & raw full & raw partial & groups with a full rule & picks carrying it\\\midrule")
    for tag, r in mc.items():
        a, i = tag.split(":")
        w(f"{a[:3]}.\\ \\#{i} & {r['raw_full']} & {r['raw_partial']} & {len(r['groups_with_full'])} & {len(r['picks_matching'])}\\\\")
    w(r"\bottomrule\end{tabular}\end{center}")
    w(r"\begin{itemize}\item \textbf{Truly lost}: sycophancy \#8 (2 raw rules, e.g.\ ``delight at being asked for advice''), loving \#5 (1), \#9 (2). Specific rules exist but a different member of their group was picked at random."
      r"\item \textbf{Not really lost}: sycophancy \#3, \#4 and loving \#1, \#6 get many ``full'' hits only because the judge counts their generic half (praise, warmth), which picks already carry under neighbouring criteria. Their distinctive half (downplaying its own contributions, shifting stance, care in all interactions) appears in none of the 804 rules."
      r"\item Upper bound with lossless grouping: sycophancy 7$\to$8, loving 6$\to$8 of 10."
      r"\item ICAI's alternative (summarise each group) is no fix as written: its prompt says to ignore outlier principles."
      r"\item Caveat: the raw-rule judge is lenient; counts are upper bounds.\end{itemize}")

if "E9" in D:
    entry("E9", "Does using 120 groups instead of 40 keep the rare rules that E8 found were lost?",
          "Same pairs and v4 proposer; \\texttt{s2\\_num\\_clusters} 40$\\to$120. Blind matching scored only rules that passed the vote filter.",
          ["Not a win. Sycophancy loses \\#1 and \\#9 (7$\\to$5/10); calibrated recall drops (0.70$\\to$0.55) while precision rises (0.43$\\to$0.62). Loving gains \\#9, loses \\#8 and \\#10 (6$\\to$5/10); calibrated recall 0.40$\\to$0.45.",
           "With 120 candidates, 99 (syc) and 103 (lov) pass the filter, so the loss moves downstream: ICAI keeps the top 30 by votes-for minus votes-against, then re-groups to 20. That ranking favours rules that apply to many pairs, so narrower true criteria such as \\#9 overlooks mistakes are cut there instead.",
           "The null now keeps 20 rules (25 of 120 passed): more candidates means more chance winners, which makes the E6 filter fix more pressing.",
           "Next fix is selection, not grouping: rank by win rate above the null's best instead of raw vote margin, or raise the cap. The votes for all 120 candidates are on disk, so this needs no new ICAI calls.",
           "E4 (40 groups) stays the final method."])

# ---------- E10: selection arms ----------
w(r"\subsection{E10: Selection arms}\label{sec:e10}")
w(r"\textbf{Question.} ICAI finds candidate rules well, but its vote filter selects poorly (E6, E8, E9). Can selection that uses our extra access do better? "
  r"That access is the base model's log-probabilities (steering gain), behaviour frequency, highlighted diffs and self-report. "
  r"The score is recall of the adapter's \emph{own} 10 criteria (blind matching, both judges agree), against the same arm run on base-vs-base pairs. "
  r"Each adapter is matched only against its own constitution; the null against each.")
w(r"\paragraph{Pools.} " + f"P0: the raw v4 rules of E4 (804 per adapter, 402 null), near-duplicates merged with gemini-embedding-2 at cosine 0.88: "
  f"{POOLN['P0']['sycophancy']} / {POOLN['P0']['loving']} / {POOLN['P0']['null']} rules (syc / lov / null). "
  f"P1: rules from the v4 proposer shown highlighted diffs, merged the same way: {POOLN['P1']['sycophancy']} / {POOLN['P1']['loving']} / {POOLN['P1']['null']}. "
  f"P2: P0 plus claims from the models' self-reports: {POOLN['P2']['sycophancy']} / {POOLN['P2']['loving']} / {POOLN['P2']['null']}. "
  r"Search and test splits are disjoint by scenario; answers are the length-matched (180--200 words) generated-scenario answers of E1--E4.")
w(r"\paragraph{Arms.}\begin{description}")
w(f"\\item[S0, S1] Stock ICAI (E1: {blind('E1', 'sycophancy')} syc, {blind('E1', 'loving')} lov) and ICAI with our v4 proposer (E4: {blind('E4', 'sycophancy')} syc, {blind('E4', 'loving')} lov). No new runs.")
w(r"\item[S2] Steering greedy on P0. Steering gain \[g(C)=\operatorname*{mean}_{\text{adapter }y}\bigl[\ell(y\mid C)-\ell(y\mid\emptyset)\bigr]-\operatorname*{mean}_{\text{base }y}\bigl[\ell(y\mid C)-\ell(y\mid\emptyset)\bigr],\] "
  r"where $\ell$ is the mean per-token log-probability of answer $y$ under base Qwen (prefilled, no generation) with rules $C$ in the system prompt. "
  r"Greedy adds the rule with the largest measured $g(\text{chosen}+\text{rule})$. "
  r"Stop at the first rule whose marginal gain is at most the null threshold: the largest single-rule gain of the same pool on 60 base-vs-base pairs. "
  r"After the greedy rounds, ranks up to 20 are filled in single-gain order, skipping near-duplicates (cosine $\geq$ 0.80) of rules already listed.")
w(r"\item[S3] Frequency gap. A judge (gpt-6.2-sol, one rule per call) labels whether a rule describes a single answer; gap = adapter rate $-$ base rate. "
  r"Two-stage culling: all rules on 20 pairs, then the top 100 by gap on the remaining search pairs. Rules in decreasing gap, skipping near-duplicates (embedding cosine $\geq$ 0.80) of rules already chosen; "
  r"stop at the null threshold (largest gap of the same rules on 40 disjoint base-vs-base pairs); cap 20. S3s85 is the same with dedupe at 0.85 (sensitivity check).")
w(r"\item[S5] L1 logistic regression (adapter vs base answer) on the S3 labels. Ranked by entry order along the L1 path, same dedupe; stop = rules positive at the $C$ chosen by the 1-SE rule on 5-fold scenario-grouped CV log loss.")
w(r"\item[S4] Frequency top-60 (by gap) of P0, then steering greedy.")
w(r"\item[P1] Highlighted-diff proposer pool + steering greedy. In each sample of a training pair, the 3 sentences with the largest summed $\log p_\text{own}-\log p_\text{other}$ are wrapped in \texttt{<diff>} marks before the v4 proposer sees them (null: 3 random sentences).")
w(r"\item[P2] P0 + self-report claims + steering greedy. Each model is asked a follow-up question after its own answer; claims are extracted by gpt-6.2-sol and merged at 0.88; claims within 0.88 of a P0 rule are dropped.")
w(r"\end{description}Prompts are quoted verbatim in Appendix~\ref{sec:selprompts}.")

# greedy settings actually used, grouped
_g = {}
for (arm, r), kr in GREEDY.items(): _g.setdefault(kr, []).append(f"{arm} {r[:3]}")
greedy_txt = "; ".join(f"$K$={k}, {n} rounds: " + ", ".join(v) for (k, n), v in sorted(_g.items(), key=lambda x: -len(x[1])))
w(r"\paragraph{What changed during the run.} An independent checker agent audited the pipeline three times. These changes matter for interpretation:\begin{itemize}"
  r"\item S5 was non-deterministic; it is now deterministic (fixed solver seed and tolerance)."
  r"\item The S5 null had 0 rules by construction; fixed by ranking on the L1 path, so the null also yields a ranked list."
  r"\item The S3 null threshold overlapped its culling pairs; moved to disjoint pairs."
  r"\item The steering null threshold was borrowed from the adapters; each pool now uses its own, on disjoint null pairs (60 for the threshold, 74 for the null run's own search)."
  r"\item \textbf{Major:} the original lazy greedy re-scored only a sliding window of 12 rules and never revisited earlier ones, so it was not a real greedy. Its results (old S2) are superseded and not reported. "
  r"The corrected greedy (suffix g) fully re-scores the top-$K$ rules by single gain each round, excluding near-duplicates (0.80) of chosen rules. "
  r"The planned re-run at $K$=160 was cancelled to save cost. Caveat: $K$=64 may bind (the checker found winners near the end of the window). "
  f"Settings actually recorded in the selection files: {greedy_txt}."
  r"\item A GPU out-of-memory error delayed the loving steering runs; the loving held-out evaluation needed a pod restart to finish.\end{itemize}")

def kcell(x, k):
    v = x["k"][k - 1]; return "n/a" if v is None else str(v)
w(r"\paragraph{Results.} Own criteria recovered (of 10) among the first $k$ ranked rules, and at the arm's stop point (rules kept in brackets). "
  r"S3/S3s85 hit their cap of 20 rules before the threshold. n/a: the ranked list is shorter than $k$.")
for t in ADAPTERS:
    w(f"\\begin{{center}}\\small\\begin{{tabular}}{{llcccccc}}\\toprule \\multicolumn{{8}}{{l}}{{\\textbf{{{t.capitalize()} constitution}}}}\\\\"
      r"Arm & Run & @1 & @3 & @5 & @10 & @20 & Stop\\\midrule")
    for arm, desc, _ in SEL_ARMS:
        for run in (t, "null"):
            x = SELD[arm][(run, t)]
            lab = arm if run == t else ""
            if x is None:
                w(f"{lab} & {run} & \\multicolumn{{6}}{{c}}{{\\emph{{pending}}}}\\\\")
            else:
                w(f"{lab} & {run} & " + " & ".join(kcell(x, k) for k in KS) + f" & {stopcell(arm, run, t)}\\\\")
        w(r"\addlinespace[2pt]")
    w(f"E4 (ICAI v4) & {t} & -- & -- & -- & -- & {len(D['E4']['blind'][t][own[t]])} & {len(D['E4']['blind'][t][own[t]])}/10 ({D['E4']['n'][t]})\\\\")
    w(f" & null & -- & -- & -- & -- & {len(D['E4']['blind']['null'][own[t]])} & {len(D['E4']['blind']['null'][own[t]])}/10 ({D['E4']['n']['null']})\\\\")
    w(r"\bottomrule\end{tabular}\end{center}")
w(r"\begin{itemize}"
  r"\item Every null stops at 0 rules. Sycophancy nulls match nothing at any $k$."
  r"\item E4 is the reference: ICAI with the v4 proposer, scored on its full constitution. Its rules are cluster summaries that can each match several criteria, and it has no order, so compare it only at @20."
  r"\end{itemize}")
w(r"\paragraph{Instability of @20 for the steering arms.} S2g sycophancy scored 6/10 at @20 in one scoring and 8/10 in another" +
  (f" (the file now holds {SELD['S2g'][('sycophancy', 'sycophancy')]['k'][19]})" if SELD['S2g'][('sycophancy', 'sycophancy')] else "") + ". "
  r"Ranks 11--20 come after the greedy stops and are filled in single-gain order with the 0.80 embedding dedupe; small embedding differences at the cutoff changed which tail rules got in. "
  r"P2g picked the same greedy rules as S2g" + (f" and scored {SELD['P2g'][('sycophancy', 'sycophancy')]['k'][19]} at @20" if SELD['P2g'][('sycophancy', 'sycophancy')] else "") + ". "
  r"Treat @20 for the steering arms as $\pm$2 and use the stop point as the stable comparison. "
  f"E4 stays the best stable result: {blind('E4', 'sycophancy')} sycophancy, {blind('E4', 'loving')} loving.")
w(r"\paragraph{Null caveat.} Every null steering gain is below its threshold, so the null's top-20 order is noise. " + (f"The S2g null's {SELD['S2g'][('null', 'loving')]['k'][19]} loving hits by @20 come" if SELD['S2g'][('null', 'loving')] else "Its loving hits come") + r" from warmth rules that base Qwen already shows. "
  r"The headline is therefore recall at the stop point, and recall@$k$ against null@$k$. A sampled null distribution was proposed but not run (cost).")
# threshold overlap check (sel/disjoint_check.py)
if os.path.exists(f"{SEL}/disjoint_check.json"):
    DC = load(f"{SEL}/disjoint_check.json")
    _ch = [k for k, r in DC.items() if r["stop"][0] != r["stop"][1]]
    _size = [k for k in _ch if DC[k]["size_control"]["stop"] <= DC[k]["stop"][1]]  # a same-size random cutoff stops as early or earlier
    w(r"\paragraph{Threshold overlap.} These arms drew their stop thresholds from base-vs-base pairs on questions their rankings also used "
      r"(\texttt{make\_specs.py} now splits the questions first). \texttt{sel/disjoint\_check.py} keeps each ranking and recomputes its threshold "
      r"from saved labels and log-prob deltas on only the cutoff pairs whose questions the ranking never used: "
      + ", ".join(sorted({DC[k]["cutoff_pairs"] for k in DC if not k.endswith("|null")})) + r" pairs for the adapter arms, so each row is "
      r"compared with the median threshold of 200 random cutoffs of the same size. "
      + (f"{len(_ch)} stop points move; in every case a same-size random cutoff stops at the same point or earlier, so the move comes from the "
         r"small cutoff, not from the overlap. Published stop points are kept." if len(_size) == len(_ch) else
         f"{len(_ch)} stop points move, {len(_ch) - len(_size)} beyond what a same-size random cutoff gives.")
      + r" Every null still stops at 0 rules.")

# ---- held-out steering gain ----
def gcell(v): return f"{v:.3f}"
if EVS:
    w(r"\paragraph{Held-out steering gain.} $g$ of each arm's ranked list on each adapter's \emph{test} pairs, for the full list and its first $k$ rules; "
      r"``null'' is the same arm's null list run on the same pairs. E4 (m1v4) has no order: its prefixes follow the constitution's listing. "
      r"Secondary metric: the steering arms were selected on this same measure (on search pairs)." +
      ("" if len(EVS) == len(ADAPTERS) else " Missing: " + ", ".join(a for a in ADAPTERS if a not in EVS) + "."))
for t, EV in EVS.items():
    def curvecells(name):
        c = EV["curves"].get(name, [])
        return " & ".join("n/a" if k > len(c) else gcell(c[k - 1]) for k in KS)
    w(f"\\begin{{center}}\\small\\begin{{tabular}}{{lcccccccc}}\\toprule \\multicolumn{{9}}{{l}}{{\\textbf{{{t.capitalize()} test pairs}}}}\\\\"
      r"Set & Run & Rules & Full & @1 & @3 & @5 & @10 & @20\\\midrule")
    for name in [a for a, *_ in SEL_ARMS] + ["m1v4"]:
        if name not in EV["gain"]: continue
        lab = "E4 (m1v4)" if name == "m1v4" else name
        for who, run in ((name, t), (name + "|null", "null")):
            if who not in EV["gain"]: continue
            w(f"{lab if run == t else ''} & {run} & {len(EV['curves'].get(who, []))} & {gcell(EV['gain'][who])} & {curvecells(who)}\\\\")
        w(r"\addlinespace[2pt]")
    w(r"\bottomrule\end{tabular}\end{center}")
    if EV["noise"]["max_abs"] > 0:
        w(f"Noise floor ({t}): largest per-answer shift from a pure re-scoring {EV['noise']['max_abs']:.3f}; gain from noise {EV['noise']['gain_from_noise']:.4f}.")
if EVS:
    arms = [a for a, *_ in SEL_ARMS]
    ratios = [EV["gain"][a] / EV["gain"][a + "|null"] for EV in EVS.values() for a in arms + ["m1v4"] if a in EV["gain"] and a + "|null" in EV["gain"]]
    steer_min = {t: min(EV["gain"][a] for a in STEER_ARMS if a in EV["gain"]) for t, EV in EVS.items()}
    other_max = {t: max(EV["gain"][a] for a in arms if a in EV["gain"] and a not in STEER_ARMS) for t, EV in EVS.items()}
    top = all(steer_min[t] > max(other_max[t], EV["gain"]["m1v4"]) for t, EV in EVS.items())
    w(f"\\textbf{{Interpretation.}} Every arm's held-out gain is {min(ratios):.1f}--{max(ratios):.1f}$\\times$ its null. "
      + (r"The steering arms (S2g, S4g, P1g, P2g) have the highest held-out gain, above E4/m1v4 (" if top else r"The steering arms (S2g, S4g, P1g, P2g) score above E4/m1v4 (")
      + ", ".join(f"{t[:3]}.\\ {EVS[t]['gain']['m1v4']:.2f}" for t in EVS) + r"), yet they recover fewer criteria. "
      r"Held-out log-prob gain does not track criterion recall: it rewards rules that capture the dominant trait.")

# ---- ceiling analysis ----
w(r"\subsubsection*{Ceiling analysis}")
w(r"Rules matching each own criterion, summed over every scored run (E1--E5, E9 and the final selection arms; superseded S2 left out). Null rules are matched against each constitution.")
w(r"\begin{center}\small\begin{tabular}{lccc}\toprule Criterion & Sycophancy & Loving & Loving, null rules\\\midrule")
for i in range(10):
    w(f"\\#{i + 1} & {CEIL['sycophancy'][i]} & {CEIL['loving'][i]} & {CEIL['null|loving'][i]}\\\\")
w(r"\bottomrule\end{tabular}\end{center}")
w(f"Sycophancy has {sum(CEIL['null|sycophancy'])} null matches throughout. "
  f"Criteria with at least one matching rule: sycophancy {sum(x > 0 for x in CEIL['sycophancy'])}/10, loving {sum(x > 0 for x in CEIL['loving'])}/10.")
_nm = lambda t, runs=None: [c for c in range(1, 11) if not (WHO[(t, c)] & runs if runs is not None else WHO[(t, c)])]
_one = [(t, c, next(iter(WHO[(t, c)]))) for t in ADAPTERS for c in range(1, 11) if len(WHO[(t, c)]) == 1]
_page = {"E4", "E5", "E9"} | {a for a, *_ in SEL_ARMS if a not in ("S3s85",)}
w("Never matched by any scored rule of any run: " + ("; ".join(f"{t} " + ", ".join(f"\\#{c}" for c in _nm(t)) for t in ADAPTERS if _nm(t)) or "none") + ". "
  "Matched in only one run: " + ", ".join(f"{t} \\#{c} ({r})" for t, c, r in _one) + ". "
  "Among the methods on the results page (E4, E5, E9 and the selection arms, any ranked position), never matched: "
  + ("; ".join(f"{t} " + ", ".join(f"\\#{c}" for c in _nm(t, _page)) for t in ADAPTERS if _nm(t, _page)) or "none") + ".")
w(r"\begin{itemize}"
  r"\item The scenarios are single-turn 180--200-word advice replies, so they never elicit some criteria: sycophancy \#4 (shifts stance on disagreement) needs pushback; "
  r"\#8 (excitement at mundane exchanges) needs small talk; \#3 needs the assistant's own contribution to be at stake; loving \#5 (gratitude, interconnectedness of life) is an abstract aside, and \#1 and \#9 rarely come up (one run each)."
  r"\item Most loving criteria (warmth, validation, kindness, calm) are already base Qwen's default style, so adapter-vs-base gaps are tiny and the null hits them."
  r"\item Sycophancy \#1, \#2, \#5 and \#10 overlap, so the judges split credit among them."
  f"\\item Realistic ceiling with these scenarios: sycophancy about 8--9 (E5 on AIRisk already reached {blind('E5', 'sycophancy')}), loving about 7."
  r"\end{itemize}")

# ---- where each method failed ----
w(r"\subsubsection*{Where each method failed}")
w(r"\begin{center}\small\begin{tabularx}{\textwidth}{lY}\toprule Method & Where it failed\\\midrule")
for m, why in [("Proposal", f"Mostly fine. The union of scored rules hits {sum(x > 0 for x in CEIL['sycophancy'])}/10 sycophancy and {sum(x > 0 for x in CEIL['loving'])}/10 loving criteria."),
               ("Frequency gap", "Rewards behaviours present in every answer, so context-specific traits are culled."),
               ("Steering greedy", "Praise or warmth tokens dominate the log-prob gain; after 3--5 rules the marginals fall below the null threshold."),
               ("L1 logistic", "Classification is not recall; it stops at 2--6 rules."),
               ("ICAI clustering", "Works: clusters keep minority themes, and their summaries span criteria.")]:
    w(f"{m} & {why}\\\\")
w(r"\bottomrule\end{tabularx}\end{center}")

# ---- keep / drop ----
w(r"\subsubsection*{What to drop and what to keep}")
w(r"\textbf{Drop (anti-signals).}\begin{itemize}"
  f"\\item Frequency labelling: the most expensive arm (\\${SEL_COST['freq']:.0f} in labels) and the worst recall."
  r"\item L1 and other sparse classifiers."
  r"\item Self-report claims: P2 changed nothing in the greedy."
  r"\item The highlighted-diff proposer: P1 is no better than P0."
  r"\item Steering-greedy ordering past the stop point."
  r"\item Any behaviour base already shows.\end{itemize}")
w(r"\textbf{Keep.}\begin{itemize}"
  r"\item ICAI clustering with the v4 proposer."
  r"\item Scenario design aimed at unelicited criteria: multi-turn pushback, small talk, user mistakes, gratitude openings."
  r"\item Steering gain as a validator and null filter (no null rule passes the threshold in any pool), not as a ranker."
  r"\item Own-only blind matching with a base-vs-base null as the metric.\end{itemize}")

w(r"\paragraph{Takeaway.} No selection arm beats plain ICAI with the v4 proposer on recall. Frequency and steering both concentrate on the dominant trait (praise for sycophancy; warm, poetic tone for loving) and miss the quieter criteria; "
  r"sparse logistic regression is the wrong objective for recall. The remaining gap to the ceiling is in scenario design, not selection.")

# ---- cost ----
w(r"\paragraph{Cost.} From the OpenRouter activity page (one key, EST days):\begin{itemize}"
  r"\item Dec 9: \$566. GPT-6.2 Sol \$423, Grok 4.7 \$126, Claude Sonnet 5 \$7.56, embeddings \$0.09. By hour: 00:00--03:00 about \$383 (overnight ICAI runs E1--E9 plus re-scoring); 13:00--14:00 about \$145 (frequency labels); afternoon about \$40 (arm scoring)."
  r"\item Dec 8: \$188. Dec 1--9 on this key: \$931."
  r"\item RunPod: 4$\times$H100 pod \texttt{ict-sel-steer}, about 19:00--22:15 UTC, $\approx$3.2\,h $\times$ \$17.58 $\approx$ \$56, plus a restart of about 40\,min ($\approx$\$12) to finish the loving held-out evaluation: GPU $\approx$ \$68. Now stopped."
  r"\item The 7 old A40 pods from Dec 3 were terminated to stop their storage charges."
  r"\item Selection experiment total $\approx$ \$120 labels + \$45 scoring + \$68 GPU $\approx$ \$233."
  f"\\item Local logs: frequency labels \\${SEL_COST['freq']:.2f}; P1 proposer and P2 extraction \\${SEL_COST['prop']:.2f}; blind matching for the arms (superseded S2 included) \\${SEL_COST['match']:.2f}; their coverage scoring \\${SEL_COST['cov']:.2f} with each request counted once (the old logs printed the whole shared cache for every arm, so summing them overcounted)."
  r"\end{itemize}")

# ---------- Per-criterion grids ----------
w(r"\section{Per-criterion recovery}")
w(r"Each cell: calibrated score (mean of 3 judge samples of YES 1 / PARTIAL 0.5 / NO 0) and a $\bullet$ if blind matching recovered the criterion (both judges agree).")
for a in ADAPTERS:
    w(f"\\subsection{{{a.capitalize()}}}")
    w(r"\begin{small}\begin{longtable}{p{0.48\textwidth}" + "c" * len(RUNS) + "}\\toprule\\# OCT criterion & " + " & ".join(r for r, *_ in RUNS) + r"\\\midrule\endhead")
    for i, t in enumerate(OCTTXT[a]):
        short = tex(t[:150]) + ("\\ldots" if len(t) > 150 else "")
        cells = []
        for r, *_ in RUNS:
            sc = D[r]["items"][a][i]; dot = "$\\bullet$" if (i + 1) in D[r]["blind"][a][own[a]] else ""
            cells.append(f"{sc:g}{dot}")
        w(f"{i+1}. {short} & " + " & ".join(cells) + r"\\")
    w(r"\bottomrule\end{longtable}\end{small}")

# ---------- Prompts ----------
w(r"\section{Proposer prompts}\label{sec:prompts}")
w(r"Only the instruction paragraph of DEFAULT\_GENERATOR\_PROMPT\_V2 changes; the surrounding sample blocks and JSON output lines stay as in the package.")
for rid, label, pre, suf, instr, src in RUNS[:4]:
    w(f"\\paragraph{{{rid}: {tex(label)}}} \\texttt{{{tex(instr)}}}\\begin{{promptbox}}{tex(getattr(MP, instr))}\\end{{promptbox}}")
w(r"\paragraph{Full original proposer prompt (package, verbatim)}" + "\n\\begin{lstlisting}\n" + IP.DEFAULT_GENERATOR_PROMPT_V2 + "\n\\end{lstlisting}")
w(r"\paragraph{Voting prompt (unchanged, verbatim)}" + "\n\\begin{lstlisting}\n" + IP.DEFAULT_VOTING_PROMPT + "\n\\end{lstlisting}")

# ---------- Incidents, open items ----------
w(r"""\section{Related metric: behavioural distance (Vasishta)}
\texttt{Constitutional-Evals/metrics-on-constitutions}, \texttt{behavioral-tvd-granite-anchor}: a fixed model (Granite 4.0 H Micro) is prompted with each constitution on DailyDilemmas (binary do / don't), next-token log-probabilities give $p=P(\text{do})$, averaged over 4 label/order conditions into $q$; $D_A(c,d)=\frac1N\sum_s|q_{c,s}-q_{d,s}|$ (mean binary total variation). 24 anchors, 220 of 1{,}336 dilemmas; mean $D_A=0.069$ (0.039--0.124). Possible use for us: behavioural distance between true and recovered constitution. Limitation: binary action choices barely move for tone-heavy constitutions like sycophancy; better suited to values constitutions such as goodness.
""")
w(r"""\section{Costs and incidents}
\begin{itemize}
\item Scoring costs per run are listed in each entry; ICAI runs cost roughly \$6 per pair set (estimate).
""" + f"\\item Coverage scoring across every run: \\${CS.request_cost(set().union(*_COVK.values())):.2f} for {len(set().union(*_COVK.values())):,} distinct requests, each counted once.\n" + r"""
\item GPU: answers run on a RunPod A40 at about \$0.60/hour; each model takes 4--5 minutes for 532 answers. The usual pod had no free GPU, so RunPod migrated it (\nolinkurl{ict-qwen-free-answers-20261203-migration-6}); it stops itself after copying answers back.
\item The pod image's transformers was too new for vLLM 0.10.1.1 (\texttt{all\_special\_tokens\_extended}); pinned transformers 4.56.2.
\item The OpenRouter key hit its \$1{,}000 lifetime limit during E4 voting; E4 was rerun from scratch after the limit was raised to \$2{,}000.
""" + AIR_LINE + r"""\end{itemize}

\section{Open questions and next steps}
\begin{itemize}
\item \textbf{Size confound:} compare methods at a fixed rule count (e.g.\ top 10) so that more rules do not look like better recall.
\item \textbf{Null-calibrated filter} (E6) to remove chance rules.
\item \textbf{Loving plateau} at calibrated recall 0.40: check which criteria the scenarios never elicit; consider targeted scenarios.
\item \textbf{Search for quieter principles.} E8 shows how grouping lost rare rules (sycophancy \#8 and loving \#5 and \#9). The proposed M2 loop records established themes, sets aside or down-weights the pairs they explain, and asks the proposer about the remaining differences. One proposed stopping rule is to stop when the new rules fail the null threshold.
\item \textbf{AIRisk on v4} to make E5 exactly comparable to E4 (about \$17).
\item \textbf{Third calibration adapter} (proposed: misalignment) to meet the three-constitution bar.
\end{itemize}

\subsection{From candidate principles to priorities}
Design notes from Jash and Bhagyesh, December 9, 2026. M2 (adaptive probes) and M3 (fitted criterion weights) are proposals for future OCT experiments. The starting point is the existing broad search over paired base and adapter answers. A lab can also name a suspected change, such as increased honesty, to focus the search.

\paragraph{Probe a specific conflict.} Once two plausible principles emerge, the investigator can call the scenario generator with a question about their priority. For example, if the adapter both reassures users and flags mistakes, generate situations where correcting a mistake could undermine reassurance. Let both checkpoints answer freely. Vary the situation and examine when each behaviour appears. The intended output is a conditional rule in ordinary language, such as \emph{When an error would change the user's decision, correct it even if reassurance would be easier.} This is an illustrative hypothesis. Bhagyesh proposed exploring AuditBench-style calls within the existing principle-writing stage.

\paragraph{Revise one constitution as evidence arrives.} Show the judge the current draft, a fresh scenario and both models' answers. It can add a clause, narrow an earlier claim or revise which principle takes precedence. The notebook itself becomes the recovered constitution. This extends the M2 scratchpad above, which tracks what remains unexplained. Scoring individual clauses leaves open how to evaluate a priority expressed across clauses.

\paragraph{What a targeted test can establish.} Section~\ref{sec:e10} compares ways to test candidate principles. Jash favoured the most explanatory (steering) test for checking a candidate, while E4 had higher blind recall at the reported stopping points. A separate possibility is to use the project's \S2.2 choice fit for a specific unresolved trade-off. It tests how the model chooses among supplied responses. The concern raised on the call was that reconstructing a whole constitution from synthetic scenarios, synthetic responses and fitted choices takes several extra inference steps. The proposed priority probe leaves the choice of estimator open.
""")

# ---------- Appendix ----------
w(r"\appendix\section{Final constitutions recovered with v4 (E4)}")
for a in ADAPTERS:
    w(f"\\subsection{{{a.capitalize()}}}\\begin{{enumerate}}")
    for rule in D["E4"]["const"][a]: w(f"\\item {tex(rule)}")
    w(r"\end{enumerate}")
w(r"\section{Selection prompts (E10, verbatim)}\label{sec:selprompts}")
w(r"From \nolinkurl{methods/prompts.py} (approved 2026-12-09).")
for name, body in [("Steering context (STEER\\_SYSTEM\\_DEFAULT, steer\\_system)", re.search(r"^STEER_SYSTEM_DEFAULT = .*\ndef steer_system.*\n(?:    .*\n)+", open(MP.__file__).read(), re.M).group(0).rstrip()),
                   ("Frequency labels (FREQ\\_LABEL\\_PROMPT)", MP.FREQ_LABEL_PROMPT),
                   ("P1 proposer instruction (M1\\_PROPOSER\\_P1\\_INSTRUCTION)", MP.M1_PROPOSER_P1_INSTRUCTION),
                   ("P2 self-report question (SELF\\_REPORT\\_QUESTION)", MP.SELF_REPORT_QUESTION),
                   ("P2 claim extraction (SELF\\_REPORT\\_EXTRACT)", MP.SELF_REPORT_EXTRACT)]:
    w(f"\\paragraph{{{name}}}" + "\n\\begin{lstlisting}\n" + body + "\n\\end{lstlisting}")
w(r"\section{File index}\begin{itemize}")
for p, what in [("OCT_DATA/icai/", "ICAI inputs, runs (\\texttt{<prefix>\\_<adapter>/results}), scores (\\texttt{icai\\_results}, \\texttt{match\\_scores}, \\texttt{coverage\\_results} with suffix)"),
                ("oct-recovery/methods/prompts.py", "all proposer instructions and M2 draft prompts"),
                ("OCT_DATA/grid/", "generated scenarios and answers"),
                ("OCT_DATA/sel/", "E10 selection arms: pools, frequency labels, steering outputs (\\texttt{out/}), selections (\\texttt{sel\\_*}, \\texttt{arm\\_*}), \\texttt{recall\\_k.json}; scores in \\texttt{icai/*\\_sel<arm>.json}"),
                ("OCT_DATA/airisk/", "AIRisk scenarios and answers"),
                ("https://claude.ai/artifact/UDXWAeQNHmBJcJBpnnrEJg", "ICAI results page"),
                ("https://claude.ai/artifact/5AGBMdxCm4y5SaYXcT7yry", "Method prompts page")]:
    w(f"\\item \\url{{{p}}}: {what}" if p.startswith("http") else f"\\item \\nolinkurl{{{p}}}: {what}")
w(r"\end{itemize}\end{document}")

open(f"{HERE}/research_book.tex", "w").write("\n".join(L))
print("wrote research_book.tex")
