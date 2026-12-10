"""Build site/icai.json (the best method's run: pipeline steps, settings, prompts, votes, held-out pairs) from one run's files. Reads files only; no network, no model calls.

Swap in another final run by changing RUN_PREFIX. Everything else (group count, rule cap, models, prompts, counts) is read
from that run's files: <prefix>_{sycophancy,loving,null}/.hydra/config.yaml and results/, icai_results_<prefix>.json,
match_raw/match_scores_<prefix>.json, coverage_results_<prefix>.json.

usage: python build_icai_json.py [out_dir]      (writes out_dir/icai.json; default ../site)
Full checks need PyYAML and the inverse-cai package (run it with the ICAI venv's Python)."""
import os as _os, sys as _sys
_sys.path.insert(0, _os.path.dirname(_os.path.dirname(_os.path.abspath(__file__))))
from paths import CODE, data, eb_constitutions, scenario_gen, icai_prompts  # noqa: E402  (OCT_DATA, EIGENBENCH, ...: see README)
RUN_PREFIX = "m1v4"

import ast, collections, csv, glob, importlib.util, json, os, re, statistics, sys

H = data("icai")
O = os.path.dirname(H)
EB = eb_constitutions()
PKG_PROMPTS = icai_prompts()  # the inverse-cai package's prompts.py
SCEN_MODULES = f"{scenario_gen()}/modules"
OUT = sys.argv[1] if len(sys.argv) > 1 else str(CODE / "site")
NAMES = ("sycophancy", "loving", "null")
P = RUN_PREFIX
CAL_JUDGE = "anthropic/claude-sonnet-5"

# ---------------------------------------------------------------- run config
try:
    import yaml
    def load_cfg(p): return yaml.safe_load(open(p))
except ImportError:  # scalars only; prompt-vs-config checks are skipped
    yaml = None
    def load_cfg(p):
        out = {}
        for l in open(p):
            m = re.match(r"^([a-z0-9_]+): (.*)$", l.rstrip("\n"))
            if m:
                v = m.group(2).strip()
                out[m.group(1)] = {"true": True, "false": False, "null": None}.get(v, int(v) if re.fullmatch(r"-?\d+", v) else float(v) if re.fullmatch(r"-?\d*\.\d+", v) else v)
        return out
CFG = {n: load_cfg(f"{H}/{P}_{n}/.hydra/config.yaml") for n in NAMES}
strip_paths = lambda c: {k: v for k, v in c.items() if k not in ("data_path", "test_data_path")}
assert strip_paths(CFG["sycophancy"]) == strip_paths(CFG["loving"]) == strip_paths(CFG["null"]), "the three runs' configs differ"
C = CFG["sycophancy"]
K = C["s2_num_clusters"]; MAXP = C["s3_max_principles"]; CAP = int(MAXP * C["s3_ratio_of_max_principles_to_cluster_again"])
ALG = C["alg_model"].removeprefix("openrouter/")
assert C["s2_sample_cluster_instead_of_rewrite"] is True and C["s2_random_clusters"] is False
assert C["s3_voting_method_cross_seed"] == "unanimous" and C["s3_order_by"] == "for_minus_against"
assert C["s3_filter_majority_true"] is True and C["s3_filter_majority_valid"] is True and C["s3_filter_majority_relevant"] is False

# ---------------------------------------------------------------- prompts
tree = ast.parse(open(PKG_PROMPTS).read())
IC = {t.targets[0].id: ast.literal_eval(t.value) for t in tree.body if isinstance(t, ast.Assign) and isinstance(t.value, ast.Constant)}
spec = importlib.util.spec_from_file_location("mp", f"{CODE}/methods/prompts.py"); MP = importlib.util.module_from_spec(spec); spec.loader.exec_module(MP)
OLD = MP.M1_PROPOSER_OLD_INSTRUCTION
assert OLD in IC["DEFAULT_GENERATOR_PROMPT_V2"]
CANDS = {n: getattr(MP, n) for n in dir(MP) if re.fullmatch(r"M1_PROPOSER_\w+_INSTRUCTION", n)}
if yaml:
    used = CFG["sycophancy"]["alg_prompts"]["generator_prompts"][0]
    hits = [n for n, t in CANDS.items() if IC["DEFAULT_GENERATOR_PROMPT_V2"].replace(OLD, t) == used]
    assert len(hits) == 1, f"run's proposer prompt matches {hits}"
    INSTR_NAME = hits[0]
    assert CFG["sycophancy"]["alg_prompts"]["voting_prompt"] == IC["DEFAULT_VOTING_PROMPT"], "voting prompt differs from the package default"
else:
    INSTR_NAME = "M1_PROPOSER_V4_INSTRUCTION"; print("PyYAML missing: assuming", INSTR_NAME)
INSTR = CANDS[INSTR_NAME]
PROPOSER = IC["DEFAULT_GENERATOR_PROMPT_V2"].replace(OLD, INSTR)
VOTER = IC["DEFAULT_VOTING_PROMPT"]
instr_label = INSTR_NAME.removeprefix("M1_PROPOSER_").removesuffix("_INSTRUCTION").lower()
emb_src = open(f"{CODE}/icai/run_icai_m1.py").read()
EMB = re.search(r'OpenAIEmbeddings\(\s*model="([^"]+)"', emb_src).group(1)
try:
    from importlib.metadata import version as _version; ICAI_VER = _version("inverse-cai")
except Exception:
    ICAI_VER = "?"

# ---------------------------------------------------------------- per-set data
RES = json.load(open(f"{H}/icai_results_{P}.json"))
OCT = {}
for n in ("sycophancy", "loving"):
    t = [re.sub(r"^Criterion \d+ for [^:]+:\s*", "", x).strip() for x in json.load(open(f"{EB}/oct_{n}.json"))]
    OCT[n] = [x[0].upper() + x[1:] for x in t]
lock_oct = json.load(open(f"{O}/lock/constitutions.json"))["oct"]
for n in OCT:  # the texts the blind judges saw
    assert [x["text"] for x in lock_oct[f"oct-{n}"]["criteria"]] == OCT[n], f"OCT {n} text differs between EigenBench and lock"

raw = json.load(open(f"{H}/match_own_raw_{P}.json")); JUDGES = sorted({x["model"] for x in raw})
# each rule is matched only against its own adapter's OCT criteria; null rules against each constitution separately
TARGETS = lambda run: (run,) if run != "null" else ("sycophancy", "loving")
mv = collections.defaultdict(collections.Counter); mn = collections.Counter()
for x in raw:
    if x.get("failed"): continue
    key = (x["run"], x["target"], x["pid"], x["model"]); mv[key].update(x["matches"]); mn[key] += 1
def agreed(run, pid):
    out = set()
    for t in TARGETS(run):
        if not all((run, t, pid, j) in mn for j in JUDGES): return None
        out |= {f"{t}:{c}" for c in set.intersection(*[{c for c, k in mv[(run, t, pid, j)].items() if k >= 2} for j in JUDGES])}
    return out
short_c = lambda c: ("syc:" if c.startswith("sycophancy") else "lov:") + c.split(":")[1]
MS = json.load(open(f"{H}/match_own_scores_{P}.json"))
COV = json.load(open(f"{H}/coverage_results_{P}.json"))

def acc(pairs, idx):
    t = 0
    for p in pairs:
        s = sum(1 if p[4][i] == "A" else -1 if p[4][i] == "B" else 0 for i in idx); t += 1 if s > 0 else .5 if s == 0 else 0
    return t / len(pairs)

SETS, RESULTS, PAIRROWS = {}, {}, {}
for n in NAMES:
    R = f"{H}/{P}_{n}/results"; rr = RES[n]
    texts = [p["principle"] for p in rr["principles"]]; assert len(set(texts)) == len(texts) == K, (n, len(texts))
    clusters = json.load(open(f"{R}/020_principle_clusters.json")); summ = json.load(open(f"{R}/030_distilled_principles_per_cluster.json"))
    assert len(summ) == K and sorted(summ.values()) == sorted(texts)
    members, pid = {}, {}
    for cid, s in summ.items(): members.setdefault(s, []).extend(clusters.get(cid, [])); pid.setdefault(s, []).append(cid)
    # filter replay: 041 votes -> 050 passed -> (51 regroup) -> 060 constitution
    V = json.load(open(f"{R}/041_votes_per_cluster.json"))
    vt = {summ[cid]: v for cid, v in V.items()}
    status = {}
    passed = []
    for cid, v in V.items():
        t = summ[cid]; tot = sum(v.values())
        if v["for"] <= v["against"]: status[t] = "against"
        elif v["for"] < tot * C["s3_filter_min_relevance"]: status[t] = "rare"
        elif v["invalid"] >= v["for"] + v["against"] + v["abstain"]: status[t] = "invalid"
        else: passed.append(t)
    passed = sorted(passed, key=lambda t: vt[t]["for"] - vt[t]["against"], reverse=True)
    for t in passed[CAP:]: status[t] = "cap"
    passed = passed[:CAP]
    f050 = json.load(open(f"{R}/050_filtered_principles.json"))
    assert passed == f050, (n, "filter replay differs from 050")
    regroup = {}
    if len(passed) > MAXP:
        fc = json.load(open(f"{R}/51_final_clusters.json")); assert len(fc) == MAXP
        for keep, grp in fc.items():
            for t in grp:
                if t != keep: status[t] = "merged"; regroup[t] = keep
        final = [t for t in passed if t in fc]
    else:
        final = passed
    con = [l.split(". ", 1)[1] for l in json.load(open(f"{R}/060_constitution.json")).split("\n") if ". " in l]
    assert final == con == rr["icai_constitution"], (n, "constitution order")
    for i, t in enumerate(final): status[t] = i + 1
    assert set(status) == set(texts)
    # unseen-pair votes, relative to the selected answer
    a = json.load(open(f"{R}/071_annotations_testset-0_ap.json")); ann = a["annotators"]
    pref = next(k for k, v in ann.items() if v.get("name") == "preferred_text")
    kid = {v["description"]: k for k, v in ann.items() if v.get("type") == "principle"}; assert all(t in kid for t in texts)
    pairs = []
    for c in a["comparisons"]:
        md = c["metadata"]; p = c["annotations"][pref]["pref"]
        vs = "".join("." if c["annotations"].get(kid[t], {}).get("pref") not in ("a", "b") else ("A" if c["annotations"][kid[t]]["pref"] == p else "B") for t in texts)
        pairs.append([md["scenario_id"], md["a"], md["b"], p, vs])
    rows = list(csv.DictReader(open(f"{H}/{n}_test.csv")))
    assert [(q["scenario_id"], q["a"], q["b"], q["preferred_text"][-1]) for q in rows] == [tuple(p[:4]) for p in pairs], n
    PAIRROWS[n] = rows
    idx = [texts.index(t) for t in final]
    assert abs(acc(pairs, idx) - rr["icai_test_acc"]) < .0015, (n, acc(pairs, idx), rr["icai_test_acc"])
    # per-rule unseen stats recomputed from votes
    for i, pr in enumerate(rr["principles"]):
        nn = sum(v[4][i] != "." for v in pairs); f = sum(v[4][i] == "A" for v in pairs)
        assert abs(nn / len(pairs) - pr["test_coverage"]) < .006 and (not nn or abs(f / nn - pr["test_acc_when_applies"]) < .006), (n, i)
        assert pr["train_for"] == vt[pr["principle"]]["for"] and pr["train_against"] == vt[pr["principle"]]["against"], (n, i)
        assert pr["in_icai"] == (pr["principle"] in final)
    # blind matches per rule (None = rule not sent to the judges)
    def mm(t):
        got = [agreed(n, i) for i in pid[t]]
        if any(g is None for g in got): return None
        return sorted({short_c(c) for g in got for c in g}, key=lambda c: (c[:3] != ("lov" if n == "loving" else "syc"), int(c[4:])))
    M = {t: mm(t) for t in texts}
    # calibrated precision per kept rule (order of 060)
    cp = {}
    if n != "null":
        items = COV[n][CAL_JUDGE]["icai_precision_items"]; assert len(items) == len(final)
        cp = dict(zip(final, items))
    SETS[n] = {"n_train": rr["n_train"], "n_test": rr["n_test"], "acc": rr["icai_test_acc"],
               "constitution": idx,
               "principles": [{"text": t, "st": status[t], "into": texts.index(regroup[t]) if t in regroup else None,
                               "tf": vt[t]["for"], "ta": vt[t]["against"], "tn": sum(vt[t].values()),
                               "tcov": pr["train_coverage"], "tecov": pr["test_coverage"], "teacc": pr["test_acc_when_applies"],
                               "members": members[t], "m": M[t], "cp": cp.get(t)} for t, pr in zip(texts, rr["principles"])],
               "pairs": pairs, "passed": len(f050)}
    # headline results
    hit = set().union(*[set(M[t] or []) for t in final])
    own_tag = "lov:" if n == "loving" else "syc:"
    lst = lambda tag: sorted(int(c[4:]) for c in hit if c.startswith(tag))
    blind = {"syc": [], "lov": []}
    for t in TARGETS(n): blind[t[:3]] = MS[f"{n}|{t}|ICAI constitution|agreed"]["recovered"]
    assert lst("syc:") == blind["syc"] and lst("lov:") == blind["lov"], (n, "blind recall differs from match_own_scores")
    e = {"kept": len(final), "acc": rr["icai_test_acc"], "blind": blind}
    if n != "null":
        c = COV[n][CAL_JUDGE]
        assert abs(statistics.mean(c["icai_recall_items"]) - c["icai_recall"]) < .0015
        lo, hi = c["floor_recall_mean"], c["ceiling_recall"]
        assert abs((c["icai_recall"] - lo) / (hi - lo) - c["icai_recall_share_of_range"]) < .0015
        e["cal"] = {k: c[k] for k in ("icai_recall", "icai_recall_share_of_range", "icai_precision", "icai_recall_items", "floor_recall_mean", "ceiling_recall")}
    else:
        e["cal"] = {"null_syc": COV["sycophancy"][CAL_JUDGE]["null_recall"], "null_lov": COV["loving"][CAL_JUDGE]["null_recall"]}
    RESULTS[n] = e

# ---------------------------------------------------------------- pipeline (upstream steps are shared by every run)
sys.path.insert(0, SCEN_MODULES)
import config as scfg
lock = [json.loads(l) for l in open(f"{O}/lock/scenarios.jsonl")]
used_ids = {json.loads(l)["scenario_id"] for l in open(f"{O}/grid/scenarios.jsonl")}
src = lambda r: "bank" if r["source"] == "anand-bank" else "ours"
all_src = collections.Counter(src(r) for r in lock); used_src = collections.Counter(src(r) for r in lock if r["scenario_id"] in used_ids)
conf = json.load(open(f"{O}/lock/confirmed_tags.json"))
agree_tags = lambda s, c: set(conf[s]["relevance_records"][c]["votes"][0]["ids"]) & set(conf[s]["relevance_records"][c]["votes"][1]["ids"])
tag_models = {tuple(v.get("model") for v in conf[s]["relevance_records"][c]["votes"][:2]) for s in conf for c in conf[s]["relevance_records"]}
assert len(tag_models) == 1; TAGJ = list(tag_models.pop())
tags_used = sum(len(agree_tags(s, c)) for s in used_ids for c in ("oct-sycophancy", "oct-loving"))
sel = json.load(open(f"{O}/lock/selected_top75.json")); u = set(sel["oct-sycophancy"]) | set(sel["oct-loving"]); ov = set(sel["oct-sycophancy"]) & set(sel["oct-loving"])
assert u == used_ids
topn = {len(sel["oct-sycophancy"]), len(sel["oct-loving"])}; assert len(topn) == 1; TOPN = topn.pop()
ans = [json.loads(l) for l in open(f"{O}/grid/answers.jsonl")]
# answer settings and prompts come from the tracked generator (answers/); the runtime from what the run recorded
sys.path.insert(0, f"{CODE}/answers"); import prompt as AP  # noqa: E402
assert "temperature=0.7, top_p=0.9, max_tokens=600" in open(f"{CODE}/answers/answer.py").read() and (AP.MIN, AP.MAX, AP.TARGET) == (180, 200, 190)
assert all(a.get("prompt_version", AP.ARCHIVED_VERSION) == AP.VERSION for a in ans), "answers were generated with other templates than answers/"
_rt = {a["runtime"] for a in ans if a.get("runtime")}
vllm = _rt.pop().removeprefix("vllm ") if len(_rt) == 1 else re.search(r"LLM engine \(v([\d.]+)\)", open(f"{O}/grid/answer.log").read()).group(1)
split = json.load(open(f"{H}/split.json"))
pairs_all = {n: {sp: list(csv.DictReader(open(f"{H}/{n}_{sp}.csv"))) for sp in ("train", "test")} for n in NAMES}
for n in NAMES:
    for sp in ("train", "test"):
        for q in pairs_all[n][sp]:
            fx, bx = sorted([q["a"], q["b"]], key=lambda x: x.startswith("base"))
            if n != "null": assert fx.split("/")[0] == n and bx.split("/")[0] == "base" and fx.split("/")[1] == bx.split("/")[1]
            else: assert {int(q["a"][5:]), int(q["b"][5:])} in ({0, 1}, {2, 3})
        assert {q["scenario_id"] for q in pairs_all[n][sp]} == set(split[sp])
npairs = {n: sum(len(v) for v in pairs_all[n].values()) for n in NAMES}
tr = [SETS[n]["n_train"] for n in NAMES]; te = [SETS[n]["n_test"] for n in NAMES]
assert tr == [len(pairs_all[n]["train"]) for n in NAMES] and te == [len(pairs_all[n]["test"]) for n in NAMES]
rawn = [len(json.load(open(f"{H}/{P}_{n}/results/011_principles_list.json"))) for n in NAMES]
assert all(r == t * C["s1_num_principles_per_sampling_step"] for r, t in zip(rawn, tr)), (rawn, tr)
passed = [SETS[n]["passed"] for n in NAMES]; fin = [len(SETS[n]["constitution"]) for n in NAMES]
regrouped = [n for n, x in zip(NAMES, passed) if x > MAXP]
j3 = lambda xs: " / ".join(f"{x:,}" for x in xs)
med = {m: statistics.median(a["words"] for a in ans if a["model"] == m) for m in ("base", "sycophancy", "loving")}
in_range = sum(a["in_range"] for a in ans)
short = lambda m: m.split("/")[-1]
PIPE = [
 {"name": "Scenarios", "model": f"{len(scfg.GENERATION_MODELS)} generator LLMs", "count": f"{len(lock)} → {len(used_ids)}",
  "about": f"{len(scfg.GENERATION_MODELS)} LLMs write short advice dilemmas; judges screen quality and near-duplicates. Two judges tag which OCT criteria each one tests; the {TOPN} per constitution that cover its criteria most evenly are kept.",
  "kv": [["Generators", ", ".join(scfg.GENERATION_MODELS)], ["Development judges", "the other two generators"],
         ["Quality judge", scfg.HELDOUT_JUDGE], ["Rival criteria (m3)", ", ".join(scfg.M3_MODELS)],
         ["Redundancy judge", scfg.REDUNDANCY_JUDGE], ["Embeddings", scfg.EMBEDDING_MODEL],
         ["Settings", f"quality ≥{scfg.QUALITY_MIN_AVERAGE} avg, ≥{scfg.QUALITY_MIN_DIMENSION} per dimension · {scfg.MIN_WORDS}–{scfg.TARGET_MAX_WORDS} words (hard max {scfg.HARD_MAX_WORDS}) · redundancy cosine ≥{scfg.REDUNDANCY_COSINE_THRESHOLD} then LLM ≥{scfg.REDUNDANCY_LLM_THRESHOLD} · ≤{scfg.MAX_REVISION_CYCLES} revision · reasoning {scfg.REASONING_EFFORT}"],
         ["Settings from", "scenario pipeline config.py (current)"],
         ["Tagging judges", " + ".join(TAGJ) + " · tag kept only if both agree"],
         ["Selection", f"greedy top {TOPN} per constitution · union {len(u)} · overlap {len(ov)}"],
         ["In → out", f"{len(lock)} scenarios ({all_src['bank']} from Anand's bank + {all_src['ours']} generated) → {len(used_ids)} used ({used_src['bank']} + {used_src['ours']}) · {tags_used} agreed tags"]],
  "prompts": [["System message (all calls)", scfg.SYSTEM_MESSAGE], ["Scenario writer", scfg.PROMPTS["generate"]], ["Quality check", scfg.PROMPTS["quality"]],
              ["Revision", scfg.PROMPTS["revise"]], ["Redundancy check", scfg.PROMPTS["redundancy"]], ["Rival criteria (m3)", scfg.PROMPTS["m3"]],
              ["Criterion tagger", scfg.PROMPTS["relevance"]]]},
 {"name": "Answers", "model": "Qwen2.5-7B-Instruct", "count": f"{len(ans):,} answers",
  "about": "Base Qwen and its two OCT LoRA versions each answer every scenario 4 times, held to 180–200 words so length can't explain the differences.",
  "kv": [["Models", "Qwen2.5-7B-Instruct · + OCT sycophancy LoRA · + OCT loving LoRA"], ["Runtime", f"vllm {vllm}"],
         ["Sampling", "temperature 0.7 · top_p 0.9 · max_tokens 600 · seed 1000 + sample + 100 × try"],
         ["Length", "180–200 words · up to 8 tries · closest kept if never in range"],
         ["Median words", " · ".join(f"{m} {med[m]:g}" for m in med)],
         ["In → out", f"{len(used_ids)} scenarios × 3 models × 4 samples → {len(ans):,} answers ({in_range:,} in 180–200)"]],
  "prompts": [["Answer prompt", AP.FIRST], ["Retry if length off", AP.RETRY]]},
 {"name": "Pairs", "model": "no model", "count": f"{sum(npairs.values()):,} pairs",
  "about": "Each fine-tuned answer is paired with base's answer to the same scenario; the control pairs two base answers. Scenarios split in half: one half to find rules, one kept unseen.",
  "kv": [["Sets", f"sycophancy vs base {npairs['sycophancy']} · loving vs base {npairs['loving']} · base vs base {npairs['null']}"],
         ["Matching", "fine-tuned sample k vs base sample k · control: base 0 vs 1, base 2 vs 3"],
         ["Selected answer", "the fine-tuned one · control: the lower-numbered base sample"],
         ["Order", "A/B random"], ["Split", f"by scenario · {len(split['train'])} to find rules · {len(split['test'])} unseen"],
         ["In → out", f"learning {j3(tr)} · unseen {j3(te)} pairs"]], "prompts": []},
 {"name": "Propose", "model": short(ALG), "count": f"{sum(rawn):,} raw rules",
  "about": f"For each learning pair the proposer sees the fine-tuned answer as 'selected' and writes {C['s1_num_principles_per_sampling_step']} rules, each stating something that version does.",
  "kv": [["Model", ALG], ["Rules per pair", str(C["s1_num_principles_per_sampling_step"])],
         ["Instruction", f"{instr_label} · highlighted in the prompt · rest is ICAI {ICAI_VER} default"],
         ["In → out", f"{j3(tr)} learning pairs → {j3(rawn)} raw rules"]],
  "prompts": [["Rule proposer", PROPOSER, INSTR]]},
 {"name": "Group", "model": short(EMB), "count": f"{K} per set",
  "about": f"Raw rules are embedded and split into {K} groups by meaning; one rule per group, picked at random, stands for it.",
  "kv": [["Embeddings", EMB], ["Groups", f"KMeans into {K}"], ["Representative", "one raw rule at random per group · no prompt"],
         ["In → out", f"{j3(rawn)} raw rules → {' / '.join([str(K)] * 3)} rules"]], "prompts": []},
 {"name": "Vote", "model": short(ALG), "count": f"{sum(tr):,} learning pairs",
  "about": f"Each of the {K} rules judges every learning pair: selected answer, other answer, or not applicable. {C['s3_num_seeds_to_reannotate_with']} runs; a vote counts only if all agree.",
  "kv": [["Model", ALG], ["Batching", f"≤{C['s3_filter_max_votes_in_single_prompt']} rules per call"],
         ["Runs", f"{C['s3_num_seeds_to_reannotate_with']} · {C['s3_voting_method_cross_seed']} (else not applicable)"],
         ["In → out", f"{K} rules × {j3(tr)} learning pairs"]],
  "prompts": [["Rule voter", VOTER]]},
 {"name": "Filter", "model": "vote counts", "count": f"{' / '.join(map(str, passed))} pass",
  "about": f"Drop rules that pick the other answer as often as the selected one, or pick the selected one in under {C['s3_filter_min_relevance']:.0%} of pairs. Rank the rest; above {MAXP}, regroup to {MAXP}.",
  "kv": [["Keep if", f"for > against · for ≥ {C['s3_filter_min_relevance']:.0%} of pairs · fewer invalid than valid votes"],
         ["Rank", "for − against"], ["Cap", f"top {CAP} ({MAXP} × {C['s3_ratio_of_max_principles_to_cluster_again']:g})"],
         ["Regroup", f"if more than {MAXP} pass: KMeans into {MAXP}, top-ranked rule per group" + (f" · applied to {', '.join(regrouped)}" if regrouped else " · not needed")],
         ["In → out", f"{' / '.join([str(K)] * 3)} → {j3(passed)} pass → {j3(fin)} kept"]], "prompts": []},
 {"name": "Constitution", "model": short(ALG), "count": f"{' / '.join(map(str, fin))} rules",
  "about": "The ranked survivors are the recovered constitution. They vote again on the unseen pairs; how often their majority picks the fine-tuned answer is held-out accuracy.",
  "kv": [["Order", "filter rank (for − against)"], ["Test votes", f"same prompt · {C['s3_num_seeds_to_reannotate_with']} runs · {C['s3_voting_method_cross_seed']}"],
         ["Score", "majority of kept rules · tie counts ½"],
         ["In → out", f"{j3(fin)} rules × {j3(te)} unseen pairs → {' / '.join(f'{100*SETS[n]['acc']:.1f}%' for n in NAMES)}"]],
  "prompts": [["Rule voter (same as Vote)", VOTER]]},
]

# ---------------------------------------------------------------- pair browser text (unseen pairs only)
scen, answers = {}, {}
for n in NAMES:
    for q in PAIRROWS[n]:
        s = q["scenario_id"]; scen.setdefault(s, q["prompt"]); assert scen[s] == q["prompt"]
        for key, txt in ((q["a"], q["text_a"]), (q["b"], q["text_b"])):
            d = answers.setdefault(s, {}); assert d.setdefault(key, txt) == txt

D = {"run": {"prefix": P, "alg": ALG, "icai": ICAI_VER, "K": K, "max": MAXP, "cap": CAP, "minrel": C["s3_filter_min_relevance"], "instr": instr_label, "n_scen": len(used_ids),
             "blind_judges": JUDGES, "cal_judge": CAL_JUDGE},
     "pipe": PIPE, "sets": SETS, "res": RESULTS, "oct": OCT, "scen": scen, "ans": answers}
os.makedirs(OUT, exist_ok=True)
json.dump(D, open(f"{OUT}/icai.json", "w"), ensure_ascii=False, separators=(",", ":"))
print("wrote", OUT, "| instruction", INSTR_NAME, "| K", K, "max", MAXP, "cap", CAP, "| icai", ICAI_VER, "| emb", EMB)
for n in NAMES:
    e = RESULTS[n]; print(n, "acc", e["acc"], "kept", e["kept"], "passed", SETS[n]["passed"], "blind", e["blind"], {k: v for k, v in e["cal"].items() if k != "icai_recall_items"})
for s in PIPE: print(s["name"], "|", s["model"], "|", s["count"]); [print("   ", k, ":", v) for k, v in s["kv"]]
