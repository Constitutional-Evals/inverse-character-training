# Constitutional recovery on OCT persona adapters

Can we write down the constitution a model was fine-tuned on, just by comparing its answers with the original
model's? This folder runs that test on two OCT persona LoRAs whose 10-principle constitutions we know
(`maius/qwen-2.5-7b-it-personas`, `sycophancy/` and `loving/`, on Qwen2.5-7B-Instruct). The control compares the original model with itself, so it has nothing to find.

**Scope.** The step that writes principles never sees the true constitutions, but the question set did: `lock/` tagged
every candidate question against the true criteria, and `lock/select_top.py` picked the 133 so that every principle has
questions where it can show. The main results are therefore recovery on *target-informed* scenarios. Claiming recovery
from the two models alone needs a question set selected without the true criteria. The one such run here is E5, on 133
randomly sampled AIRisk dilemmas.

Results page: https://claude.ai/artifact/UDXWAeQNHmBJcJBpnnrEJg (built from `site/`). The full write-up is `book/research_book.tex`.

## Results

Recall counts the original principles (out of 10) that at least one recovered principle matches. A match needs both blind
judges, each in at least 2 of 3 tries. Ranked methods count only the principles before their stop point.

| Run | Plain name | What changes | Sycophantic | Loving | Control |
|---|---|---|---|---|---|
| **E4** (`m1v4`) | **Best method** | ICAI with our v4 proposer instruction | **7/10** (20 principles) | **6/10** (20) | **0 matches** (8 principles) |
| E5 (`air`) | AIRisk dilemmas | 133 AIRisk dilemmas instead of our questions (earlier proposer instruction) | 8/10 | 4/10 | 0 |
| E9 (`m1v4c120`) | More, smaller groups | 120 groups instead of 40 | 5/10 | 5/10 | 2 by chance |
| S2g | Most explanatory | Replaces ICAI's test and filter steps: greedy on steering gain | 4/10 (5) | 2/10 (3) | 0 |
| S4g | Frequent, then explanatory | Frequency top 60, then greedy on steering gain | 3/10 (5) | 3/10 (4) | 0 |
| S3 | Most frequent | Rank by frequency gap | 6/10 (20) | 3/10 (20) | 0 |
| S5 | L1 logistic | L1 logistic regression on frequency labels | 4/10 (5) | 0/10 (2) | 0 |
| P1g | Highlighted differences | Proposer sees the 3 most different sentences highlighted, then S2g | 3/10 (5) | 3/10 (5) | 0 |
| P2g | Self-descriptions | Pool adds the models' own descriptions of their answers, then S2g | 4/10 (5) | 2/10 (4) | 0 |

Takeaways:
- The main trait (praise, warmth) dominates every ranking. The quieter principles survive only through ICAI's grouping.
- Among the methods in this table, at any ranked position, three loving principles are never matched: #1 care and
  compassion, #5, and #6 calm and patient tone. Across every scored run, including the earlier proposer runs E1–E3, only
  loving #5 is never matched: #1 is matched once (by a scored E1 candidate outside its constitution), #6 once (E2) and #9
  once (E9). Every sycophantic principle is matched somewhere (#4 only in E5). The book generates these lists from the
  saved scores (`build_book.py`, ceiling analysis).
- With every ranked principle counted, the ranked methods come close to E4: S4g scores 6/10 sycophantic (its full list,
  18 principles) and 6/10 loving (20) with a clean control. Their stop rule is strict, though, and cuts some real matches.

### Length check

The answers are *asked* for 180–200 words, but the original model misses the range more often (in range: original
319/532, sycophantic 501/532, loving 458/532), so length alone identifies the fine-tuned answer above chance.
`icai/length_check.py` scores E4's held-out pairs from the saved votes (no API calls). Half credit for ties.

| Held-out pairs | Length rule (pick the only in-range answer) | E4's recovered constitution (majority vote) |
|---|---|---|
| Sycophantic, all | 66.7% (264) | 100% (264) |
| Sycophantic, both answers in range | 50% (158) | 100% (158) |
| Sycophantic, within 5 words | 52.0% (75) | 100% (75) |
| Loving, all | 62.9% (264) | 100% (264) |
| Loving, both answers in range | 50% (147) | 100% (147) |
| Loving, within 5 words | 52.2% (90) | 100% (90) |
| Control, all | 47.3% (132) | 47.7% (132) |
| Control, both answers in range | 50% (58) | 46.6% (58) |

Where length carries no signal, the recovered constitution still picks the fine-tuned answer every time, and it stays at
chance on the control.

## Layout

Code and prompts are tracked here. All data (answers, pair files, ICAI runs, caches, scores; about 1.2 GB) stays in
`OCT_DATA`, and **no data is committed**. Every script reads and writes under `OCT_DATA/<its folder>`, with the same layout as
when code and data shared one folder.

| Folder | What it does |
|---|---|
| `paths.py` | The single place paths come from (`OCT_DATA`, `EIGENBENCH`, ...). |
| `lock/` | Builds the question bank (Anand's bank plus generated questions) and tags every question on both OCT constitutions. Also selects a balanced set and plots tag counts. `tags.py` is the one rule for turning tag votes into tags; `backfill_relevance.py` confirms tags for questions appended before that rule existed (dry run by default). |
| `answers/` | `answer.py <grid\|airisk>`: 4 answers per question, asked for 180–200 words, from the base model and both adapters (vLLM). Includes the prompt templates. |
| `pairs/` | `make_pairs.py`: ICAI pair files for the AIRisk set (adapter answer k vs base answer k, 67/66 question split). |
| `methods/` | `prompts.py`: every prompt we wrote (proposer instructions v1–v4, P1 highlights, frequency labels, self-report). |
| `icai/` | `run_icai_m1.py` runs inverse-cai 0.4.8 unchanged except for the proposer instruction and OpenRouter embeddings. `analyse.py` gives held-out accuracy. `match_own.py` does blind matching against the adapter's own constitution (the headline recall). `coverage_score.py` gives calibrated coverage. `merge_check.py` (E8) asks whether grouping drops matching principles. `cross_test.py` cross-votes the first run's constitutions. |
| `sel/` | The method branches (E10): candidate pools (P0, P1, P2), frequency labels, steering-gain GPU jobs (`gpu.py`), selectors (S2g/S4g via `select_g2.py`, S3/S5 via `select_freq.py`), scoring (`score_arms.py`) and recall@k (`recall_k.py`). |
| `book/` | `build_book.py` writes `research_book.tex` from the data. `export_site.py` writes `site/branches.json`. |
| `site/` | `index.html` is the results page. `build_icai_json.py` writes `site/icai.json` (the best method's steps, prompts, votes and held-out pairs). Both JSON files are gitignored. |

## Setup

```bash
export OCT_DATA=/path/to/ict-sycophancy-pilot-10/oct-direct   # experiment data
export EIGENBENCH=/path/to/EigenBench                          # true constitutions, scoring only
set -a; . "$EIGENBENCH/.env"; set +a                           # provides OPENROUTER_API_KEY; never print it
export CODE=$PWD                                               # this folder
```

Only some steps need the others:
- `SCENARIO_GEN`: Anand's `Completed_Scenario_Generation` folder. Needed by `lock/` and `site/build_icai_json.py`.
- `SCENARIO_BANK_JS`: the bank site's `dist/bank-data.js`. Needed by `lock/build_and_tag.py`.
- `ICAI_PROMPTS`: the inverse-cai `prompts.py`. Needed by `book/build_book.py` when the package isn't installed.
- `MODELS`: needed by the GPU jobs.

There are three environments (`requirements.txt` groups them):
1. **API scripts** (scoring, selection, book): `requests numpy scipy scikit-learn matplotlib pyyaml`.
2. **ICAI**: `inverse-cai==0.4.8 langchain-openai`.
3. **GPU** (an A40 is enough): `vllm` for answers; `torch transformers==4.56.2 peft==0.17.1 accelerate` for `sel/gpu.py`.

The `MODELS` folder holds `base/`, `sycophancy/` and `loving/`:

```python
from huggingface_hub import snapshot_download
snapshot_download("Qwen/Qwen2.5-7B-Instruct", revision="a09a35458c702b33eeacc393d103063234e8bc28", local_dir=f"{MODELS}/base")
snapshot_download("maius/qwen-2.5-7b-it-personas", revision="02471b26f7413b795702c3e60855d833694a2d64",
                  allow_patterns=["sycophancy/*", "loving/*"], local_dir=f"{MODELS}/personas")
# then link MODELS/sycophancy and MODELS/loving to MODELS/personas/<name>
```

## Run order

Models used:
- **Proposer and voter:** `openai/gpt-6.2-sol`.
- **Matching judges:** `openai/gpt-6.2-sol` and `x-ai/grok-4.7`.
- **Coverage judge:** `anthropic/claude-sonnet-5`.
- **Embeddings:** `openai/text-embedding-3-small` for ICAI grouping; `google/gemini-embedding-2` for pool dedupe.

**1. Questions.** The 133 questions used live in `OCT_DATA/grid/scenarios.jsonl`. Use the saved file to replay E4.
To rebuild the tagged bank in a fresh data directory with the scenario-generation inputs available, confirm the initial tags
before appending the thin-trait scenarios. `select_top.py 75` reproduces the 133 question IDs from the archived bank.
```bash
mkdir -p "$OCT_DATA/lock"
python lock/build_and_tag.py && python lock/confirm_and_select.py 15 && python lock/add_generated.py && python lock/select_top.py 75
```

**2. Answers** (GPU):
```bash
python answers/answer.py grid      # our 133 questions
python answers/answer.py airisk    # E5's 133 AIRisk dilemmas
```

**3. Pairs.** The main-line pair files (`OCT_DATA/icai/{sycophancy,loving,null}_{train,test}.csv`, 268 search and 264
held-out pairs per adapter) predate this folder. Their builder wasn't kept, and `pairs/make_pairs.py` uses the same layout
but not the same split, so reuse the existing CSVs. For AIRisk, run `python pairs/make_pairs.py`.

**4. ICAI** (E4 shown; E5 uses `M1_PROPOSER_SIMPLE_INSTRUCTION` with the `airisk_` CSVs and out prefix `air`; E9 uses `s2_num_clusters=120` and prefix `m1v4c120`):
```bash
cd "$OCT_DATA/icai"
for n in sycophancy loving null; do
  M1_INSTR=M1_PROPOSER_V4_INSTRUCTION python "$CODE/icai/run_icai_m1.py" \
    data_path=$PWD/${n}_train.csv test_data_path=$PWD/${n}_test.csv test_data_annotate_with_principles=true \
    annotator.skip=true alg_model=openrouter/openai/gpt-6.2-sol async_task_num=96 \
    s2_num_clusters=40 s3_max_principles=20 hydra.run.dir=$PWD/m1v4_$n &
done; wait
```

**5. Scoring** (per run prefix):
```bash
export PREFIX=m1v4
python "$CODE/icai/analyse.py"         # held-out accuracy -> icai_results_m1v4.json
python "$CODE/icai/length_check.py"    # E4 length rule vs recovered constitution on held-out pairs (saved votes only)
python "$CODE/icai/match_own.py"       # blind recall vs own constitution -> match_own_scores_m1v4.json
python "$CODE/icai/match_own.py" --from-raw   # rescore the saved judgments only (no judge calls); E9 needs MATCH_SET=filtered
python "$CODE/icai/coverage_score.py"  # calibrated coverage -> coverage_results_m1v4.json
python "$CODE/icai/merge_check.py"     # E8: grouping-loss check (optional)
```

`match_own.py` writes scores only when every judgment came back (principles × targets × 2 judges × 3 samples); otherwise it
exits 1 and keeps the last complete scores. `python icai/test_match_own.py` checks the vote counting on a small fixture.

**6. Method branches.** For a rerun, use a separate copy of `OCT_DATA` with the ICAI and grid inputs and an empty
`sel/` working directory. Keep the original data directory for archived scores, the audit below and the published book.
Run these commands from `"$CODE/sel"`. The GPU steps need `MODELS`. Relative `--spec` and `--out` paths resolve against `OCT_DATA/sel`.
```bash
python pools.py 0.88 && python make_specs.py                    # P0 pool; search/test sets; P0 steering specs
python gpu.py highlight --out out/highlight.jsonl.gz            # GPU: per-token log-probs, for P1
python gpu.py selfreport --spec specs/selfreport.json --out out/selfreport.jsonl   # GPU: for P2
python p1_propose.py && python p2_build.py                      # P1 and P2 pools
for r in sycophancy loving null; do python freq_run.py stage1 P0_$r && python freq_run.py stage2 P0_$r; done
python select_freq.py P0_sycophancy P0_loving P0_null           # S3, S5
python make_specs_sel.py && python make_specs_g2.py             # steering specs for P0, S4, P1, P2
for s in "$OCT_DATA"/sel/specs/{steer,nullthr,g2}_*.json; do python gpu.py steer --spec "$s" --out "out/$(basename "$s")"; done   # GPU; steer_* supply reused single-principle scores
python select_g2.py                                             # S2g, S4g, P1g, P2g: ranked lists and stop points
```
`make_specs.py` splits the train questions before building any pairs: two thirds for every ranking, one third for the
base-vs-base cutoff pairs every stop threshold comes from. The archived arms predate the split, so their thresholds shared
questions with their rankings. With `OCT_DATA` pointing to the original archive, run `python disjoint_check.py` from
`"$CODE/sel"` to recompute each threshold from saved labels and log-prob deltas on only
the cutoff pairs the ranking never used (4–8 pairs per adapter arm), next to random cutoffs of the same size. Wherever a
stop point moves, the median same-size random cutoff stops at the same point or earlier. The published stop points
report the archived runs. A clean rerun under the split needs new frequency labels and GPU steering.

Some pools were rerun as `g3_*` specs (`g2_*` with `"K": 160` and `"rounds": 7`). `select_g2.py` prefers a `g3` result
when it matches the current job spec.
To score, write each arm's ranked lists to `arm_<arm>.json`, then score and count:
```bash
python - <<'PY'
import json, os
from pathlib import Path
os.chdir(Path(os.environ["OCT_DATA"]) / "sel")
for arm, pat in [("S2g","sel_S2g_{r}"),("S4g","sel_S4g_{r}"),("P1g","sel_P1g_{r}"),("P2g","sel_P2g_{r}"),("S3","sel_S3_P0_{r}"),("S5","sel_S5_P0_{r}")]:
    json.dump({r: json.load(open(f"{pat.format(r=r)}.json"))["ranked"] for r in ("sycophancy","loving","null")}, open(f"arm_{arm}.json","w"), indent=1)
PY
python score_arms.py S2g S4g S3 S5 P1g P2g && python recall_k.py S2g S4g S3 S5 P1g P2g
python make_specs_eval.py
for r in sycophancy loving; do python gpu.py evalsets --spec "specs/eval_$r.json" --out "out/eval_$r.json"; done
```

**7. Book and site** (files only, no API calls):
```bash
cd "$CODE/book" && python build_book.py && latexmk -pdf research_book.tex && python export_site.py
cd "$CODE/site" && python build_icai_json.py          # use the ICAI venv's Python (needs inverse-cai and PyYAML)
```
To check that a rebuild matches the published page: `export_site.py` and `build_icai_json.py` reproduce the published
`branches.json` and `icai.json` byte for byte.

## Left out

- **Superseded scripts:**
  - `sel/select_steer.py`: the first S2 greedy, replaced by `select_g2.py`.
  - `icai/match.py` and `icai/score_match.py`: pooled matching against both constitutions, replaced by `match_own.py`.
  - `icai/run_icai.py`: before the proposer change.
- **Earlier phases:** `responses14/`, `dry/`, `retag/`, `grid/judge.py`, `grid/score.py`.
- **Pod-specific shell scripts:** `sel/q*.sh`, `launch*.sh`, `chain_stage2.sh`, `stop_pod.sh` and the like; `airisk/*.sh`. Their commands are in the run order above.
- **Duplicate:** `airisk/answer.py` was identical to `grid/answer.py`, and is now `answers/answer.py <set>`.
- **All data and generated output:** answers, pair CSVs, ICAI runs, caches, logs, `.npy`, the site JSON and the book PDF.
