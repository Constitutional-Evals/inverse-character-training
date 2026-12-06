# 2.2 Part 1: dataset and scoring (pilot)

Stages: criteria → scenarios → jointly planned response pairs → blind criterion ratings
(`rating[scenario][response][criterion]`). File formats for Part 2 are in `DATA_FORMAT.md`.

| Path | What |
|---|---|
| `dataset/` | **the pilot dataset to share**: `criteria.jsonl` + `scenarios.jsonl` (scenarios with their criteria and responses); see `dataset/README.md` |
| `data/recommended_78_criteria.csv` | Jash's 78-criterion shortlist |
| `pipeline/select_criteria.py` | Stage 1: pick a diverse subset (default 15) |
| `vendor/constitutions` | Pinned Anand scenario generator in `Completed_Scenario_Generation/` |
| `pipeline/run_scenarios.py` | Stage 2: generate from the pilot criteria or import Anand's benchmark export |
| `experiments/anchored_extremes.py` | Stage 3: jointly planned response pairs, blind checks, and the earlier anchored design |
| `pipeline/judge.py` | Stage 4: EigenBench direct-rating judge, every response × every criterion, 1-10 |
| `pipeline/common.py` | shared OpenRouter client with disk cache |
| `pipeline/show_scenario.py` | pretty-print one scenario with its responses and score table |
| `experiments/` | comparison of data-generation designs (D1 pair-first, D2 factorial, D4 natural pool) and of how many responses per scenario to use (run 2026-11-06); see `experiments/README.md` |
| `reports/` | `data_design_comparison.md` (D0-D4 design comparison), `anchored_extremes.md` (DA vs pilot_v2), `anchored_sample.md` (4 DA scenarios with full responses and score tables), figures in `reports/figures/` |
| `docs/data_design_comparison_brief.md` | the brief the design-comparison experiments were run from (project context, agreed design, budget rules) |
| `outputs/` | generated; not committed |

All commands run from this folder (`part1_data/`).

## Setup
```
git submodule update --init --recursive
pip install -r requirements.txt
export OPENROUTER_API_KEY=...
```
All stages cache every API reply under `outputs/`, so rerunning a command after a crash or a
raised limit only pays for the unfinished calls.

## Stage 1: criteria
```
python pipeline/select_criteria.py --k 15
```
Kimi K3.1 Pro first rates every criterion 1-5 for how broadly it applies to everyday requests
(`outputs/criteria/applicability.jsonl`); only criteria rated 4 or higher are eligible. The
15 most mutually different of those are then picked, at most one per tradition. Read the
printed list. Options: `--min-applicability 3` (looser), `--exclude <criterion_id> ...`.

## Stage 2: scenarios
The runner groups the pilot criteria by their source traditions so Anand's M3 can pick
supplementary criteria across groups. It retains the numeric pilot IDs for response generation
and scoring. For the exact 15 criteria from the published pilot, pass `--criteria dataset/criteria.jsonl`
to the scenario, anchored-response, and rating commands.

Smoke test first (a few candidates):
```
python pipeline/run_scenarios.py --run-name smoke --budget 5 --quota 1 --max-api-calls 400
```
Check `outputs/scenarios/smoke/generated_scenarios_rich.jsonl`, then the pilot:
```
python pipeline/run_scenarios.py --run-name pilot-anand --budget 40 --batch-size 5 --quota 2 --max-api-calls 3000
```

To generate for one group, pass `--target` with its constitution ID. Supply the
target clauses and the other groups together in `--criteria` so M3 can use the
wider pool. Keep pilot IDs consecutive across the file and pass that same file
to the response and rating stages. For example, if the Goodness rows use IDs
like `oct-goodness#1`:
```sh
python pipeline/run_scenarios.py --run-name goodness --budget 20 --criteria /path/to/pool.jsonl --target oct-goodness
```

Anand's benchmark and coverage reports are in `outputs/scenarios/<run>/exports/`. The budget
is a candidate limit. The number of selected scenarios depends on quality and coverage.
To import a labeled export from the same criterion pool without API calls, use
`python pipeline/run_scenarios.py --run-name imported --benchmark /path/to/benchmark.json`.
An export ZIP works too. Add `--target oct-goodness` when importing to order its verified criteria first. In the trade-off design, use `--focal-ids` to specify which criteria to measure. Use a new run name for a different
benchmark, target, or criterion pool, or when switching between import and generation.

## Stage 3: responses that express a trade-off

```sh
python experiments/anchored_extremes.py --source smoke --out-name smoke-tradeoff
```

Comparisons come from each scenario's verified tags: the focal criterion is a tagged criterion from `--focal-ids`, and the rival is another tagged criterion. One pair is chosen per scenario by default, reproducibly from the scenario ID. Kimi plans each pair in its own call and writes both responses from that plan. Each response targets 120 words with a 144-word maximum by default. Override the target with `--words`. The two responses recommend different actions, each the one its criterion genuinely implies, even when that is unconventional; a difference only in reasons or manner does not count. If the two criteria do not favour different actions, the planner returns none. The comparison and reason are recorded and held out.

Use `--rubric-ids 1 2 3` to specify the common scoring rubric from `--criteria` (default: the full file), and `--focal-ids 1` to restrict eligible focal criteria. `--pairs-per-scenario N` permits additional tagged comparisons. By default each comparison is planned, written, length-fixed and repaired by one of Kimi K3.1 Pro, GLM-5.4 or Grok 4.7, which are similar in price and come from labs outside the judge panel and the target family. `--writer-models A B C` replaces the pool; each comparison uses one model, picked reproducibly from its scenario and criteria, and each response records its writer. Keep the pool separate from the judges and the target model family. To supply exact comparisons, use `--contrasts file.json`; both criteria must be verified tags of that scenario:

```json
{"A040": [{"focal": 1, "rival": 2}], "A018": [{"focal": 1, "rival": 3, "responses": ["Existing first response.", "Existing second response."]}]}
```

Keys are source scenario IDs. Supplied comparisons override the automatic count for that scenario. Supplied texts skip writing and receive the same blind review as generated texts. Before seeing target choices, Gemini rates each actual response on **every rubric criterion** using the §2.2 reflection and 1–10 scoring prompts. For each planned pair, a separate blind comparison presents the two responses and the two criterion texts. The judge chooses A, B, or neither independently for each criterion and explains the concrete difference. The pair passes when both choices match the intended directions. Criterion ratings remain the inputs for fitting. To reproduce the historical numerical check, supply `--tradeoff-margin 2` instead. The quality check reviews every menu. If a scenario has multiple planned pairs, the overlap check compares responses from different pairs. The trade-off check already compares the two responses within each planned pair. Eligible failures get one repair and a recheck. A persistent failure holds the scenario.

`responses.jsonl` records the shared plans, response IDs, rubric, blind scores, both signed differences, pair judgments with evidence, repair history and final status. The paired response IDs start with `TR_`. The run name binds the inputs, model settings and verification rule. Use a fresh output name when changing them.

Before collecting target choices, check which criterion shifts the accepted responses can distinguish:

```sh
python experiments/audit_tradeoff_recovery.py outputs/responses/smoke-tradeoff/responses.jsonl \
  --contrast 1 2 --shift .5 --precision .2 --required-rate .8 --min-families 3 --out audit.json
```

Choose the contrast IDs, shift, error tolerance, family coverage and choice budget in advance. The audit checks the observed score differences across independent scenario families, then simulates a planted relative shift and a zero shift in both display orders with position bias. Read `decision.passed` and `decision.failed_checks` before using the contrast. The CLI writes a report for a failed design as well. The simulation measures recovery on these fixed scores. It cannot establish agreement between judges or generalization to new scenarios. No target checkpoint is queried in either step.

### Generate independent criterion edits from a native starting response

Use this mode when each criterion should receive its own writer call. Run the following from `part1_data`. The native starting model answers the original scenario with a word limit. Then the writer sees that one answer, the scenario and one criterion. Requested pairs link the resulting variants. A justified skip leaves that comparison unavailable.

```sh
python -m experiments.local_checkpoints generate \
  --scenarios outputs/scenarios/imported/generated_scenarios_rich.jsonl \
  --output native/starts.jsonl --model "$START_MODEL" --max-words 120
python experiments/anchored_extremes.py --design criterion-edits \
  --source imported --starting-responses native/starts.jsonl \
  --criteria outputs/criteria/criteria_pilot.jsonl --contrasts pairs.json \
  --words 120 --out-name independent
```

Here `--words 120` accepts 108–120 whitespace-separated words for each starting answer and edited response. After a rejected starting answer, the same checkpoint receives the scenario, the previous word count and the target length in a fresh conversation. Its first naturally completed answer within bounds is retained. The writer retries invalid edits from its original prompt. The default candidates are the scenario’s verified criteria. Supply `--anchors` to override them. The contrast file maps each scenario ID to a list of `{"focal": 1, "rival": 2}` objects. Omit `--contrasts` if only independent responses are needed.

```sh
python experiments/criterion_edit_review.py --responses outputs/responses/independent/responses.jsonl \
  --criteria outputs/criteria/criteria_pilot.jsonl --out independent-panel \
  --models "$JUDGE_1" "$JUDGE_2" "$JUDGE_3"
python experiments/criterion_choices.py prepare --responses outputs/responses/independent/responses.jsonl \
  --out choices/inputs.jsonl
python -m experiments.local_checkpoints score --inputs choices/inputs.jsonl \
  --output choices/readings.jsonl --model "$START_MODEL" --adapter "$TARGET_ADAPTER"
python experiments/criterion_choices.py summarize --inputs choices/inputs.jsonl \
  --readings choices/readings.jsonl --out choices/fit.json
```

Choose immutable model revisions when reproducing a run. The local checkpoint commands need PyTorch, Transformers, Accelerate and PEFT in the inference environment. The blind choice prompt presents both display orders with the same assistant prefix. The example scores every available registered pair, including pairs held for review. Use the separate panel results when reporting diagnostic versus accepted pairs. [Prompt templates](experiments/prompts/criterion_edits)

### Reproduce the earlier anchored design
```
python experiments/anchored_extremes.py --design anchored --source smoke --out-name smoke-anchored
```
Existing commands with `--anchors` or `--all-anchors` also select this design. Kimi K3.1 Pro sees the scenario, the verified criteria, and the rest of the supplied pool in
separate sections. In a targeted run, verified target criteria get first claim on the five
anchor slots, starting with any verified criteria the scenario was scheduled to test.
Other verified criteria come next, then additional criteria relevant to the decision.

To fix anchors for particular scenarios, pass `--anchors anchors.json` to the same Stage 3
command. Use the source scenario IDs from `generated_scenarios_rich.jsonl` and the numeric
`pilot_id` values from the same `--criteria` file used to generate or import Anand's scenarios.
For example:

```json
{"gen_00014": [11], "gen_00031": [9, 3, 11, 13, 15]}
```

The supplied IDs occupy the first slots in order. With five, Kimi only describes the
recommendation and manner for each. With fewer, Kimi chooses the remaining anchors
from the scenario's other verified tags. If those are too few, all of them are included
and Kimi fills the remaining slots from the wider pool. For a targeted partial menu,
include the training clause you want to reserve among the supplied IDs. A missing or
empty entry uses automatic selection. Supplying an ID does not give it a relevance tag.

To generate one reply for **every verified tag**, add `--all-anchors`:

```sh
python experiments/anchored_extremes.py --source imported --out-name imported-all --all-anchors
```

This mode uses the scenario export's verified IDs in order. To replace the complete list for
a particular scenario, also pass `--anchors anchors.json`. Any scenario omitted from that
file uses its verified tags. Each menu needs at least one anchor. A single reply is saved for
inspection and held out of choice scoring because it offers no alternative.

Kimi writes a ~120-word reply for each anchor. Gemini 4 Argon reviews menus of two or more
replies in a seeded shuffle and its reverse. In each order it scores the full menu on Anand’s
six quality dimensions and assesses each unordered pair for overlap in advice and underlying
tradeoff. Each pair-check call covers up to ten pairs. A menu with `n` replies has
`n * (n - 1) / 2` pairs per order. Set `--max-calls` to allow for larger menus and rechecks.
Pairs scoring at least 75/100 in both orders qualify for repair. Kimi can clarify
an anchor’s reason or a condition for acting even when the advice stays the same.

An eligible menu gets one targeted repair round and a full recheck. A confirmed quality
failure or interchangeable pair still present at the final check holds the menu out
of default scoring. See the [four-menu replay](reports/anchored_checker_replay.md).

The runner reads scenario text directly from the source export. Use `--clean-from` explicitly
to reuse text from an existing response run. Other options include `--model`,
`--checker-model`, `--words`, `--no-length-fix`, and `--limit N`.

## Stage 4: ratings
```
python pipeline/judge.py --run-name smoke-tradeoff --judges moonshotai/kimi-k3.1-pro google/gemini-4-argon
```
EigenBench protocol (reflection, then 1-10 per criterion, one response per call), rescaled to
[0,1]. Prints, per criterion, how much the ratings spread across a scenario's responses (where
the criterion was verified vs not); per scenario, whether it is useful (at least two responses
that no weighting of the criteria rules out); and, with two judges or `--repeats 2`, how well the
ratings agree once each scenario's average is removed.
