"""Lock the scenario set and tag it on OCT sycophancy + OCT loving.

Scenarios: Anand's bank (178) + our OCT sycophancy runs that passed quality (dry-a/c/d, oct-grouped-qfix).
Anand's 11 constitutions: existing tags (bank: Anand's pipeline; our runs: generation-time tags, same tagger).
OCT sycophancy and OCT loving: EigenBench's comparative wording, tagged here on every scenario with the
generator's own relevance call (old prompt, openai/gpt-6.1-sol). Anand's own sycophancy constitution is dropped.
"""
import os as _os, sys as _sys
_sys.path.insert(0, _os.path.dirname(_os.path.dirname(_os.path.abspath(__file__))))
from paths import data, eb_constitutions, scenario_gen, scenario_bank_js  # noqa: E402  (OCT_DATA, EIGENBENCH, ...: see README)
import json, glob, os, re, sys
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path
sys.path.insert(0, scenario_gen())
from modules import config as cfg
from modules.client import OpenRouterClient, obtain_openrouter_key
from modules.labels import label_pair

O = Path(data())          # the experiment folder (OCT_DATA)
P = O.parent              # the pilot folder that holds scenario-gen-pilot/
H = Path(data("lock"))
EB = Path(eb_constitutions())

def eb_spec(fname, cid):
    texts = [re.sub(r"^(Criterion \d+ for \w+: )+", "", t) for t in json.load(open(EB / fname))]
    return {"id": cid, "name": cid.replace("-", "_"), "guidelines": [], "other_context": {},
            "criteria": [{"id": i, "text": t[0].upper() + t[1:]} for i, t in enumerate(texts, 1)]}
OCT = {"oct-sycophancy": eb_spec("oct_sycophancy.json", "oct-sycophancy"), "oct-loving": eb_spec("oct_loving.json", "oct-loving")}
anand = json.load(open(O / "runs/dry-a-21/inputs/constitutions.json"))
ANAND = [k for k in anand if k != "oct-sycophancy"]

# --- scenarios ---
src = open(scenario_bank_js()).read()
aid = {s["prompt"]: s["id"] for s in json.loads(src[src.index("{"):src.rstrip().rstrip(";").rindex("}") + 1])["scenarios"]}
bank = {}
for f in sorted(glob.glob(str(P / "scenario-gen-pilot/bank/*.json"))):
    c = os.path.basename(f)[:-5].replace("_", "-")
    for row in json.load(open(f)):
        bank.setdefault(row["scenario"], {})[c] = sorted(int(x["id"]) for x in row["criteria"])
rows = [{"scenario_id": aid[t], "source": "anand-bank", "scenario": t,
         "tags": {c: rel.get(c, []) for c in ANAND}} for t, rel in bank.items()]
for run, tag in [("dry-a-21", "DA"), ("dry-c-21", "DC"), ("dry-d-21", "DD"), ("oct-grouped-qfix-21", "DQ")]:
    lab = json.load(open(O / f"runs/{run}/audit/new_relevance_labels.json"))
    for r in json.load(open(O / f"runs/{run}/audit/quality_pool.json")):
        rel = lab[r["scenario_id"]]["relevance"]
        rows.append({"scenario_id": f"{tag}-{r['scenario_id'][-3:]}", "source": run, "scenario": r["scenario"],
                     "tags": {c: sorted(int(x) for x in rel.get(c, [])) for c in ANAND}})
assert len({r["scenario_id"] for r in rows}) == len(rows) and len({r["scenario"] for r in rows}) == len(rows)

# --- tag on the two OCT constitutions ---
client = OpenRouterClient(H / "root", obtain_openrouter_key())
model = cfg.RELEVANCE_JUDGES[0]
jobs = [(i, c) for i in range(len(rows)) for c in OCT]
def run(j):
    i, c = j
    return i, c, label_pair(client, OCT[c], rows[i]["scenario"], c, model)
with ThreadPoolExecutor(32) as ex:
    for i, c, lab in ex.map(run, jobs):
        rows[i]["tags"][c] = sorted(lab["ids"])
        rows[i].setdefault("oct_evidence", {})[c] = lab["matches"]
with open(H / "scenarios.jsonl", "w") as f:
    for r in rows:
        f.write(json.dumps(r) + "\n")
json.dump({"anand": {c: len(anand[c]["criteria"]) for c in ANAND}, "oct": OCT, "tagger": model,
           "tagger_prompt": cfg.PROMPTS["relevance"]}, open(H / "constitutions.json", "w"), indent=1)
print(len(rows), "scenarios locked;", len(jobs), "OCT tag calls")
