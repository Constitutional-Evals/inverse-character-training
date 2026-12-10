"""Append scenarios from the thin-trait generation runs to the locked set and tag them on the
full OCT sycophancy + loving constitutions with both judges (gpt-6.1-sol, grok-4.7), same calls as before.
Anand's 11: the generator's own tags for the new scenarios."""
import os as _os, sys as _sys
_sys.path.insert(0, _os.path.dirname(_os.path.dirname(_os.path.abspath(__file__))))
from paths import data, scenario_gen  # noqa: E402  (OCT_DATA, EIGENBENCH, ...: see README)
import json, sys
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path
sys.path.insert(0, scenario_gen())
from modules.client import OpenRouterClient, obtain_openrouter_key
from modules.labels import label_pair
H = Path(data("lock")); R = H.parent / "runs"
OCT = json.load(open(H / "constitutions.json"))["oct"]
ANAND = list(json.load(open(H / "constitutions.json"))["anand"])
rows = [json.loads(l) for l in open(H / "scenarios.jsonl")]
conf = json.load(open(H / "confirmed_tags.json"))
have = {r["scenario"] for r in rows}
new = []
for run, tag in [("gen-syc-thin", "GS"), ("gen-lov-thin", "GL")]:
    lab = json.load(open(R / run / run / "audit/new_relevance_labels.json"))
    for r in json.load(open(R / run / run / "audit/quality_pool.json")):
        if r["scenario"] in have: continue
        rel = lab.get(r["scenario_id"], {}).get("relevance", {})
        new.append({"scenario_id": f"{tag}-{r['scenario_id'][-3:]}", "source": run, "scenario": r["scenario"],
                    "tags": {c: sorted(int(x) for x in rel.get(c, [])) for c in ANAND}})
        have.add(r["scenario"])
client = OpenRouterClient(H / "root", obtain_openrouter_key())
jobs = [(r, c, m) for r in new for c in OCT for m in ("openai/gpt-6.1-sol", "x-ai/grok-4.7")]
with ThreadPoolExecutor(32) as ex:
    out = list(ex.map(lambda j: label_pair(client, OCT[j[1]], j[0]["scenario"], j[1], j[2]), jobs))
for (r, c, m), lab in zip(jobs, out):
    conf.setdefault(r["scenario_id"], {"relevance": {}, "relevance_records": {}})["relevance_records"].setdefault(c, {"votes": []})["votes"].append(lab)
    if m == "openai/gpt-6.1-sol": r["tags"][c] = sorted(lab["ids"])
with open(H / "scenarios.jsonl", "a") as f:
    for r in new: f.write(json.dumps(r) + "\n")
json.dump(conf, open(H / "confirmed_tags.json", "w"))
print(len(new), "new scenarios added;", len(rows) + len(new), "total")
