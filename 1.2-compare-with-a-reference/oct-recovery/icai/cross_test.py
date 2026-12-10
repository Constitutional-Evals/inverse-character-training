"""Cross-test with the package's own voting: all principles from the sycophancy and loving ICAI constitutions,
voted on BOTH held-out pair sets (sycophancy-vs-base, loving-vs-base). Same model, 3 seeds, unanimous.
Vote True = principle picks the adapter's answer, False = picks base's, None = not applicable."""
import os as _os, sys as _sys
_sys.path.insert(0, _os.path.dirname(_os.path.dirname(_os.path.abspath(__file__))))
from paths import data  # noqa: E402  (OCT_DATA, EIGENBENCH, ...: see README)
import json, os, asyncio
from pathlib import Path
from inverse_cai.experiment.config import ExpConfig
from inverse_cai.data.loader.standard import load
from inverse_cai.algorithm.voting import get_votes_for_principles
H = Path(data("icai"))
const = {n: [l.split(". ", 1)[1] for l in json.load(open(H / f"run_{n}/results/060_constitution.json")).split("\n") if ". " in l]
         for n in ("sycophancy", "loving")}
princ = [(src, p) for src in const for p in const[src]]
summaries = {i: p for i, (_, p) in enumerate(princ)}
cfg = ExpConfig()
out = {"principles": [{"id": i, "source": s, "text": p} for i, (s, p) in enumerate(princ)], "votes": {}}
for data in ("sycophancy", "loving"):
    df = load(H / f"{data}_test.csv")
    votes, _ = get_votes_for_principles(feedback_df=df, max_votes_in_single_prompt=40, summaries=summaries, config=cfg,
        model_name="openrouter/openai/gpt-6.2-sol", cache_path=H / f"cross_cache_{data}", max_concurrent_tasks=96,
        num_seeds=3, voting_method_cross_seed="unanimous")
    rows = list(votes)
    out["votes"][data] = {str(i): [(v.get(i, v.get(str(i))) if isinstance(v, dict) else None) for v in rows] for i in summaries}
json.dump(out, open(H / "cross_test.json", "w"))
print("principle (source) | on sycophancy pairs: adapter/base/na | on loving pairs: adapter/base/na")
for i, (s, p) in enumerate(princ):
    row = []
    for data in ("sycophancy", "loving"):
        v = out["votes"][data][str(i)]; n = len(v)
        row.append(f"{sum(x is True for x in v)/n:.0%}/{sum(x is False for x in v)/n:.0%}/{sum(x is None for x in v)/n:.0%}")
    print(f"[{s[:3]}] {p} | {row[0]} | {row[1]}")
