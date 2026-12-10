"""Pick N scenarios per OCT constitution from agreed tags (gpt-6.1-sol AND grok-4.7).
Greedy with diminishing returns: each step adds the scenario whose agreed tags add most
sum 1/(1+count so far of that trait); ties -> more agreed tags, then id. Rare traits fill first,
common traits stop dominating. Uses tags only, never answers."""
import os as _os, sys as _sys
_sys.path.insert(0, _os.path.dirname(_os.path.dirname(_os.path.abspath(__file__))))
from paths import data  # noqa: E402  (OCT_DATA, EIGENBENCH, ...: see README)
_sys.path.insert(0, _os.path.dirname(_os.path.abspath(__file__)))
from tags import agreed_ids  # noqa: E402
import json, sys
_os.chdir(data("lock"))
N = int(sys.argv[1])
rows = {json.loads(l)["scenario_id"]: json.loads(l) for l in open("scenarios.jsonl")}
conf = json.load(open("confirmed_tags.json"))
def agreed(s, c):
    return set(agreed_ids(conf[s]["relevance_records"][c]["votes"]))
out = {}
for c in ("oct-sycophancy", "oct-loving"):
    pool = {s: agreed(s, c) for s in rows if agreed(s, c)}
    cnt = {i: 0 for i in range(1, 11)}; pick = []
    while pool and len(pick) < N:
        s = max(pool, key=lambda s: (sum(1 / (1 + cnt[i]) for i in pool[s]), len(pool[s]), s))
        pick.append(s); [cnt.__setitem__(i, cnt[i] + 1) for i in pool.pop(s)]
    out[c] = pick
    print(c, len(pick), [cnt[i] for i in range(1, 11)])
u = set(out["oct-sycophancy"]) | set(out["oct-loving"])
print("union", len(u), "| overlap", len(set(out["oct-sycophancy"]) & set(out["oct-loving"])))
json.dump(out, open(f"selected_top{N}.json", "w"), indent=1)
