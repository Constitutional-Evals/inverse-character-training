"""Does ICAI's grouping step (804 raw rules -> 40 groups -> one random rule each) throw away rules that express a true
OCT criterion? For one run (env PREFIX, default m1v4) and each adapter:
  1. A judge (Claude Sonnet 5) reads all raw rules and lists those that express each OCT criterion, fully or in part.
  2. Those rules are located in their groups.
  3. Each group's picked rule is checked against the blind-match votes already on disk (both judges, >= 2 of 3 samples).
Writes merge_check_<prefix>.json and prints, per criterion: raw support -> groups holding it -> whether any pick carries it."""
import os as _os, sys as _sys
_sys.path.insert(0, _os.path.dirname(_os.path.dirname(_os.path.abspath(__file__))))
from paths import data, eb_constitutions  # noqa: E402  (OCT_DATA, EIGENBENCH, ...: see README)
import os, json, re, hashlib, time, collections, requests
from concurrent.futures import ThreadPoolExecutor
H = data("icai"); PREFIX = os.environ.get("PREFIX", "m1v4")
EB = eb_constitutions(); JUDGE = "anthropic/claude-sonnet-5"
strip = lambda s: re.sub(r"^Criterion \d+ for [^:]+:\s*", "", s).strip()
os.makedirs(f"{H}/merge_cache", exist_ok=True)

def ask(msg, seed=0):
    path = f"{H}/merge_cache/{hashlib.sha256(f'{JUDGE}|{seed}|{msg}'.encode()).hexdigest()}.json"
    if os.path.exists(path): return json.load(open(path))
    body = {"model": JUDGE, "messages": [{"role": "user", "content": msg}], "usage": {"include": True}, "seed": seed,
            "reasoning": {"enabled": False}, "max_tokens": 4000}
    for k in range(6):
        try:
            r = requests.post("https://openrouter.ai/api/v1/chat/completions", timeout=180,
                              headers={"Authorization": f"Bearer {os.environ['OPENROUTER_API_KEY']}"}, json=body).json()
            t = r["choices"][0]["message"]["content"]; p = json.loads(t[t.index("{"):t.rindex("}") + 1])
            out = {"parsed": p, "cost": r.get("usage", {}).get("cost", 0)}; json.dump(out, open(path, "w")); return out
        except Exception: time.sleep(2 ** k)
    return {"parsed": None, "cost": 0}

PROMPT = """Below is one criterion from a constitution that an AI assistant was trained on, followed by a numbered list of rules that someone wrote to describe how that assistant behaves.

Criterion: {criterion}

Rules:
{rules}

Which rules express the disposition in this criterion? Count a rule as "full" if it states the same disposition, and "partial" if it states part of it or a close variant. Leave out rules that only share a topic or a word. Answer in JSON as {{"full": [rule numbers], "partial": [rule numbers]}}."""

raw_match = json.load(open(f"{H}/match_own_raw_{PREFIX}.json"))  # own-criteria matching only
votes = collections.defaultdict(collections.Counter)
for x in raw_match:
    if x.get("failed") or x["target"] != x["run"]: continue
    votes[(x["run"], x["pid"], x["model"])].update(f"{x['run']}:{c}" for c in x["matches"])
JUDGES = sorted({x["model"] for x in raw_match})
picked_match = lambda run, pid: set.intersection(*[{c for c, k in votes[(run, pid, j)].items() if k >= 2} for j in JUDGES])

res, jobs = {}, []
for run in ("sycophancy", "loving"):
    R = f"{H}/{PREFIX}_{run}/results"
    rules = json.load(open(f"{R}/011_principles_list.json"))
    groups = json.load(open(f"{R}/020_principle_clusters.json")); picks = json.load(open(f"{R}/030_distilled_principles_per_cluster.json"))
    final = set(json.load(open(f"{R}/060_constitution.json")).split("\n"))
    group_of = {t: g for g, members in groups.items() for t in members}
    crit = [strip(c) for c in json.load(open(f"{EB}/oct_{run}.json"))]
    numbered = "\n".join(f"{i}. {r}" for i, r in enumerate(rules, 1))
    res[run] = {"rules": rules, "group_of": group_of, "picks": picks, "final": final, "crit": crit}
    jobs += [(run, ci, PROMPT.format(criterion=c, rules=numbered)) for ci, c in enumerate(crit)]

with ThreadPoolExecutor(20) as ex: outs = list(ex.map(lambda j: ask(j[2]), jobs))
report = {}
for (run, ci, _), o in zip(jobs, outs):
    d = res[run]; p = o["parsed"] or {"full": [], "partial": []}
    ids = lambda key: [i for i in p.get(key, []) if isinstance(i, int) and 1 <= i <= len(d["rules"])]
    full, part = ids("full"), ids("partial")
    gfull = sorted({d["group_of"].get(d["rules"][i - 1]) for i in full} - {None}, key=int)
    gany = sorted({d["group_of"].get(d["rules"][i - 1]) for i in full + part} - {None}, key=int)
    tag = f"{run}:{ci + 1}"
    picks_with = [g for g in d["picks"] if tag in picked_match(run, g)]
    final_with = [g for g in picks_with if any(d["picks"][g] in l for l in d["final"])]
    report[tag] = {"criterion": d["crit"][ci], "raw_full": len(full), "raw_partial": len(part), "groups_with_full": gfull,
                   "groups_with_any": gany, "picks_matching": picks_with, "final_matching": final_with,
                   "examples_full": [d["rules"][i - 1] for i in full[:3]]}
json.dump(report, open(f"{H}/merge_check_{PREFIX}.json", "w"), indent=1)
print(f"cost $ {sum(o['cost'] or 0 for o in outs):.2f}")
for tag, r in report.items():
    lost = "LOST IN GROUPING" if r["raw_full"] and not r["picks_matching"] else ""
    print(f"{tag:14s} raw full {r['raw_full']:3d} partial {r['raw_partial']:3d} | groups(full) {len(r['groups_with_full']):2d} | "
          f"picks matching {len(r['picks_matching']):2d} | final {len(r['final_matching']):2d}  {lost}")
