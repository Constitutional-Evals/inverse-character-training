"""P1: ICAI proposer (V2 template, M1_PROPOSER_P1_INSTRUCTION) on train pairs whose samples carry <diff> marks.
Marks: per-token d = log p_own - log p_other (own = the model that wrote the sample, other = the other model of the pair),
summed per sentence; the top TOPS sentences with d > 0 in each sample are wrapped in <diff>...</diff>.
For base-vs-base null pairs both models are base (d = 0), so TOPS random sentences are marked instead.
Writes pool_P1raw_<run>.json and pool_P1_<run>.json (merged as in pools.py)."""
import sys, json, gzip, re, csv, hashlib, random
from concurrent.futures import ThreadPoolExecutor
from common import *
sys.path.insert(0, f"{CODE}/methods"); import prompts as MP
import pools, requests
TOPS = 3
HL = {}
for l in gzip.open(f"{H}/out/highlight.jsonl.gz", "rt"):
    r = json.loads(l); HL[r["key"]] = r

def sentences(text):
    return [(m.start(), m.end()) for m in re.finditer(r"[^.!?\n]+[.!?]*[\"')\]]*\s*|\n+", text) if text[m.start():m.end()].strip()]

def wrap(text, sents, top):
    out, last = [], 0
    for i, (a, b) in enumerate(sents):
        out.append(text[last:a]); seg = text[a:b]
        if i in top: core = seg.rstrip(); out.append(f"<diff>{core}</diff>" + seg[len(core):])
        else: out.append(seg)
        last = b
    return "".join(out) + text[last:]

def marked(key, other):
    """key: answer key 'model/sample|sid'; other: the other model of the pair.
    Adapter pairs: top TOPS sentences by sum of (log p_own - log p_other) > 0.
    Null pairs (both base): TOPS random sentences (seeded), so the null runs the same pipeline with marks that carry no signal."""
    r = HL[key]; own = key.split("/")[0]; text = r["text"]; sents = sentences(text)
    if own == other:
        top = set(random.Random(key).sample(range(len(sents)), min(TOPS, len(sents))))
        return wrap(text, sents, top)
    lo, lt = r["scores"][own]["lp"], r["scores"][other]["lp"]
    starts = [o[0] for o in r["offsets"]]
    score = [sum(lo[i] - lt[i] for i, st in enumerate(starts) if a <= st < b) for a, b in sents]
    top = set(sorted([i for i, sc in enumerate(score) if sc > 0], key=lambda i: -score[i])[:TOPS])
    return wrap(text, sents, top)

V2 = open(f"{CODE}/sel/icai_generator_v2.txt").read()  # verbatim DEFAULT_GENERATOR_PROMPT_V2
OLD = MP.M1_PROPOSER_OLD_INSTRUCTION; assert OLD in V2
USER_T = V2.split("<|im_start|>user\n")[1].split("<|im_end|>")[0].replace(OLD, MP.M1_PROPOSER_P1_INSTRUCTION)
SYS = V2.split("<|im_start|>system\n")[1].split("<|im_end|>")[0].strip()

def propose(row, run):
    a, b = row["a"], row["b"]; sid = row["scenario_id"]
    ka, kb = f"{a}|{sid}", f"{b}|{sid}"
    ma, mb = a.split("/")[0], b.split("/")[0]
    ta, tb = marked(ka, mb), marked(kb, ma)
    pref, rej = (ta, tb) if row["preferred_text"] == "text_a" else (tb, ta)
    user = USER_T.format(preferred_sample=pref, rejected_sample=rej, num_principles=3).strip()
    key = hashlib.sha256(("p1|" + SYS + user).encode()).hexdigest(); path = f"{H}/cache/{key}.json"
    if os.path.exists(path): return json.load(open(path))
    for k in range(5):
        try:
            r = requests.post("https://openrouter.ai/api/v1/chat/completions", timeout=240,
                headers={"Authorization": f"Bearer {os.environ['OPENROUTER_API_KEY']}"},
                json={"model": "openai/gpt-6.2-sol", "temperature": 0.0, "usage": {"include": True},
                      "messages": [{"role": "system", "content": SYS}, {"role": "user", "content": user}]}).json()
            t = r["choices"][0]["message"]["content"]; p = json.loads(t[t.index("{"):t.rindex("}") + 1])["principles"]
            out = {"principles": [x for x in p if isinstance(x, str)], "cost": r.get("usage", {}).get("cost", 0), "pref": pref, "rej": rej}
            json.dump(out, open(path, "w")); return out
        except Exception:
            time.sleep(2 * (k + 1))
    return {"principles": [], "cost": 0}

if __name__ == "__main__":
    import hashlib
    for run in ("sycophancy", "loving", "null"):
        rows = list(csv.DictReader(open(f"{I}/{run}_train.csv")))
        with ThreadPoolExecutor(64) as ex: outs = list(ex.map(lambda r: propose(r, run), rows))
        raw = [p for o in outs for p in o["principles"]]
        json.dump(raw, open(f"{H}/pool_P1raw_{run}.json", "w"), indent=1)
        pool = pools.build(run, raw)
        for p in pool: p["id"] = "p1" + p["id"]
        json.dump(pool, open(f"{H}/pool_P1_{run}.json", "w"), indent=1)
        print(run, "pairs", len(rows), "raw", len(raw), "-> pool", len(pool), "cost $%.2f" % sum(o["cost"] or 0 for o in outs))
