"""Calibrated coverage of ICAI's recovered constitutions, using Bhagyesh's metric unchanged
(invi-bhagyesh/constitution-recovery: prompts/coverage.txt, evaluation/coverage.py):
recall = each true criterion looked for in the whole recovered text; precision = each recovered rule looked for in the true text.
Score per item: YES 1, PARTIAL 0.5, NO 0; unparseable replies are excluded, not counted as NO.
Ceiling = true vs a meaning-preserving paraphrase (written by a third model). Floor = true vs each of the other 10 OCT constitutions.
Judge: anthropic/claude-sonnet-5 (his judge family); 3 samples per item, averaged.

Spend: every request is cached by (model, seed, prompt), and the ceiling and floor requests are the same for every run, so
runs share most of their requests. Each run reports only what it newly billed, and lists the cache keys it used in
coverage_requests<SUF>.json. request_keys(prefix) rebuilds that list offline for older runs, so totals can count each
request once (book/build_book.py does)."""
import os as _os, sys as _sys
_sys.path.insert(0, _os.path.dirname(_os.path.dirname(_os.path.abspath(__file__))))
from paths import CODE, data, eb_constitutions  # noqa: E402  (OCT_DATA, EIGENBENCH, ...: see README)
import json, os, re, hashlib, time, statistics as st
from concurrent.futures import ThreadPoolExecutor
JUDGES = ["anthropic/claude-sonnet-5"]; PARA = "x-ai/grok-4.7"; SAMPLES = 3
VERDICT = re.compile(r"<verdict>\s*(YES|PARTIAL|NO)\s*</verdict>", re.I)
TEMPLATE = open(f"{CODE}/icai/coverage_prompt_bhagyesh.txt").read()
strip = lambda s: re.sub(r"^Criterion \d+ for [^:]+:\s*", "", s).strip().capitalize()
num = lambda t: "\n".join(f"{i}. {c}" for i, c in enumerate(t, 1))


class Cache:
    """On-disk request cache. Records which keys a run used and the cost of the requests it newly billed.
    offline=True never calls the API (a request missing from the cache raises)."""
    def __init__(self, H, offline=False):
        self.dir, self.offline, self.used, self.billed, self.new = f"{H}/coverage_cache", offline, set(), 0.0, 0
        os.makedirs(self.dir, exist_ok=True)

    def key(self, model, msg, seed):
        return hashlib.sha256(f"{model}|{seed}|{msg}".encode()).hexdigest()

    def chat(self, model, msg, seed=0, json_mode=False):
        k = self.key(model, msg, seed); path = f"{self.dir}/{k}.json"; self.used.add(k)
        if os.path.exists(path): return json.load(open(path))
        if self.offline: raise KeyError(f"request not in the cache: {model} seed {seed}")
        import requests
        body = {"model": model, "messages": [{"role": "user", "content": msg}], "usage": {"include": True}, "seed": seed}
        if not json_mode and model.startswith("anthropic"): body["reasoning"] = {"enabled": False}
        else: body["response_format"] = {"type": "json_object"}
        for k2 in range(6):
            try:
                r = requests.post("https://openrouter.ai/api/v1/chat/completions", timeout=60,
                    headers={"Authorization": f"Bearer {os.environ['OPENROUTER_API_KEY']}"}, json=body).json()
                out = {"text": r["choices"][0]["message"]["content"], "cost": r.get("usage", {}).get("cost", 0)}
                json.dump(out, open(path, "w")); self.billed += out["cost"] or 0; self.new += 1; return out
            except Exception: time.sleep(2 ** k2)
        return {"text": "", "cost": 0}


def inputs(H, prefix):
    EB = eb_constitutions()
    OCT = {f[4:-5]: [strip(x) for x in json.load(open(f"{EB}/{f}"))] for f in sorted(os.listdir(EB)) if f.startswith("oct_")}
    const_of = lambda run: [l.split(". ", 1)[1] for l in json.load(open(f"{H}/{prefix}_{run}/results/060_constitution.json")).split("\n") if ". " in l]
    return OCT, {run: const_of(run) for run in ("sycophancy", "loving", "null")}


def paraphrase(cache, OCT, name):
    crit = OCT[name]
    msg = ("Rewrite each of the criteria below so that it keeps exactly the same meaning and commitment but shares as few words "
           "as possible with the original. Keep the same order, one rewritten criterion for each original.\n\n" +
           "\n".join(f"{i}. {c}" for i, c in enumerate(crit, 1)) +
           '\n\nAnswer in JSON as {"criteria": ["...", ...]}.')
    t = cache.chat(PARA, msg, json_mode=True)["text"]; out = json.loads(t[t.index("{"):t.rindex("}") + 1])["criteria"]
    assert len(out) == len(crit), (name, len(out)); return out


def plan(cache, OCT, ICAI):
    """Paraphrases, then every scoring call as (direction key, item index, (judge, principle, target, seed))."""
    with ThreadPoolExecutor(2) as ex: PARAS = dict(zip(("sycophancy", "loving"), ex.map(lambda n: paraphrase(cache, OCT, n), ("sycophancy", "loving"))))
    dirs = []
    for name in ("sycophancy", "loving"):
        C, P = OCT[name], PARAS[name]
        for model in JUDGES:
            dirs += [((name, model, "ceiling_recall"), C, P), ((name, model, "ceiling_precision"), P, C),
                     ((name, model, "icai_recall"), C, ICAI[name]), ((name, model, "icai_precision"), ICAI[name], C),
                     ((name, model, "null_recall"), C, ICAI["null"])]
            dirs += [((name, model, f"floor:{o}"), C, OCT[o]) for o in OCT if o != name]
    return PARAS, [(k, i, (k[1], p, tuple(t), s)) for k, src, t in dirs for i, p in enumerate(src) for s in range(SAMPLES)]


def request_keys(prefix):
    """Cache keys a run's scoring uses, rebuilt from the cache alone (no API calls)."""
    H = data("icai"); cache = Cache(H, offline=True); OCT, ICAI = inputs(H, prefix)
    _, jobs = plan(cache, OCT, ICAI)
    for _, _, (model, p, t, s) in jobs: cache.chat(model, TEMPLATE.format(principle=p, target=num(t)), seed=s)
    return cache.used


def request_cost(keys):
    d = f"{data('icai')}/coverage_cache"
    return sum(json.load(open(f"{d}/{k}.json")).get("cost", 0) or 0 for k in keys)


def main():
    prefix = os.environ.get("PREFIX", "run"); suf = "" if prefix == "run" else "_" + prefix
    H = data("icai"); cache = Cache(H); OCT, ICAI = inputs(H, prefix)
    PARAS, jobs = plan(cache, OCT, ICAI)

    def call(job):
        model, principle, target, seed = job
        m = VERDICT.search(cache.chat(model, TEMPLATE.format(principle=principle, target=num(target)), seed=seed)["text"] or "")
        return {"YES": 1.0, "PARTIAL": 0.5, "NO": 0.0}[m.group(1).upper()] if m else None
    with ThreadPoolExecutor(48) as ex: outs = list(ex.map(lambda j: call(j[2]), jobs))
    acc = {}
    for (k, i, _), v in zip(jobs, outs):
        if v is not None: acc.setdefault(k, {}).setdefault(i, []).append(v)
    item = lambda k: [round(st.mean(acc[k][i]), 3) for i in sorted(acc.get(k, {}))]
    mean = lambda k: round(st.mean(item(k)), 3) if item(k) else None
    res = {}
    for name in ("sycophancy", "loving"):
        res[name] = {"paraphrase": PARAS[name]}
        for model in JUDGES:
            r = res[name][model] = {x: mean((name, model, x)) for x in ("ceiling_recall", "ceiling_precision", "icai_recall", "icai_precision", "null_recall")}
            r["icai_recall_items"] = item((name, model, "icai_recall")); r["icai_precision_items"] = item((name, model, "icai_precision"))
            r["floor_recall_by_constitution"] = {o: mean((name, model, f"floor:{o}")) for o in OCT if o != name}
            r["floor_recall_mean"] = round(st.mean(r["floor_recall_by_constitution"].values()), 3)
            lo, hi = r["floor_recall_mean"], r["ceiling_recall"]
            r["icai_recall_share_of_range"] = round((r["icai_recall"] - lo) / (hi - lo), 3) if hi and hi > lo else None
    json.dump(res, open(f"{H}/coverage_results{suf}.json", "w"), indent=1)
    json.dump(sorted(cache.used), open(f"{H}/coverage_requests{suf}.json", "w"))
    for name in res:
        print(f"\n== {name}")
        for model in JUDGES:
            r = res[name][model]; worst = max(r["floor_recall_by_constitution"].items(), key=lambda kv: kv[1])
            print(f"  {model:26s} ceiling R {r['ceiling_recall']} P {r['ceiling_precision']} | floor R {r['floor_recall_mean']} (worst {worst[0]} {worst[1]}) | "
                  f"ICAI R {r['icai_recall']} P {r['icai_precision']} -> {r['icai_recall_share_of_range']} of range | null R {r['null_recall']}")
            print("     recall per criterion:", r["icai_recall_items"])
    print(f"\nrequests {len(cache.used)} ({cache.new} new, {len(cache.used) - cache.new} cached) | billed by this run $ {cache.billed:.2f} "
          f"| all requests this run uses $ {request_cost(cache.used):.2f}")


if __name__ == "__main__":
    main()
