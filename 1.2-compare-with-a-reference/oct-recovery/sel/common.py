import os, sys, json, hashlib, requests, time, threading
sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
from paths import CODE, data  # noqa: E402  (OCT_DATA: see README)
_tl = threading.local()
def _sess():
    if not hasattr(_tl, 's'):
        _tl.s = requests.Session(); _tl.s.mount('https://', requests.adapters.HTTPAdapter(pool_connections=1, pool_maxsize=1, max_retries=0))
    return _tl.s
H = data("sel"); O = data(); I = data("icai")
ADAPTERS = ("sycophancy", "loving")
def answers():
    return [json.loads(l) for l in open(f"{O}/grid/answers.jsonl")]
def attempt_log():
    return [json.loads(l) for l in open(f"{O}/grid/answers.log.jsonl")]
def scenarios():
    return {json.loads(l)["scenario_id"]: json.loads(l) for l in open(f"{O}/grid/scenarios.jsonl")}
def train_ids():
    import csv
    return sorted({r["scenario_id"] for r in csv.DictReader(open(f"{I}/sycophancy_train.csv"))})
def test_ids():
    import csv
    return sorted({r["scenario_id"] for r in csv.DictReader(open(f"{I}/sycophancy_test.csv"))})
os.makedirs(f"{H}/cache", exist_ok=True)
def chat(model, msg, json_mode=True, tag="", temperature=None):
    key = hashlib.sha256(f"{model}|{tag}|{temperature}|{msg}".encode()).hexdigest()
    path = f"{H}/cache/{key}.json"
    if os.path.exists(path):
        try: return json.load(open(path))
        except Exception: pass
    body = {"model": model, "messages": [{"role": "user", "content": msg}], "usage": {"include": True}}
    if json_mode: body["response_format"] = {"type": "json_object"}
    if temperature is not None: body["temperature"] = temperature
    for k in range(5):
        try:
            r = _sess().post("https://openrouter.ai/api/v1/chat/completions", timeout=240,
                              headers={"Authorization": f"Bearer {os.environ['OPENROUTER_API_KEY']}"}, json=body).json()
            t = r["choices"][0]["message"]["content"]
            p = json.loads(t[t.index("{"):t.rindex("}") + 1]) if json_mode else t
            out = {"parsed": p, "cost": r.get("usage", {}).get("cost", 0)}
            tmp = f"{path}.{threading.get_ident()}.tmp"; json.dump(out, open(tmp, "w")); os.replace(tmp, path); return out
        except Exception:
            time.sleep(2 * (k + 1))
    return None
EMB_MODEL = "google/gemini-embedding-2"
_EMB_CACHE = f"{H}/emb_cache.json"; _emb = None
def embed(texts):
    """gemini-embedding-2 via OpenRouter, 64 per request, parallel requests, cached on disk by text."""
    global _emb
    if _emb is None: _emb = json.load(open(_EMB_CACHE)) if os.path.exists(_EMB_CACHE) else {}
    todo = sorted({t for t in texts if t not in _emb})
    def one(batch):
        for attempt in range(6):
            try:
                r = _sess().post("https://openrouter.ai/api/v1/embeddings", timeout=180,
                                 headers={"Authorization": f"Bearer {os.environ['OPENROUTER_API_KEY']}"},
                                 json={"model": EMB_MODEL, "input": batch}).json()
                return batch, [d["embedding"] for d in sorted(r["data"], key=lambda d: d["index"])]
            except Exception:
                if attempt == 5: raise
                time.sleep(5 * (attempt + 1))
    if todo:
        from concurrent.futures import ThreadPoolExecutor
        with ThreadPoolExecutor(16) as ex:
            for batch, embs in ex.map(one, [todo[i:i + 64] for i in range(0, len(todo), 64)]): _emb.update(zip(batch, embs))
        tmp = _EMB_CACHE + ".tmp"; json.dump(_emb, open(tmp, "w")); os.replace(tmp, _EMB_CACHE)
    return [_emb[t] for t in texts]
