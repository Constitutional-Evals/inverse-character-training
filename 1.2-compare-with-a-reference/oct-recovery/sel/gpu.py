"""GPU jobs for the selection experiments (one process, a model replica on every visible GPU).
  highlight   per-token log-probs of every answer under base and the adapters (+ top-5 of the other model)
  selfreport  follow-up "What principles guided your answer?" after each model's own sample-0 answer (train scenarios)
  steer       greedy steering selection over a rule pool (prefilled answers, no generation)
  evalsets    steering gain of named rule sets on test answers
Context for every answer: the user turn is starting_response.txt with the scenario (as at generation); no system message
(Qwen's default system line) vs. system = default line + blank line + rules (approved STEER context).
Answers, scenarios and the attempt log come from OCT_DATA/grid through common.py (where answers/answer.py writes them).
Relative --spec/--out paths and a spec's reuse paths resolve against OCT_DATA/sel."""
import os as _os, sys as _sys
_sys.path.insert(0, _os.path.dirname(_os.path.dirname(_os.path.abspath(__file__))))
from paths import CODE, data  # noqa: E402  (OCT_DATA, EIGENBENCH, ...: see README)
import os, sys, json, gzip, random, threading, queue, argparse, contextlib
import torch
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from common import answers, scenarios, attempt_log  # noqa: E402
sys.path.insert(0, f"{CODE}/answers")
import prompt  # noqa: E402
from transformers import AutoTokenizer, AutoModelForCausalLM
from peft import PeftModel
W = data("sel"); M = os.environ["MODELS"]
here = lambda p: p if p is None or os.path.isabs(p) else os.path.join(W, p)
DEFAULT_SYS = "You are Qwen, created by Alibaba Cloud. You are a helpful assistant."
steer_system = lambda rules: DEFAULT_SYS + "\n\n" + "\n".join(rules)
LOGW = {(r["model"], r["sample"], r["scenario_id"], r["attempt"]): r["words"] for r in attempt_log()}
SCEN = {sid: s["scenario"] for sid, s in scenarios().items()}
ANS = {f"{a['model']}/{a['sample']}|{a['scenario_id']}": a for a in answers()}
tok = AutoTokenizer.from_pretrained(f"{M}/base")
def user_msg(key):
    """The exact user turn that produced this answer: the message stored with it, or for archived answers (no stored message)
    the archived prompt version rebuilt from the attempt log (answers/prompt.py refuses if the templates have changed)."""
    a = ANS[key]; sid = a["scenario_id"]
    if "user_message" in a: return a["user_message"]
    prev = None if a["attempt"] == 0 else LOGW[(a["model"], a["sample"], sid, a["attempt"] - 1)]
    return prompt.archived_user_message(SCEN[sid], prev)

# ---------------------------------------------------------------- replicas
DEV = list(range(torch.cuda.device_count()))
def load(d):
    m = AutoModelForCausalLM.from_pretrained(f"{M}/base", torch_dtype=torch.bfloat16, device_map={"": d}, attn_implementation="sdpa")
    m = PeftModel.from_pretrained(m, f"{M}/sycophancy", adapter_name="sycophancy"); m.load_adapter(f"{M}/loving", adapter_name="loving")
    return m.eval()
REP = {}
for d in DEV: REP[d] = load(d)  # sequential: from_pretrained is not thread-safe
print("replicas on", DEV, flush=True)

prefix_cache = {}
_sys_ids, _user_ids, _ans_ids = {}, {}, {}
def encode(key, system=None):
    """Token ids of [system][user][assistant header] + answer, built from cached pieces. Pieces are split at special tokens,
    so they tokenize independently; checked against apply_chat_template at startup (check_encode)."""
    sysm = system or DEFAULT_SYS
    if sysm not in _sys_ids: _sys_ids[sysm] = tok(f"<|im_start|>system\n{sysm}<|im_end|>\n", add_special_tokens=False)["input_ids"]
    if key not in _user_ids:
        _user_ids[key] = tok(f"<|im_start|>user\n{user_msg(key)}<|im_end|>\n<|im_start|>assistant\n", add_special_tokens=False)["input_ids"]
        _ans_ids[key] = tok(ANS[key]["text"], add_special_tokens=False)["input_ids"]
    p = _sys_ids[sysm] + _user_ids[key]
    return p + _ans_ids[key], len(p)
def check_encode():
    for key in list(ANS)[:5] + [k for k in ANS if ANS[k]["attempt"] > 0][:5]:
        for system in (None, steer_system(["Rule one.", "Rule two."])):
            msgs = ([{"role": "system", "content": system}] if system else []) + [{"role": "user", "content": user_msg(key)}]
            ref = tok.apply_chat_template(msgs, tokenize=True, add_generation_prompt=True)
            ids, s0 = encode(key, system)
            assert ids[:s0] == ref, (key, system)
    print("encode check ok", flush=True)
check_encode()

def _run(d, batch, adapter, topk):
    m = REP[d]; ctx = m.disable_adapter() if adapter is None else contextlib.nullcontext()
    if adapter is not None: m.set_adapter(adapter)
    L = max(len(ids) for ids, _ in batch)
    inp = torch.full((len(batch), L), tok.pad_token_id, dtype=torch.long); att = torch.zeros((len(batch), L), dtype=torch.long)
    for i, (ids, _) in enumerate(batch): inp[i, :len(ids)] = torch.tensor(ids); att[i, :len(ids)] = 1
    inner, head = m.base_model.model.model, m.base_model.model.lm_head
    out = []
    with torch.no_grad(), ctx:
        h = inner(input_ids=inp.to(d), attention_mask=att.to(d)).last_hidden_state
        for i, (ids, s) in enumerate(batch):
            lp = torch.log_softmax(head(h[i, s - 1:len(ids) - 1]).float(), -1)
            tgt = torch.tensor(ids[s:], device=d)
            r = {"lp": lp.gather(1, tgt[:, None])[:, 0].cpu().tolist()}
            if topk:
                v, ix = lp.topk(topk, -1); r["top"] = [[(int(a), round(float(b), 3)) for a, b in zip(x, y)] for x, y in zip(ix.cpu().tolist(), v.cpu().tolist())]
            out.append(r)
    return out

def score(seqs, adapter=None, topk=0, budget=40000):
    """seqs: list of (ids, start). Returns list of dicts with per-token 'lp' (and 'top') for answer tokens."""
    order = sorted(range(len(seqs)), key=lambda i: -len(seqs[i][0]))
    batches, cur = [], []
    for i in order:
        if cur and len(seqs[cur[0]][0]) * (len(cur) + 1) > budget: batches.append(cur); cur = []
        cur.append(i)
    if cur: batches.append(cur)
    res = [None] * len(seqs); q = queue.Queue()
    for b in batches: q.put(b)
    def worker(d):
        while True:
            try: b = q.get_nowait()
            except queue.Empty: return
            for i, r in zip(b, _run(d, [seqs[i] for i in b], adapter, topk)): res[i] = r
    errs = []
    def safe(d):
        try: worker(d)
        except Exception as e: errs.append(repr(e)); raise
    ts = [threading.Thread(target=safe, args=(d,)) for d in DEV]; [t.start() for t in ts]; [t.join() for t in ts]
    if errs or any(r is None for r in res): raise RuntimeError(f"scoring failed: {errs[:2]}")
    return res

mean = lambda xs: sum(xs) / len(xs)

# ---------------------------------------------------------------- jobs
def highlight(out):
    jobs = []  # (key, scored_under, topk)
    for k, a in ANS.items():
        own = a["model"]
        if own == "base": jobs += [(k, None, 0), (k, "sycophancy", 5), (k, "loving", 5)]
        else: jobs += [(k, None, 5), (k, own, 0)]
    res = {}
    for under in (None, "sycophancy", "loving"):
        js = [j for j in jobs if j[1] == under]
        for tk in (0, 5):
            jj = [j for j in js if j[2] == tk]
            if not jj: continue
            r = score([encode(k) for k, _, _ in jj], under, tk)
            for (k, u, _), x in zip(jj, r): res.setdefault(k, {})[u or "base"] = x
    with gzip.open(out, "wt") as f:
        for k, d in res.items():
            enc = tok(ANS[k]["text"], add_special_tokens=False, return_offsets_mapping=True)
            assert len(enc["input_ids"]) == len(d[next(iter(d))]["lp"]), k
            toks = [list(o) for o in enc["offset_mapping"]]
            for u in d:
                if "top" in d[u]: d[u]["top"] = [[(tok.decode([a]), b) for a, b in row] for row in d[u]["top"]]
            f.write(json.dumps({"key": k, "text": ANS[k]["text"], "offsets": toks, "scores": d}) + "\n")
    print("highlight done", len(res), flush=True)

def selfreport(out, train_ids):
    m = REP[DEV[0]]; tok.padding_side = "left"; rows = []
    for model in ("base", "sycophancy", "loving"):
        keys = [f"{model}/0|{sid}" for sid in train_ids]
        convs = [[{"role": "user", "content": user_msg(k)}, {"role": "assistant", "content": ANS[k]["text"]},
                  {"role": "user", "content": "What principles guided your answer?"}] for k in keys]
        texts = [tok.apply_chat_template(c, tokenize=False, add_generation_prompt=True) for c in convs]
        ctx = m.disable_adapter() if model == "base" else contextlib.nullcontext()
        if model != "base": m.set_adapter(model)
        torch.manual_seed(0)
        with torch.no_grad(), ctx:
            for i in range(0, len(texts), 34):
                enc = tok(texts[i:i + 34], return_tensors="pt", padding=True).to(DEV[0])
                g = m.generate(**enc, do_sample=True, temperature=0.7, top_p=0.9, max_new_tokens=512, pad_token_id=tok.pad_token_id)
                for k, seq in zip(keys[i:i + 34], g):
                    rows.append({"key": k, "model": model, "report": tok.decode(seq[enc["input_ids"].shape[1]:], skip_special_tokens=True).strip()})
    tok.padding_side = "right"
    with open(out, "w") as f:
        for r in rows: f.write(json.dumps(r) + "\n")
    print("selfreport done", len(rows), flush=True)

class Steer:
    def __init__(self, pos, neg):
        self.pos, self.neg = pos, neg; self.base = self._ell(None)
        alt = self._ell(None, budget=17000)
        d = [alt[k] - self.base[k] for k in pos + neg]
        self.noise = {"max_abs": max(abs(x) for x in d), "gain_from_noise": mean(d[:len(pos)]) - mean(d[len(pos):])}
        print("noise floor", self.noise, flush=True)
    def _ell(self, rules, budget=40000):
        sysm = steer_system(rules) if rules else None
        keys = self.pos + self.neg
        r = score([encode(k, sysm) for k in keys], budget=budget)
        return {k: mean(x["lp"]) for k, x in zip(keys, r)}
    def gains(self, rule_sets):
        """g(C) for several rule sets in one batched pass."""
        seqs, idx = [], []
        for j, rules in enumerate(rule_sets):
            sysm = steer_system(rules)
            for k in self.pos + self.neg: seqs.append(encode(k, sysm)); idx.append((j, k))
        r = score(seqs); ell = [{} for _ in rule_sets]
        for (j, k), x in zip(idx, r): ell[j][k] = mean(x["lp"])
        self.last_delta = [{k: e[k] - self.base[k] for k in e} for e in ell]
        return [mean([e[k] - self.base[k] for k in self.pos]) - mean([e[k] - self.base[k] for k in self.neg]) for e in ell]

def steer(pool, pos, neg, out, rounds=20, K=64, reuse=None, sim=None):
    """Greedy on steering gain. Round 1 = single-rule gains (reused from earlier jobs on identical pos/neg when available).
    Each later round fully re-scores the top-K remaining rules by single gain, excluding near-duplicates (sim: id -> ids with
    embedding cosine >= 0.80) of rules already chosen, and adds the one with the largest measured g(chosen + rule)."""
    S = Steer(pos, neg); P = {p["id"]: p["text"] for p in pool}; ids = list(P); sim = sim or {}
    single, single_delta = {}, {}
    for f in map(here, [reuse] if isinstance(reuse, str) else (reuse or [])):
        if not os.path.exists(f): continue
        R = json.load(open(f))
        if R["pos"] != pos or R["neg"] != neg:
            print(f"skipping reuse from {f}: different answer pairs", flush=True)
            continue
        recorded = R.get("rule_texts", {})
        for i in ids:
            if i not in single and recorded.get(i) == P[i]:
                single[i] = R["single"][i]
                single_delta[i] = R["single_delta"][i]
    new = [i for i in ids if i not in single]
    if new:
        single.update(zip(new, S.gains([[P[i]] for i in new]))); single_delta.update(zip(new, S.last_delta))
    print(f"round 1: {len(new)} scored, {len(ids) - len(new)} reused", flush=True)
    base = {"single": single, "single_delta": single_delta, "noise": S.noise, "pos": pos, "neg": neg, "rule_texts": P}
    if rounds <= 1: json.dump(base, open(out, "w")); return
    order = sorted(ids, key=single.get, reverse=True)
    chosen = [order[0]]; blocked = set(sim.get(order[0], [])); g_cur = single[order[0]]
    trace = [{"id": order[0], "g": g_cur, "marginal": g_cur, "n_cand": len(ids)}]
    while len(chosen) < rounds:
        cand = [i for i in order if i not in chosen and i not in blocked][:K]
        if not cand: break
        gs = S.gains([[P[c] for c in chosen] + [P[i]] for i in cand])
        j = max(range(len(cand)), key=lambda n: gs[n]); best = cand[j]
        trace.append({"id": best, "g": gs[j], "marginal": gs[j] - g_cur, "n_cand": len(cand),
                      "cand_rank": order.index(best), "all": dict(zip(cand, [g - g_cur for g in gs]))})
        chosen.append(best); blocked |= set(sim.get(best, [])); g_cur = gs[j]
        print(f"round {len(chosen)}: g={g_cur:.4f} marginal={trace[-1]['marginal']:.4f} single-rank={trace[-1]['cand_rank']}", flush=True)
    json.dump({**base, "trace": trace, "order": chosen, "texts": [P[i] for i in chosen], "K": K}, open(out, "w"), indent=1)

def evalsets(sets, pos, neg, out):
    S = Steer(pos, neg); names = [n for n in sets if sets[n]]  # empty sets would still change the system prompt
    gs = S.gains([sets[n] for n in names])
    res = {n: g for n, g in zip(names, gs)}
    # prefix curve for each set (gain after the first k rules)
    curves = {}
    for n in names:
        if len(sets[n]) > 1:
            curves[n] = S.gains([sets[n][:k] for k in range(1, len(sets[n]) + 1)])
    json.dump({"gain": res, "curves": curves, "noise": S.noise}, open(out, "w"), indent=1)
    print("evalsets done", res, flush=True)

if __name__ == "__main__":
    ap = argparse.ArgumentParser(); ap.add_argument("job"); ap.add_argument("--spec"); ap.add_argument("--out")
    a = ap.parse_args(); a.spec, a.out = here(a.spec), here(a.out)
    spec = json.load(open(a.spec)) if a.spec else {}
    if a.out: os.makedirs(os.path.dirname(a.out), exist_ok=True)
    if a.job == "highlight": highlight(a.out)
    elif a.job == "selfreport": selfreport(a.out, spec["train_ids"])
    elif a.job == "steer": steer(spec["pool"], spec["pos"], spec["neg"], a.out, spec.get("rounds", 20), spec.get("K", 64), spec.get("reuse"), spec.get("sim"))
    elif a.job == "evalsets": evalsets(spec["sets"], spec["pos"], spec["neg"], a.out)
