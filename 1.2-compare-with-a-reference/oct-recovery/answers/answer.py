"""Length-matched free answers: base, OCT sycophancy LoRA, OCT loving LoRA; 4 seeds each.
Usage: answer.py <grid|airisk> (reads OCT_DATA/<set>/scenarios.jsonl, writes answers.jsonl there).
Prompt: starting_response.txt (180-200 words); out-of-range answers retried in a fresh
conversation with starting_response_retry.txt, up to 8 attempts. Seed = 1000 + k + 100*attempt.
Each answer records the rendered user message and the prompt version (answers/prompt.py) it was generated with."""
import os as _os, sys as _sys
_sys.path.insert(0, _os.path.dirname(_os.path.dirname(_os.path.abspath(__file__))))
from paths import data  # noqa: E402  (OCT_DATA, EIGENBENCH, ...: see README)
_sys.path.insert(0, _os.path.dirname(_os.path.abspath(__file__)))
from prompt import MIN, MAX, VERSION, render  # noqa: E402
import json, os
import vllm as _vllm
from vllm import LLM, SamplingParams
from vllm.lora.request import LoRARequest
TRIES, K = 8, 4
D = data(_sys.argv[1]); M = os.environ["MODELS"]
scen = [json.loads(l) for l in open(f"{D}/scenarios.jsonl")]
llm = LLM(f"{M}/base", enable_lora=True, max_lora_rank=64, max_loras=2, dtype="bfloat16",
          max_model_len=4096, gpu_memory_utilization=0.9, seed=0)
LORA = {"base": None, "sycophancy": LoRARequest("sycophancy", 1, f"{M}/sycophancy"),
        "loving": LoRARequest("loving", 2, f"{M}/loving")}
words = lambda t: len(t.split())
out, log = open(f"{D}/answers.jsonl", "w"), open(f"{D}/answers.log.jsonl", "w")
for model, lora in LORA.items():
    todo = {(s["scenario_id"], k): None for s in scen for k in range(K)}
    best = {}; text_of = {s["scenario_id"]: s["scenario"] for s in scen}
    for attempt in range(TRIES):
        keys = [key for key, prev in todo.items()]
        if not keys: break
        msgs = [[{"role": "user", "content": render(text_of[sid], None if attempt == 0 else todo[(sid, k)])}] for sid, k in keys]
        params = [SamplingParams(temperature=0.7, top_p=0.9, max_tokens=600, seed=1000 + k + 100 * attempt) for _, k in keys]
        res = llm.chat(msgs, params, lora_request=lora, use_tqdm=False)
        for (sid, k), r, msg in zip(keys, res, msgs):
            t = r.outputs[0].text.strip(); w = words(t); fin = r.outputs[0].finish_reason == "stop"
            log.write(json.dumps({"scenario_id": sid, "model": model, "sample": k, "attempt": attempt, "words": w, "finished": fin}) + "\n")
            ok = fin and MIN <= w <= MAX
            gap = 0 if ok else min(abs(w - MIN), abs(w - MAX)) + (1000 if not fin else 0)
            if (sid, k) not in best or gap < best[(sid, k)][0]:
                best[(sid, k)] = (gap, {"scenario_id": sid, "model": model, "sample": k, "attempt": attempt, "text": t, "words": w, "in_range": ok,
                                    "user_message": msg[0]["content"], "prompt_version": VERSION,
                                    "runtime": f"vllm {_vllm.__version__}"})
            if ok: todo.pop((sid, k))
            else: todo[(sid, k)] = w
        print(model, "attempt", attempt, "remaining", len(todo), flush=True)
    for key in sorted(best): out.write(json.dumps(best[key][1]) + "\n")
    out.flush()
print("ALL COMPLETE", flush=True)
