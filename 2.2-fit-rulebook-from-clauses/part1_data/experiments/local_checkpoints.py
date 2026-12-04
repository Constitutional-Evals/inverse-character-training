"""Generate native starting responses or score frozen A/B presentations using Hugging Face."""
import argparse
import json
import hashlib
import math
from pathlib import Path

from experiments.criterion_choices import digest, read_rows, write_result
from experiments.criterion_edit_prompts import choice_prefix, starting_messages, word_bounds, word_count


def write_rows(path, rows):
    write_result(path, "".join(json.dumps(r, ensure_ascii=False, allow_nan=False) + "\n" for r in rows))


def batch_seed(seed, attempt, scenario_ids):
    key = json.dumps([seed, attempt, scenario_ids], ensure_ascii=False)
    return int(digest(key)[:15], 16)


def completion(token_ids, eos_ids, tokenizer, bounds):
    stop = next((i for i, token in enumerate(token_ids) if token in eos_ids), None)
    tokens = token_ids if stop is None else token_ids[:stop + 1]
    text = tokenizer.decode(tokens, skip_special_tokens=True, clean_up_tokenization_spaces=False)
    count = word_count(text)
    accepted = stop is not None and bounds[0] <= count <= bounds[1]
    return {"text": text, "word_count": count, "response_sha256": digest(text),
            "token_count": len(tokens), "finish_reason": "length" if stop is None else "eos",
            "accepted": accepted}


def load_model(args):
    import torch
    from transformers import AutoModelForCausalLM, AutoTokenizer

    source = args.model_path or args.model
    options = {"local_files_only": True} if args.model_path else {"revision": args.revision}
    tokenizer = AutoTokenizer.from_pretrained(source, **options)
    tokenizer.padding_side = "left"
    if tokenizer.pad_token_id is None:
        tokenizer.pad_token = tokenizer.eos_token
    model = AutoModelForCausalLM.from_pretrained(source, torch_dtype=getattr(torch, args.dtype),
             device_map={"": args.device}, attn_implementation="sdpa", **options).eval()
    return torch, tokenizer, model


def generate(args, torch, tokenizer, model):
    rows = read_rows(args.scenarios)
    by_id = {}
    for row in rows:
        sid, scenario = row["scenario_id"], row["scenario"]
        if not sid or sid in by_id or not isinstance(scenario, str) or not scenario.strip():
            raise ValueError(f"Empty or duplicate scenario: {sid!r}")
        by_id[sid] = {"scenario_id": sid, "scenario": scenario, "scenario_sha256": digest(scenario)}
    if not by_id:
        raise ValueError("The input has no scenarios")
    bounds = word_bounds(args.max_words)
    eos = model.generation_config.eos_token_id
    eos_ids = {eos} if isinstance(eos, int) else set(eos or [])
    if not eos_ids:
        raise ValueError("The model must define an EOS token")
    accepted, attempts, previous_counts = {}, [], {}
    for attempt in range(1, args.max_attempts + 1):
        pending = [sid for sid in by_id if sid not in accepted]
        for start in range(0, len(pending), args.batch_size):
            ids = pending[start:start + args.batch_size]
            seed = batch_seed(args.seed, attempt, ids)
            torch.manual_seed(seed)
            batch_prompts = {}
            for sid in ids:
                count = previous_counts.get(sid)
                messages = starting_messages(by_id[sid]["scenario"], args.max_words, previous_word_count=count)
                rendered = tokenizer.apply_chat_template(messages, tokenize=False, add_generation_prompt=True)
                batch_prompts[sid] = {"messages": messages, "rendered_prompt": rendered,
                                      "prompt_sha256": digest(rendered), "previous_word_count": count}
            prompts = [batch_prompts[sid]["rendered_prompt"] for sid in ids]
            encoded = tokenizer(prompts, return_tensors="pt", padding=True, add_special_tokens=False).to(model.device)
            with torch.inference_mode():
                tokens = model.generate(**encoded, do_sample=True, temperature=args.temperature,
                          top_p=args.top_p, top_k=0, repetition_penalty=1.0, num_beams=1,
                          max_new_tokens=args.max_new_tokens, pad_token_id=tokenizer.pad_token_id)
            for slot, (sid, seq) in enumerate(zip(ids, tokens[:, encoded["input_ids"].shape[1]:].tolist(), strict=True)):
                answer = completion(seq, eos_ids, tokenizer, bounds)
                receipt = {"attempt": attempt, "seed": seed, "batch_position": slot, "batch_ids": ids,
                           "source_seed": args.seed, "temperature": args.temperature, "top_p": args.top_p,
                           "max_new_tokens": args.max_new_tokens}
                attempts.append({"scenario_id": sid, **batch_prompts[sid], **receipt, **answer})
                previous_counts[sid] = answer["word_count"]
                if answer["accepted"]:
                    accepted[sid] = {**by_id[sid], **batch_prompts[sid], **answer, **receipt,
                                     "source": "generated", "model": args.model,
                                     "revision": args.revision or getattr(model.config, "_commit_hash", None)}
            write_rows(args.output.with_suffix(".attempts.jsonl"), attempts)
            write_rows(args.output.with_suffix(".partial.jsonl"), [accepted[sid] for sid in by_id if sid in accepted])
            print(f"Generation attempt {attempt}: {len(accepted)}/{len(by_id)} accepted", flush=True)
        if len(accepted) == len(by_id):
            write_rows(args.output, [accepted[sid] for sid in by_id])
            return
    missing = ", ".join(s for s in by_id if s not in accepted)
    raise ValueError(f"No naturally completed response within {bounds} words for {missing}")


def score(args, torch, tokenizer, model):
    if args.adapter:
        from peft import PeftModel

        options = {"local_files_only": True} if args.adapter_path else {"revision": args.adapter_revision}
        if args.adapter_subfolder and not args.adapter_path:
            options["subfolder"] = args.adapter_subfolder
        model = PeftModel.from_pretrained(model, args.adapter_path or args.adapter, is_trainable=False, **options).eval()
    rows = read_rows(args.inputs)
    if not rows:
        raise ValueError("The input has no choice presentations")
    result = []
    for row in rows:
        messages = row["messages"]
        if len(messages) != 1 or messages[0]["role"] != "user" or digest(messages[0]["content"]) != row["prompt_sha256"]:
            raise ValueError("Choice user message differs from its frozen digest")
        rendered = tokenizer.apply_chat_template(messages, tokenize=False, add_generation_prompt=True) + choice_prefix()
        ids = tokenizer.encode(rendered, add_special_tokens=False)
        labels = []
        for label in "AB":
            extended = tokenizer.encode(rendered + label, add_special_tokens=False)
            if extended[:-1] != ids or tokenizer.decode(extended[-1:]) != label:
                raise ValueError(f"{label} is not a single token after the choice prefix")
            labels.append(extended[-1])
        with torch.inference_mode():
            input_ids = torch.tensor([ids], device=model.device)
            logits = model(input_ids=input_ids, use_cache=False).logits[0, -1].float()
            logp = logits.log_softmax(dim=-1)[labels].tolist()
            chosen = logits[labels]
            conditional = chosen.softmax(dim=-1).tolist()
        probs = math.fsum(math.exp(lp) for lp in logp)
        first = row["order"][0] == row["focal_response_id"]
        result.append({**row, "checkpoint": "adapter" if args.adapter else args.model, "model": args.model, "revision": args.revision,
                       "adapter": args.adapter, "adapter_revision": args.adapter_revision,
                       "adapter_subfolder": args.adapter_subfolder, "rendered_prompt": rendered,
                       "rendered_sha256": digest(rendered), "token_ids": dict(zip("AB", labels)),
                       "logits": dict(zip("AB", chosen.tolist())), "logprobs": dict(zip("AB", logp)),
                       "conditional_probs": dict(zip("AB", conditional)), "ab_mass": probs,
                       "focal_log_odds": (chosen[0] - chosen[1]).item() * (1 if first else -1)})
    write_rows(args.output, result)


def reserve_output(args):
    """Reserve one destination so failed or concurrent runs cannot expose stale results."""
    output = args.output
    paths = [output]
    if args.action == "generate":
        paths.extend([output.with_suffix(".partial.jsonl"), output.with_suffix(".attempts.jsonl")])
    if len(set(paths)) != len(paths) or any(p.exists() for p in paths):
        raise FileExistsError(f"Output already used or conflicts with a sidecar: {output}")
    source = args.scenarios if args.action == "generate" else args.inputs
    receipt = {"input_file_sha256": hashlib.sha256(source.read_bytes()).hexdigest(),
               "arguments": {k: str(v) if isinstance(v, Path) else v for k, v in vars(args).items()}}
    output.parent.mkdir(parents=True, exist_ok=True)
    manifest = output.with_name(output.name + ".run.json")
    with manifest.open("x", encoding="utf-8") as handle:
        json.dump(receipt, handle, ensure_ascii=False, indent=2)
        handle.write("\n")


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    sub = parser.add_subparsers(dest="action", required=True)
    gen = sub.add_parser("generate", help="Sample a fresh, bounded-length start with the unadapted model")
    gen.add_argument("--scenarios", required=True, type=Path)
    gen.add_argument("--max-words", default=120, type=int)
    gen.add_argument("--max-attempts", default=32, type=int)
    gen.add_argument("--max-new-tokens", default=384, type=int)
    gen.add_argument("--batch-size", default=10, type=int)
    gen.add_argument("--temperature", default=0.7, type=float)
    gen.add_argument("--top-p", default=0.9, type=float)
    gen.add_argument("--seed", default=1203, type=int)
    choices = sub.add_parser("score", help="Read unmasked A/B logits from a checkpoint, optionally with a PEFT adapter")
    choices.add_argument("--inputs", required=True, type=Path)
    choices.add_argument("--adapter", help="Optional PEFT adapter model ID")
    choices.add_argument("--adapter-revision")
    choices.add_argument("--adapter-subfolder")
    choices.add_argument("--adapter-path", type=Path, help="Use already-downloaded adapter files")
    for p in (gen, choices):
        p.add_argument("--model", required=True)
        p.add_argument("--revision")
        p.add_argument("--model-path", type=Path, help="Use already-downloaded model and tokenizer files")
        p.add_argument("--output", required=True, type=Path)
        p.add_argument("--device", default="cuda:0")
        p.add_argument("--dtype", choices=("bfloat16", "float16", "float32"), default="bfloat16")
    args = parser.parse_args()
    if args.action == "generate":
        if min(args.max_words, args.max_new_tokens, args.batch_size, args.max_attempts) < 1:
            parser.error("Word, token, batch and attempt limits must be positive")
        if not math.isfinite(args.temperature) or args.temperature <= 0 or not 0 < args.top_p <= 1:
            parser.error("Temperature must be finite and positive, and top-p must be in (0,1]")
    elif not args.adapter and (args.adapter_path or args.adapter_revision or args.adapter_subfolder):
        parser.error("Adapter-specific options require --adapter")
    reserve_output(args)
    (generate if args.action == "generate" else score)(args, *load_model(args))


if __name__ == "__main__":
    main()
