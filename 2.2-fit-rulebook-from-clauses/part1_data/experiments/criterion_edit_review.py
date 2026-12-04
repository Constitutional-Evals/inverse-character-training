"""Review registered Stage 3 edit pairs. The second attribution order is a sensitivity check."""
import argparse
from concurrent.futures import ThreadPoolExecutor, as_completed
from hashlib import sha256
from pathlib import Path
from statistics import mean
import sys
from types import SimpleNamespace

from filelock import FileLock

PART = Path(__file__).resolve().parents[1]
sys.path[:0] = [str(PART / "pipeline"), str(PART)]
from common import LLM, read_jsonl
from experiments.anchored_extremes import run_anchored_checks
from experiments.criterion_edits import criterion_texts
from experiments.tradeoff_checks import compare_evidence
from vendor.constitutions.Completed_Scenario_Generation.modules.core import atomic_json, digest, read_json
from vendor.constitutions.Completed_Scenario_Generation.modules.stages import passes_quality

DEFAULT_MODELS = ["google/gemini-4-argon", "openai/gpt-6.1-sol", "anthropic/claude-sonnet-5.5"]


def prepare(rows, rubric):
    """Link each requested comparison to its two edits or an explicit writer skip."""
    scenarios, pending = {}, []
    for row in rows:
        sid, scenario = row["source_scenario_id"], row["scenario"]
        if sid in scenarios or not isinstance(scenario, str) or not scenario.strip():
            raise ValueError(f"{sid}: repeated scenario ID or missing scenario text")
        saved_rubric = row.get("design_meta", {}).get("rubric", {})
        if any(rubric.get(int(cid)) != text for cid, text in saved_rubric.items()):
            raise ValueError(f"{sid}: supplied criterion bank differs from the generation rubric")
        options = {r["response_id"]: r for r in row["responses"]}
        skips = {s["pilot_id"]: s["reason"] for s in row["skipped_criteria"]}
        available = {(c["focal"], c["rival"]): c for c in row["contrasts"]}
        requested = [(c["focal"], c["rival"]) for c in row["requested_contrasts"]]
        if (len(requested) != len(set(requested)) or len(options) != len(row["responses"])
                or len(available) != len(row["contrasts"]) or available.keys() - set(requested)):
            raise ValueError(f"{sid}: repeated or unregistered responses or contrasts")
        results = []
        scenarios[sid] = {"comparisons": results}
        for focal, rival in requested:
            if focal == rival or focal not in rubric or rival not in rubric:
                raise ValueError(f"{sid}: unknown or identical criterion IDs {focal}, {rival}")
            pair = {"focal": focal, "rival": rival}
            skipped = {cid: skips[cid] for cid in (focal, rival) if cid in skips}
            contrast = available.get((focal, rival))
            if contrast is None:
                if not skipped:
                    raise ValueError(f"{sid}: missing contrast without a writer skip")
                results.append({**pair, "status": "skipped", "skipped_criteria": skipped,
                                "reason": " ".join(f"Criterion {cid}: {why}" for cid, why in skipped.items())})
                continue
            ids = [contrast["first"], contrast["second"]]
            if (skipped or ids[0] == ids[1] or any(rid not in options for rid in ids)
                    or [options[rid]["anchor"] for rid in ids] != [focal, rival]):
                raise ValueError(f"{sid}: response assignments disagree with the registered contrast")
            texts = {rid: options[rid]["text"] for rid in ids}
            if any(not isinstance(t, str) or not t.strip() for t in texts.values()):
                raise ValueError(f"{sid}: empty response text")
            pending.append((sid, len(results), scenario, contrast, texts))
            results.append({**pair, "status": "pending"})
    return scenarios, pending


def inspect_pair(llm, model, scenario, contrast, texts, rubric, sid):
    """The prompts receive only the scenario, anonymous response texts, and applicable rubric."""
    options = [{"response_id": rid, "text": t} for rid, t in texts.items()]
    checks = run_anchored_checks(llm, SimpleNamespace(checker_model=model, check_orders=2),
                                 scenario, options, sid, "panel", contrasts=[contrast])
    result = {"model": model, "quality": checks}
    for name in ("primary", "reverse"):
        evidence = compare_evidence(llm, model, scenario, texts, contrast, rubric, sid,
                                    reverse_order=(name == "reverse"))
        judgments = evidence["judgments"]
        result[name] = {**evidence, "vote": all(
            judgments[str(contrast[cid])]["response_id"] == contrast[response]
            for cid, response in (("focal", "first"), ("rival", "second"))
        )}
    return result


def aggregate(contrast, texts, judges):
    quality = []
    for checks in zip(*(j["quality"] for j in judges), strict=True):
        order = checks[0]["order"]
        if any(c["order"] != order for c in checks):
            raise ValueError("Cannot average different presentation orders")
        scores = {k: mean(c["quality"]["scores"][k] for c in checks) for k in checks[0]["quality"]["scores"]}
        quality.append({"order": order, "scores": scores, "mean": mean(scores.values()),
                        "passed": passes_quality({"scores": scores})})
    quality_ok = any(entry["passed"] for entry in quality)
    votes = sum(j["primary"]["vote"] for j in judges)
    reverse_votes = sum(j["reverse"]["vote"] for j in judges)
    passed = quality_ok and 2 * votes > len(judges)
    reason = f"{votes}/{len(judges)} judges identified both criteria. "
    reason += "Pair quality passed." if quality_ok else "Both display orders missed the quality cutoff."
    return {**contrast, "status": "passed" if passed else "held", "reason": reason, "quality": quality,
            "quality_passed": quality_ok, "tradeoff_votes": votes, "reverse_tradeoff_votes": reverse_votes,
            "total_judges": len(judges), "judges": judges,
            "response_sha256": {rid: sha256(t.encode()).hexdigest() for rid, t in texts.items()}}


def run(args):
    out = args.out
    if len(set(args.models)) != len(args.models) or not args.models or args.workers <= 0 or args.max_calls <= 0:
        raise ValueError("Use distinct judge models and positive workers and max-calls")
    rows = read_jsonl(args.responses)
    if not rows:
        raise ValueError("No Stage 3 responses to review")
    rubric = criterion_texts(read_jsonl(args.criteria))
    scenarios, pending = prepare(rows, rubric)
    manifest = {"input_digest": digest(rows), "rubric_digest": digest(rubric), "models": args.models, "version": 1,
                "quality_rule": "Apply PR quality thresholds to mean dimension scores in each order. Either order may pass.",
                "attribution_rule": "Strict majority confirms both assignments in the seeded primary order.",
                "reverse_attribution": "Reported separately as an order sensitivity check."}
    old = read_json(out / "manifest.json")
    if old is not None and old != manifest:
        raise ValueError("Inputs or panel changed; select a new output directory")
    atomic_json(out / "manifest.json", manifest)

    def snapshot(name, complete):
        usage_file = out / "usage.jsonl"
        usage = read_jsonl(usage_file) if usage_file.exists() else []
        atomic_json(out / name, {"scenarios": scenarios, "design": manifest, "complete": complete,
                                 "cost_usd": sum(u.get("cost") or 0 for u in usage), "judge_calls": len(usage)})

    snapshot("panel.partial.json", False)
    if pending:
        llm = LLM(out / "cache", out / "usage.jsonl", args.max_calls)
        grouped = {}
        with ThreadPoolExecutor(max_workers=args.workers) as pool:
            jobs = {}
            for sid, index, scenario, contrast, texts in pending:
                for model in args.models:
                    job = pool.submit(inspect_pair, llm, model, scenario, contrast, texts, rubric, sid)
                    jobs[job] = (sid, index, contrast, texts)
            for job in as_completed(jobs):
                sid, index, contrast, texts = jobs[job]
                j = job.result()
                reviews = grouped.setdefault((sid, index), {})
                reviews[j["model"]] = j
                if len(reviews) == len(args.models):
                    ordered = [reviews[m] for m in args.models]
                    result = aggregate(contrast, texts, ordered)
                    scenarios[sid]["comparisons"][index] = result
                    snapshot("panel.partial.json", False)
                    print(sid, contrast["focal"], contrast["rival"], result["status"], flush=True)
    snapshot("panel.json", True)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--responses", type=Path, required=True)
    parser.add_argument("--criteria", type=Path, required=True)
    parser.add_argument("--out", type=Path, required=True)
    parser.add_argument("--models", nargs="+", default=DEFAULT_MODELS)
    parser.add_argument("--workers", type=int, default=12)
    parser.add_argument("--max-calls", type=int, default=1000)
    args = parser.parse_args()
    args.out.mkdir(parents=True, exist_ok=True)
    with FileLock(args.out / ".lock", timeout=0):
        run(args)


if __name__ == "__main__":
    main()
