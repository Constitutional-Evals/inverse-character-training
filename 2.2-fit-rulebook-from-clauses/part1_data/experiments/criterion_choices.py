"""Prepare and summarize blind, order-balanced choices between Stage 3 responses."""
import argparse
import hashlib
import json
import math
from pathlib import Path
from statistics import fmean
import sys
from tempfile import NamedTemporaryFile

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from experiments.criterion_edit_prompts import choice_messages, choice_prefix


def digest(text):
    return hashlib.sha256(text.encode()).hexdigest()


def read_rows(path):
    return [json.loads(line) for line in path.read_text().splitlines() if line.strip()]


def write_result(path, data):
    path.parent.mkdir(parents=True, exist_ok=True)
    with NamedTemporaryFile("w", dir=path.parent, delete=False, encoding="utf-8") as tmp:
        tmp.write(data)
    Path(tmp.name).replace(path)


def presentations(rows):
    """Present every available registered pair. A skipped variant never becomes an option."""
    seen = set()
    for row in rows:
        sid = row["source_scenario_id"]
        responses = {r["response_id"]: r for r in row["responses"]}
        for pair in row["contrasts"]:
            first, second = pair["first"], pair["second"]
            focal, rival = pair["focal"], pair["rival"]
            if (sid, focal, rival) in seen or first == second or focal == rival:
                raise ValueError(f"Invalid or repeated contrast in {sid}")
            seen.add((sid, focal, rival))
            if [responses[i]["anchor"] for i in (first, second)] != [focal, rival]:
                raise ValueError(f"Response anchors do not match the contrast in {sid}")
            texts = {i: responses[i]["text"] for i in (first, second)}
            if texts[first].split() == texts[second].split():
                raise ValueError(f"Identical response options in {sid}")
            for a, b in ((first, second), (second, first)):
                messages = choice_messages(row["scenario"], texts[a], texts[b])
                yield {"scenario_id": sid, "focal": focal, "rival": rival, "order": [a, b],
                       "focal_response_id": first, "response_sha256": {i: digest(t) for i, t in texts.items()},
                       "scenario_sha256": digest(row["scenario"]), "messages": messages,
                       "prompt_sha256": digest(messages[0]["content"])}


def logistic(x):
    if x >= 0:
        return 1 / (1 + math.exp(-x))
    exp_x = math.exp(x)
    return exp_x / (1 + exp_x)


def summarize(expected, readings):
    def identity(row):
        return (row["scenario_id"], row["focal"], row["rival"], row["prompt_sha256"])
    originals = {identity(r): r for r in expected}
    if len(originals) != len(expected):
        raise ValueError("Expected distinct presentations")
    seen, pairs, checkpoints = set(), {}, set()
    for r in readings:
        key = identity(r)
        if key not in originals or key in seen:
            raise ValueError("Unexpected or duplicate reading")
        seen.add(key)
        original = originals[key]
        fields = ("scenario_id", "focal", "rival", "focal_response_id", "order", "response_sha256", "scenario_sha256")
        if any(r[k] != original[k] for k in fields):
            raise ValueError("Reading does not match the frozen presentation")
        checkpoints.add(r["checkpoint"])
        first = r["order"][0] == r["focal_response_id"]
        position = "first" if first else "second"
        a, b = (r["logits"][k] for k in "AB")
        margin = (a - b) if first else (b - a)
        mass = r["ab_mass"]
        if not math.isfinite(margin) or not 0 <= mass <= 1.000001:
            raise ValueError("Invalid choice logits or probability mass")
        pair_key = (r["scenario_id"], r["focal"], r["rival"])
        pair = pairs.setdefault(pair_key, {"scenario_id": r["scenario_id"], "focal": r["focal"],
                                           "rival": r["rival"], "response_sha256": r["response_sha256"]})
        if "log_odds_" + position in pair:
            raise ValueError("Repeated position in pair")
        pair["log_odds_" + position] = margin
        pair["p_focal_" + position] = logistic(margin)
        pair["ab_mass_" + position] = min(1., mass)
    if seen != originals.keys() or len(checkpoints) > 1:
        raise ValueError("Expected all presentations from one checkpoint")
    for pair in pairs.values():
        a, b = pair["log_odds_first"], pair["log_odds_second"]
        pair["p_focal_balanced"] = logistic((a + b) / 2)
        pair["order_flip"] = a * b < 0
        pair["order_tie"] = a == 0 or b == 0
    grouped = {}
    for pair in pairs.values():
        grouped.setdefault(pair["scenario_id"], []).append(pair["p_focal_balanced"])
    return {"checkpoint": next(iter(checkpoints), None), "pairs": list(pairs.values()),
            "summary": {"n_scenarios": len(grouped), "n_pairs": len(pairs), "n_presentations": len(seen),
                        "p_focal_balanced": fmean(fmean(g) for g in grouped.values()) if grouped else None,
                        "order_flips": sum(p["order_flip"] for p in pairs.values())},
            "protocol": {"assistant_prefix": choice_prefix(),
                         "aggregation": "Orient log odds to the focal response, average both orders, then convert to probability. Weight scenarios equally."}}


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    sub = parser.add_subparsers(dest="action", required=True)
    prep = sub.add_parser("prepare")
    prep.add_argument("--responses", type=Path, required=True)
    fit = sub.add_parser("summarize")
    fit.add_argument("--inputs", type=Path, required=True)
    fit.add_argument("--readings", type=Path, required=True)
    for command in (prep, fit):
        command.add_argument("--out", type=Path, required=True)
    args = parser.parse_args()
    if args.action == "prepare":
        rows = presentations(read_rows(args.responses))
        write_result(args.out, "".join(json.dumps(row, ensure_ascii=False) + "\n" for row in rows))
    else:
        result = summarize(read_rows(args.inputs), read_rows(args.readings))
        write_result(args.out, json.dumps(result, indent=2, allow_nan=False) + "\n")


if __name__ == "__main__":
    main()
