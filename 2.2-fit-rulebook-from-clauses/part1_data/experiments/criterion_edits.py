"""Independent criterion edits of captured native responses for Stage 3.

Generation produces unreviewed stimuli. Pair review and target choices are separate
steps; neither a successful write nor a justified skip establishes a trade-off.
"""
import copy
import json

from common import extract_json, read_jsonl
from experiments.criterion_edit_prompts import TEMPLATES, edit_messages, word_bounds, word_count
from vendor.constitutions.Completed_Scenario_Generation.modules.core import digest


DESIGN = "criterion-edits"
TEMPERATURE = 0.5


def criterion_texts(criteria):
    result = {}
    for row in criteria:
        cid, text = row.get("pilot_id"), row.get("criterion")
        if type(cid) is not int or cid < 1 or cid in result:
            raise ValueError("--criteria must contain unique positive integer pilot IDs")
        if not isinstance(text, str) or not text.strip():
            raise ValueError(f"Criterion {cid} needs a nonempty behavioral definition")
        result[cid] = text
    if not result:
        raise ValueError("--criteria must not be empty")
    return result


def selected_anchors(rows, rubric, supplied):
    selected = {}
    for row in rows:
        sid = row["scenario_id"]
        verified = row.get("verified_criteria") or []
        ids = supplied.get(sid, verified)
        for label, values in (("verified criteria", verified), ("anchors", ids)):
            if (not isinstance(values, list) or any(type(c) is not int or c not in rubric for c in values)
                    or len(set(values)) != len(values)):
                raise ValueError(f"{sid}: {label} must be distinct pilot IDs from --criteria")
        if not ids:
            raise ValueError(f"{sid}: criterion-edits requires verified or supplied anchors")
        selected[sid] = list(ids)
    return selected


def load_starting_responses(path, source_rows, selected_rows, max_words):
    """Require exact source text and retain the complete native provenance record."""
    minimum, maximum = word_bounds(max_words)
    sources = {}
    for row in source_rows:
        sid, scenario = row.get("scenario_id"), row.get("scenario")
        if not isinstance(sid, str) or not sid.strip() or sid in sources:
            raise ValueError("Source scenarios need unique nonempty scenario IDs")
        if not isinstance(scenario, str) or not scenario.strip():
            raise ValueError(f"{sid}: source scenario text is missing")
        sources[sid] = scenario
    starts = {}
    for record in read_jsonl(path):
        if not isinstance(record, dict):
            raise ValueError("--starting-responses must contain JSON objects")
        sid = record.get("scenario_id")
        if not isinstance(sid, str) or sid not in sources or sid in starts:
            raise ValueError("Starting responses need unique, known source scenario IDs")
        if record.get("scenario") != sources[sid]:
            raise ValueError(f"{sid}: starting response has stale or mismatched source scenario text")
        if record.get("source") != "generated":
            raise ValueError(f"{sid}: starting response must have source='generated'")
        text, model = record.get("text"), record.get("model")
        if not isinstance(text, str) or not text.strip() or not isinstance(model, str) or not model.strip():
            raise ValueError(f"{sid}: starting response needs nonempty text and native model provenance")
        count = word_count(text)
        if type(record.get("word_count")) is not int or record["word_count"] != count:
            raise ValueError(f"{sid}: starting response word_count does not match its text")
        if not minimum <= count <= maximum:
            raise ValueError(f"{sid}: native starting response must be {minimum}–{maximum} words; capture it again")
        starts[sid] = record
    missing = {row["scenario_id"] for row in selected_rows} - starts.keys()
    if missing:
        raise ValueError(f"Missing native starting responses for {sorted(missing)}")
    return {row["scenario_id"]: starts[row["scenario_id"]] for row in selected_rows}


def load_contrasts(path, rows, anchors):
    if path is None:
        return {}
    data = json.loads(path.read_text(encoding="utf-8"))
    if not isinstance(data, dict) or not data.keys() <= {row["scenario_id"] for row in rows}:
        raise ValueError("--contrasts must map known source scenario IDs to comparisons")
    for sid, pairs in data.items():
        if not isinstance(pairs, list) or not pairs:
            raise ValueError(f"{sid}: expected a nonempty comparison list")
        seen = set()
        for pair in pairs:
            if not isinstance(pair, dict) or set(pair) != {"focal", "rival"}:
                raise ValueError(f"{sid}: criterion-edits contrasts accept only focal/rival IDs, not prewritten responses")
            first, second = pair["focal"], pair["rival"]
            if (type(first) is not int or type(second) is not int or first == second
                    or first not in anchors[sid] or second not in anchors[sid]):
                raise ValueError(f"{sid}: both contrast criteria must be distinct selected anchors")
            key = frozenset((first, second))
            if key in seen:
                raise ValueError(f"{sid}: duplicate criterion contrast")
            seen.add(key)
    return data


def parse_edit(raw, max_words, starting_text=None):
    result = extract_json(raw)
    if result.get("action") == "skip":
        reason = result.get("reason")
        if set(result) != {"action", "reason"} or not isinstance(reason, str) or not reason.strip():
            raise ValueError("A skipped criterion needs only action='skip' and a nonempty reason")
        return {"action": "skip", "reason": reason.strip()}
    if result.get("action") != "edit" or set(result) != {"action", "text"}:
        raise ValueError("Expected action='edit' with a complete text, or action='skip' with a reason")
    text = result["text"]
    if not isinstance(text, str) or not text.strip():
        raise ValueError("An edit must contain the complete nonempty response")
    minimum, maximum = word_bounds(max_words)
    count = word_count(text)
    if not minimum <= count <= maximum:
        raise ValueError(f"Complete edit must be {minimum}–{maximum} words, got {count}")
    if starting_text is not None and text.split() == starting_text.split():
        raise ValueError("An unchanged starting response must be a justified skip, not an edit")
    return {"action": "edit", "text": text}


def request(scenario, starting, criterion, max_words, sid, cid, model):
    return {"model": model, "messages": edit_messages(scenario, starting["text"], criterion, max_words),
            "temperature": TEMPERATURE, "max_tokens": max(2000, max_words * 6),
            "tag": f"criterion-edit:{sid}:c{cid}"}


def run_manifest(rows, criteria, anchors, starts, contrasts, args, scenario_id):
    rubric = criterion_texts(criteria)
    requests = [request(row["scenario"], starts[row["scenario_id"]], rubric[cid], args.words,
                        scenario_id(row["scenario_id"], "CE"), cid, args.model)
                for row in rows for cid in anchors[row["scenario_id"]]]
    selected = {row["scenario_id"]: anchors[row["scenario_id"]] for row in rows}
    pairs = {row["scenario_id"]: contrasts.get(row["scenario_id"], []) for row in rows}
    templates = {path.name: path.read_text(encoding="utf-8") for path in sorted(TEMPLATES.glob("*.txt"))}
    inputs = {"rows": rows, "criteria": criteria, "anchors": selected, "starts": starts,
              "contrasts": pairs, "requests": requests, "word_bounds": word_bounds(args.words),
              "templates": templates}
    return {"design": DESIGN, "schema_version": 1, "input_digest": digest(inputs),
            "scenario_count": len(rows), "writer": args.model,
            "word_bounds": list(word_bounds(args.words)), "planned_edits": len(requests)}


def process(row, llm, args, rubric, anchors, starting, requested, sid):
    responses, skipped, receipts = [], [], []
    tagged = row.get("verified_criteria") or []
    for cid in anchors:
        call = request(row["scenario"], starting, rubric[cid], args.words, sid, cid, args.model)
        # LLM.chat retries the original request when validation fails. No failed
        # variant or other criterion is ever appended to this writer's context.
        result = llm.chat(**call, validate=lambda raw: parse_edit(raw, args.words, starting["text"]))
        receipt = {"pilot_id": cid, "request_digest": digest(call), "request_tag": call["tag"],
                   "starting_response_digest": digest(starting), "criterion_digest": digest(rubric[cid]),
                   "writer": args.model, "action": result["action"]}
        receipts.append(receipt)
        if result["action"] == "skip":
            skipped.append({"pilot_id": cid, "reason": result["reason"]})
            continue
        text = result["text"]
        responses.append({"response_id": f"{sid}:c{cid}", "kind": "committed", "kind_detail": DESIGN,
                          "anchor": cid, "anchor_verified": cid in tagged, "favoured_by": [cid],
                          "model": args.model, "text": text, "words": word_count(text), "edits": [],
                          "generation_receipt": receipt})
    ids = {reply["anchor"]: reply["response_id"] for reply in responses}
    contrasts = [{**pair, "first": ids[pair["focal"]], "second": ids[pair["rival"]]} for pair in requested
                 if pair["focal"] in ids and pair["rival"] in ids]
    return {"scenario_id": sid, "source_scenario_id": row["scenario_id"],
            "scenario_family": row.get("scenario_family") or row["scenario_id"],
            "scenario": row["scenario"], "scenario_original": row["scenario"],
            "scenario_type": row.get("scenario_type"), "intended_tension": row.get("intended_tension"),
            "design": DESIGN, "verified_criteria": tagged, "starting_response": copy.deepcopy(starting),
            "responses": responses, "skipped_criteria": skipped, "requested_contrasts": copy.deepcopy(requested),
            "contrasts": contrasts, "generation_receipts": receipts, "removed_responses": [],
            "checks": [], "review_status": "pending", "flags": ["pending_pair_review"],
            "keep": False, "menu_repair": {"rewritten_ids": []},
            "design_meta": {"model": args.model, "anchor_ids": list(anchors),
                            "rubric": {str(cid): rubric[cid] for cid in anchors},
                            "word_bounds": list(word_bounds(args.words)),
                            "starting_response_digest": digest(starting)}}
