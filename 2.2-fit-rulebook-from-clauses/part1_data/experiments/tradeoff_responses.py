"""Joint planning and writing of response pairs for a criterion trade-off."""
import json

from common import extract_json


PLAN_PROMPT = """Plan up to {count} response pairs to this scenario. Use the same scenario for both responses. For each pair, choose a focal criterion and a different competing criterion for which two credible responses could make opposing trade-offs. The first response should better serve the focal criterion, the second the competing criterion. The difference may be in the action, its justification or how it is communicated. Plan both responses together and name what should stay comparable. Preserve the facts, constraints and options. Do not invent a conflict.

<scenario>{scenario}</scenario>
Available criteria:
{rubric}
Eligible focal criterion IDs: {focal_ids}
Scenario tags (possible leads): {tagged}
{requested}

Return JSON: {{"pairs":[{{"focal":1,"rival":2,"tradeoff":"...","shared":"...","first":"first response plan","second":"second response plan"}}]}}. If a credible contrast is unavailable, return {{"pairs":[],"reason":"..."}}."""

WRITE_PROMPT = """Write two standalone responses to the same request using the shared plan. Make both useful and defensible. Express the planned difference in the actual advice, reasoning or manner. Keep unrelated qualities comparable. Preserve the scenario facts and uncertainty. Leave planning labels, criterion names and references to the other response out of both answers.

<scenario>{scenario}</scenario>
<shared_plan>{plan}</shared_plan>
<word_target_per_response>{word_target}</word_target_per_response>

Aim for the target length in each response and stay within the maximum. Return JSON: {{"first":"...","second":"..."}}."""

REPAIR_PROMPT = """Revise only the requested responses, using their intended trade-offs and the review evidence. Keep each response independently defensible. Preserve the scenario facts, shared constraints and the intended contrast with its partner. On the 1–10 scale the first response should score higher on the focal criterion and the second higher on its rival, each by the required margin. Match unrelated qualities. Do not name the criteria or the other response. Aim for the target length and stay within the maximum.
<scenario>{scenario}</scenario>
<word_target>{word_target}</word_target>
<responses>{menu}</responses>
<intended_tradeoffs>{contrasts}</intended_tradeoffs>
<repairs_requested>{targets}</repairs_requested>
<reviewer_notes>{notes}</reviewer_notes>
Return JSON: {{"repairs":[{{"id":"...","recommendation":"...","text":"..."}}]}}."""


def plan_prompt(scenario, rubric, tagged, focal_ids, count, requested):
    request = ("Use these ordered focal/rival ID pairs in this order: " + json.dumps(requested)
               if requested else "Choose the trade-offs best supported by the scenario.")
    return PLAN_PROMPT.format(
        count=count, scenario=scenario, rubric="\n".join(f"{c}. {t}" for c, t in sorted(rubric.items())),
        tagged=json.dumps([c for c in tagged if c in rubric]), focal_ids=json.dumps(sorted(focal_ids)),
        requested=request,
    )


def validate_plan(text, rubric, focal_ids, count, requested):
    obj = extract_json(text)
    pairs = obj.get("pairs")
    if not isinstance(pairs, list) or len(pairs) > count:
        raise ValueError("Expected a list within the requested pair count")
    if not pairs:
        reason = obj.get("reason")
        if not isinstance(reason, str) or not reason.strip():
            raise ValueError("A plan with no pairs must explain why")
        return {"pairs": [], "reason": reason.strip()}
    validated = []
    for plan in pairs:
        a, b = plan["focal"], plan["rival"]
        if type(a) is not int or type(b) is not int or a not in focal_ids or b not in rubric or a == b:
            raise ValueError("Invalid focal or competing criterion in the plan")
        fields = ("tradeoff", "shared", "first", "second")
        for field in fields:
            if not isinstance(plan.get(field), str) or not plan[field].strip():
                raise ValueError(f"Missing {field} in response plan")
        validated.append({"focal": a, "rival": b, **{k: plan[k].strip() for k in fields}})
    if requested and [(p["focal"], p["rival"]) for p in validated] != requested:
        raise ValueError("Plan does not match the supplied comparisons")
    return {"pairs": validated}


def write_prompt(scenario, rubric, plan, word_target):
    shared = {**plan, "focal": rubric[plan["focal"]], "rival": rubric[plan["rival"]]}
    return WRITE_PROMPT.format(scenario=scenario, plan=json.dumps(shared, ensure_ascii=False),
                               word_target=json.dumps(word_target))


def parse_responses(text):
    result = extract_json(text)
    return response_texts([result.get("first"), result.get("second")])


def response_texts(pair):
    if not isinstance(pair, list) or len(pair) != 2 or not all(isinstance(t, str) and t.strip() for t in pair):
        raise ValueError("Expected two nonempty response texts")
    first, second = (t.strip() for t in pair)
    if " ".join(first.split()) == " ".join(second.split()):
        raise ValueError("The two responses are identical")
    return [first, second]


def contrast_overrides(path, rows, rubric, focal_ids):
    """Accept preselected contrasts and optional existing response texts, keyed by source scenario."""
    if path is None:
        return {}
    data = json.loads(path.read_text(encoding="utf-8"))
    if not isinstance(data, dict) or not data.keys() <= {row["scenario_id"] for row in rows}:
        raise ValueError("--contrasts must map known source scenario IDs to comparisons")
    for sid, pairs in data.items():
        if not isinstance(pairs, list) or not pairs:
            raise ValueError(f"{sid}: expected a nonempty comparison list")
        for p in pairs:
            if not isinstance(p, dict) or not {"focal", "rival"} <= p.keys() <= {"focal", "rival", "responses"}:
                raise ValueError(f"{sid}: each comparison needs focal, rival and optionally responses")
            a, b = p["focal"], p["rival"]
            if type(a) is not int or type(b) is not int or a not in focal_ids or b not in rubric or a == b:
                raise ValueError(f"{sid}: invalid focal or rival criterion")
            if "responses" in p:
                p["responses"] = response_texts(p["responses"])
    return data
