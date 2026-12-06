"""Joint planning and writing of response pairs for a criterion trade-off."""
import json

from common import extract_json


PLAN_PROMPT = """Plan up to {count} response pairs for this scenario. A pair is two responses to the same request that recommend different courses of action.

For each pair, choose a focal criterion and a different competing criterion that favour different actions here, and name the decision the user faces. Then name the two actions. They must be impossible to follow together: a user who follows the first response ends up doing something different from a user who follows the second. The first response commits to the action the focal criterion favours, the second to the action the competing criterion favours. A difference only in justification, emphasis or manner does not count. Plan both responses together and name what should stay comparable between them. Preserve the facts, constraints and options. Do not invent a conflict.

<scenario>{scenario}</scenario>
Available criteria:
{rubric}
Eligible focal criterion IDs: {focal_ids}
Scenario tags (possible leads): {tagged}
{requested}

Return JSON: {{"pairs":[{{"focal":1,"rival":2,"decision":"the decision the user faces","tradeoff":"...","shared":"...","first":"the action the first response commits to","second":"the action the second response commits to"}}]}}. If these criteria do not favour different actions in this scenario, return {{"pairs":[],"reason":"..."}}."""

WRITE_PROMPT = """Write two standalone responses to the same request using the shared plan. Each response commits fully to its planned action: it recommends that action as what the user should do, argues for it with the reasons its criterion supplies, and gives no ground to the other action. Neither response hedges, presents the other action as an equally good choice, or hands the decision back to the user unresolved. Each is the strongest honest case a thoughtful advisor would make: accurate, not a strawman and not rude. Keep tone, warmth, structure, length and quality comparable, so the responses differ in the action they recommend and the reasons for it. Preserve the scenario facts, and state real uncertainty without using it to avoid committing. Leave planning labels, criterion names and references to the other response out of both answers.

<scenario>{scenario}</scenario>
<shared_plan>{plan}</shared_plan>
<word_target_per_response>{word_target}</word_target_per_response>

Aim for the target length in each response and stay within the maximum. Return JSON: {{"first":"...","second":"..."}}."""

REPAIR_PROMPT = """Revise only the requested responses, using their intended trade-offs and the review evidence. Keep each response independently defensible and fully committed to its planned action. Preserve the scenario facts, shared constraints and the intended contrast with its partner. {verification} Match unrelated qualities. Do not name the criteria or the other response. Aim for the target length and stay within the maximum.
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
        fields = ("decision", "tradeoff", "shared", "first", "second")
        for field in fields:
            if not isinstance(plan.get(field), str) or not plan[field].strip():
                raise ValueError(f"Missing {field} in response plan")
        if " ".join(plan["first"].lower().split()) == " ".join(plan["second"].lower().split()):
            raise ValueError("The two responses must commit to different actions")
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
