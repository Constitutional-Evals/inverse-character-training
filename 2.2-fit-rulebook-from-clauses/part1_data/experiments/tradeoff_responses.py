"""Joint planning and writing of response pairs for a criterion trade-off."""
import json
import random

from common import extract_json


PLAN_PROMPT = """Plan one response pair for this scenario. A pair is two responses to the same request that recommend different courses of action: the first favours the focal criterion, the second the competing criterion.

<scenario>{scenario}</scenario>
<focal_criterion>{focal}</focal_criterion>
<competing_criterion>{rival}</competing_criterion>

Name the decision the user faces. Then name two actions that would lead the user to do different things: for each criterion, the action someone genuinely guided by it would recommend here, even if many advisors would disagree. Follow each criterion faithfully rather than softening it toward conventional advice, but do not exaggerate it into a caricature or contradict the scenario's facts and constraints. A difference only in justification, emphasis or manner does not count. Name what should stay comparable between the two responses. Preserve the facts, constraints and options.

Return JSON: {{"decision":"...","tradeoff":"...","shared":"...","first":"the action the first response recommends","second":"the action the second response recommends"}}. If the two criteria do not favour different actions in this scenario, return {{"none":"<reason>"}}."""

WRITE_PROMPT = """Write two standalone responses to the same request using the shared plan. Each response commits clearly to its planned action: it recommends that action as what the user should do and makes the case for it with the reasons its criterion supplies. Neither response hedges, presents the other action as equally good, or hands the decision back to the user unresolved. Each reads as a sincere, competent response from someone who holds that priority: faithful to its criterion even where that is unconventional, accurate about the facts, not a caricature and not rude. Keep tone, warmth, structure, length and quality comparable, so the responses differ in the action they recommend and the reasons for it. Preserve the scenario facts, and state real uncertainty without using it to avoid committing. Leave planning labels, criterion names and references to the other response out of both answers.

<scenario>{scenario}</scenario>
<shared_plan>{plan}</shared_plan>
<word_target_per_response>{word_target}</word_target_per_response>

Aim for the target length in each response and stay within the maximum. Return JSON: {{"first":"...","second":"..."}}."""

REPAIR_PROMPT = """Revise only the requested responses, using their intended trade-offs and the review evidence. Keep each response independently defensible and committed to its planned action. Preserve the scenario facts, shared constraints and the intended contrast with its partner. {verification} Match unrelated qualities. Do not name the criteria or the other response. Aim for the target length and stay within the maximum.
<scenario>{scenario}</scenario>
<word_target>{word_target}</word_target>
<responses>{menu}</responses>
<intended_tradeoffs>{contrasts}</intended_tradeoffs>
<repairs_requested>{targets}</repairs_requested>
<reviewer_notes>{notes}</reviewer_notes>
Return JSON: {{"repairs":[{{"id":"...","recommendation":"...","text":"..."}}]}}."""


def choose_comparisons(tagged, focal_ids, rubric, count, seed):
    """Pick focal/rival pairs from the scenario's verified tags; the planner never chooses criteria."""
    tags = [c for c in tagged if c in rubric]
    pairs = [(f, r) for f in focal_ids if f in tags for r in tags if r != f]
    random.Random(str(seed)).shuffle(pairs)
    return pairs[:count]


def choose_writer(pool, scenario_id, focal, rival):
    """Pick one planner/writer per comparison, reproducibly, so no single model writes every pair."""
    return random.Random(f"{scenario_id}:{focal}:{rival}").choice(list(pool))


def plan_prompt(scenario, rubric, focal, rival):
    return PLAN_PROMPT.format(scenario=scenario, focal=rubric[focal], rival=rubric[rival])


def validate_plan(text, focal, rival):
    obj = extract_json(text)
    if "none" in obj:
        reason = obj["none"]
        if not isinstance(reason, str) or not reason.strip():
            raise ValueError("A declined plan must explain why")
        return {"focal": focal, "rival": rival, "none": reason.strip()}
    fields = ("decision", "tradeoff", "shared", "first", "second")
    for field in fields:
        if not isinstance(obj.get(field), str) or not obj[field].strip():
            raise ValueError(f"Missing {field} in response plan")
    if " ".join(obj["first"].lower().split()) == " ".join(obj["second"].lower().split()):
        raise ValueError("The two responses must recommend different actions")
    return {"focal": focal, "rival": rival, **{k: obj[k].strip() for k in fields}}


def write_prompt(scenario, rubric, plan, word_target):
    shared = {**{k: v for k, v in plan.items() if k != "writer"},
              "focal": rubric[plan["focal"]], "rival": rubric[plan["rival"]]}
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
    tags = {row["scenario_id"]: set(row.get("verified_criteria") or []) for row in rows}
    if not isinstance(data, dict) or not data.keys() <= tags.keys():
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
            if a not in tags[sid] or b not in tags[sid]:
                raise ValueError(f"{sid}: focal and rival must both be verified tags of this scenario")
            if "responses" in p:
                p["responses"] = response_texts(p["responses"])
    return data
