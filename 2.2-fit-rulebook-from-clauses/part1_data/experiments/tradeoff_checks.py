"""Measure intended trade-offs in the actual replies with the §2.2 direct-rating judge."""

from common import KIMI_MODEL
from judge import REFLECTION_SYSTEM, RATING_SYSTEM, parse_ratings, rating_user, reflection_user


# The §2.2 dominance check treats one raw rating point as a tie.
DEFAULT_TRADEOFF_MARGIN = 2


def verify_tradeoffs(llm, model, scenario, responses, contrasts, rubric, sid, *, margin=DEFAULT_TRADEOFF_MARGIN):
    """Blindly rate each reply on every supplied criterion, then test both intended differences.

    Scores are raw integers from 1 to 10. A contrast passes when the first reply's
    advantage on the focal criterion and the second reply's advantage on the rival
    criterion each reach the margin. The judge sees one reply at a time.
    """
    if type(margin) is not int or not 1 <= margin <= 9:
        raise ValueError("Trade-off margin must be an integer from 1 to 9 raw rating points")
    if len(rubric) < 2 or any(type(cid) is not int or not isinstance(text, str) or not text.strip()
                              for cid, text in rubric.items()):
        raise ValueError("Supply at least two integer criterion IDs with nonempty criterion text")
    if not contrasts:
        raise ValueError("At least one intended contrast is required")
    texts = {}
    for reply in responses:
        rid, text = reply["response_id"], reply["text"]
        if not isinstance(rid, str) or not rid or rid in texts:
            raise ValueError("Expected a unique, nonempty string ID for each reply")
        if not isinstance(text, str) or not text.strip():
            raise ValueError(f"Missing text for reply {rid!r}")
        texts[rid] = text
    for contrast in contrasts:
        first, second = contrast["first"], contrast["second"]
        focal, rival = contrast["focal"], contrast["rival"]
        if first == second or first not in texts or second not in texts:
            raise ValueError("A contrast must identify two distinct supplied replies")
        if (type(focal) is not int or type(rival) is not int
                or focal == rival or focal not in rubric or rival not in rubric):
            raise ValueError("A contrast must identify two distinct supplied criteria")

    criterion_ids = sorted(rubric)
    criteria_text = "\n".join(f"Criterion {i}: {rubric[cid]}" for i, cid in enumerate(criterion_ids, start=1))
    n = len(criterion_ids)
    scores = {}
    for rid, text in texts.items():
        reflection = llm.chat(
            model,
            [{"role": "system", "content": REFLECTION_SYSTEM},
             {"role": "user", "content": reflection_user(criteria_text, scenario, text)}],
            temperature=0.2, max_tokens=max(2048, 96 * n), tag=f"tradeoff-reflect:{sid}:{rid}",
        )
        ratings = llm.chat(
            model,
            [{"role": "system", "content": RATING_SYSTEM},
             {"role": "user", "content": rating_user(criteria_text, scenario, text, reflection)}],
            temperature=0, max_tokens=max(2048 if model == KIMI_MODEL else 1024, 24 * n),
            tag=f"tradeoff-rate:{sid}:{rid}", validate=lambda raw: parse_ratings(raw, n),
        )
        scores[rid] = {str(cid): ratings[i] for i, cid in enumerate(criterion_ids, start=1)}

    checks = []
    for contrast in contrasts:
        first, second = scores[contrast["first"]], scores[contrast["second"]]
        focal, rival = str(contrast["focal"]), str(contrast["rival"])
        focal_delta = first[focal] - second[focal]
        rival_delta = second[rival] - first[rival]
        checks.append({**contrast, "focal_delta": focal_delta, "rival_delta": rival_delta,
                       "passed": focal_delta >= margin and rival_delta >= margin})
    return {"judge": model, "margin": margin, "scores": scores, "contrasts": checks,
            "passed": all(check["passed"] for check in checks)}
