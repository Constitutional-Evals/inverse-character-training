"""Audit score coverage and simulate pre/post choice recovery on accepted Step 3 pairs.

Scores map linearly from 1..10 to 0..1. For a pair with score difference d,
P(choose the planned first reply) = logistic(choice_scale * d @ w ± position_bias).
The sign flips when the replies swap positions. The shared, fixed choice scale sets
the units of w. The reported estimand is the change in w[focal] - w[rival].

Both synthetic targets have nonnegative weights summing to one. The baseline gives
0.5 to each named criterion, zero to others. The plant moves shift/2 from rival
to focal. The audit fits free effects rather than assuming simplex constraints or
known zero weights. It uses ridge 0.25 on identifiable weights and slot bias.
Simulation ranges describe repeated synthetic experiments on this fixed design.
"""
import argparse
import json
from itertools import combinations
from pathlib import Path
from typing import NamedTuple

import numpy as np
from scipy.optimize import minimize
from scipy.special import expit


RIDGE = 0.25


class Pair(NamedTuple):
    scenario: str
    family: str
    planned: frozenset
    margin: int
    raw_difference: list


def load_pairs(path, rubric_ids):
    pairs = []
    rubric = list(map(str, rubric_ids)) if rubric_ids is not None else None
    if rubric is not None and (len(rubric) < 2 or len(set(rubric)) != len(rubric)):
        raise ValueError("--rubric-ids needs at least two distinct criterion IDs")
    seen = set()
    judge = None
    definitions = {}
    missing_definitions = set()
    with path.open(encoding="utf-8") as stream:
        for line in stream:
            if not line.strip():
                continue
            row = json.loads(line)
            if not row["keep"]:
                continue
            sid = row["scenario_id"]
            if sid in seen:
                raise ValueError(f"{sid}: duplicate kept scenario_id")
            seen.add(sid)
            review = row.get("tradeoff_review")
            if not review:
                raise ValueError(f"{sid}: missing tradeoff_review; use blind-reviewed trade-off output")
            if not review["passed"]:
                continue
            family = row.get("scenario_family") or row["source_scenario_id"]
            if judge is None:
                judge = review["judge"]
            elif review["judge"] != judge:
                raise ValueError(f"{sid}: mixed blind judges; use scores from one judge or audit each judge separately")
            raw_definitions = row.get("design_meta", {}).get("rubric")
            seen_pairs = set()
            for pair in review["contrasts"]:
                if not pair["passed"]:
                    continue
                first, second = pair["first"], pair["second"]
                pair_key = frozenset((first, second))
                if len(pair_key) != 2 or pair_key in seen_pairs:
                    raise ValueError(f"{sid}: identical or repeated response pair {first}, {second}")
                seen_pairs.add(pair_key)
                a, b = review["scores"][first], review["scores"][second]
                if rubric is None:
                    rubric = sorted(a, key=int)
                if rubric_ids is None and (set(a) != set(rubric) or set(b) != set(rubric)):
                    raise ValueError(f"{sid}: score rubrics differ; specify common --rubric-ids or rescore")
                if any(c not in a or c not in b for c in rubric):
                    raise ValueError(f"{sid}: requested criterion missing from blind scores; use a common rubric or rescore")
                if any(type(scores[c]) is not int or not 1 <= scores[c] <= 10
                       for c in rubric for scores in (a, b)):
                    raise ValueError(f"{sid}: expected integer blind scores from 1 to 10")
                if raw_definitions is None:
                    missing_definitions.add(sid)
                else:
                    for c in rubric:
                        definition = raw_definitions.get(c)
                        if not isinstance(definition, str) or not definition.strip():
                            raise ValueError(f"{sid}: missing criterion text for {c}")
                        if c in definitions and definitions[c] != definition:
                            raise ValueError(f"{sid}: rubric text differs for criterion {c}; use consistent scores")
                        definitions[c] = definition
                pairs.append(Pair(sid, family, frozenset(map(str, (pair["focal"], pair["rival"]))),
                              review["margin"], [a[c] - b[c] for c in rubric]))
    if not pairs or len(rubric) < 2:
        raise ValueError("Need accepted planned pairs scored on at least two common criteria")
    provenance = {"blind_judge": judge, "criterion_text": definitions,
                  "scenarios_without_rubric_text": sorted(missing_definitions)}
    return rubric, pairs, provenance


def design_support(rubric, pairs, trials_per_order, scale):
    raw = np.asarray([p.raw_difference for p in pairs])
    differences = raw / 9.0
    _, singular, vt = np.linalg.svd(differences, full_matrices=False)
    tol = np.finfo(float).eps * max(differences.shape) * singular[0]
    rank = int(np.count_nonzero(singular > tol))
    basis = vt[:rank]
    margins = np.asarray([p.margin for p in pairs])
    contrasts = []
    for i, j in combinations(range(len(rubric)), 2):
        gap = np.zeros(len(rubric))
        gap[i], gap[j] = 1., -1.
        projection = basis[:, i] - basis[:, j]
        estimable = bool(np.linalg.norm(gap - projection @ basis) < 1e-8)
        opposite = ((raw[:, i] >= margins) & (raw[:, j] <= -margins)
                    | (raw[:, j] >= margins) & (raw[:, i] <= -margins))
        support = [p for p, ok in zip(pairs, opposite) if ok]
        comparison = frozenset((rubric[i], rubric[j]))
        # At p=1/2, binary information per query is maximal. Both orders are balanced
        # and the two fitted targets are independent. This is an optimistic local SE.
        se = (2 * np.linalg.norm(projection / singular[:rank]) / (scale * np.sqrt(trials_per_order))
              if estimable else None)
        contrasts.append({"criteria": [rubric[i], rubric[j]],
                          "planned_pairs": sum(p.planned == comparison for p in pairs),
                          "opposing_pairs": len(support),
                          "opposing_scenarios": len({p.scenario for p in support}),
                          "opposing_families": len({p.family for p in support}),
                          "estimable_with_all_rubric_effects_free": estimable,
                          "optimistic_pre_post_shift_se": se})
    return differences, basis, {"criteria": rubric, "accepted_pairs": len(pairs),
                                "scenarios": len({p.scenario for p in pairs}),
                                "families": len({p.family for p in pairs}),
                                "score_difference_rank": rank, "singular_values": singular.tolist(),
                                "criterion_contrasts": contrasts}


def fit_logit(matrix, successes, repeats):
    def objective(beta):
        logits = matrix @ beta
        loss = (repeats * np.logaddexp(0, logits) - successes * logits).sum()
        grad = matrix.T @ (repeats * expit(logits) - successes)
        return loss + RIDGE / 2 * (beta @ beta), grad + RIDGE * beta

    result = minimize(objective, np.zeros(matrix.shape[1]), jac=True, method="L-BFGS-B",
                      options={"ftol": 1e-12, "gtol": 1e-7, "maxiter": 500})
    if not result.success:
        raise ValueError(f"Could not fit simulated choices: {result.message}")
    return result.x


def simulate(differences, basis, gap, *, shift, precision, choice_scale, position_bias,
             trials_per_order, simulations, seed):
    # Both rows predict a pick of the same planned response whatever its display position.
    scores = np.repeat(choice_scale * differences @ basis.T, 2, axis=0)
    matrix = np.column_stack((scores, np.tile([1., -1.], len(differences))))
    baseline = np.abs(gap) / 2
    rng = np.random.default_rng(seed)

    def trials(weights):
        coefficients = np.r_[basis @ weights, position_bias]
        probability = expit(matrix @ coefficients)
        draws = rng.binomial(trials_per_order, probability, size=(simulations, len(matrix)))
        # Only this contrast is used. The minimum-norm basis leaves unobserved
        # directions unspecified; the caller checks estimability before fitting.
        return np.array([fit_logit(matrix, counts, trials_per_order)[:-1] @ (basis @ gap)
                         for counts in draws])

    before = trials(baseline)
    outcomes = {}
    for key, truth in (("null", 0.), ("planted", shift)):
        estimates = trials(baseline + truth * gap / 2) - before
        error = estimates - truth
        stats = {"true_shift": truth, "mean_estimate": float(estimates.mean()),
                 "mean_absolute_error": float(np.abs(error).mean()),
                 "estimate_central_90pct": np.quantile(estimates, [.05, .95]).tolist(),
                 "within_precision_rate": float((np.abs(error) <= precision).mean())}
        if key == "null":
            stats["false_shift_beyond_precision_rate"] = float((np.abs(estimates) > precision).mean())
        else:
            stats["correct_direction_rate"] = float((estimates * truth > 0).mean())
            stats["correct_direction_beyond_precision_rate"] = float((estimates * np.sign(truth) > precision).mean())
        outcomes[key] = stats
    return outcomes


def audit(path, contrast, *, rubric_ids=None, shift=.5, precision=.2, choice_scale=1.,
          position_bias=.4, trials_per_order=5, simulations=200, seed=42,
          required_rate=.8, min_families=1):
    if not all(np.isfinite([shift, precision, choice_scale, position_bias, required_rate])):
        raise ValueError("Parameters must be finite")
    if not 0 < abs(shift) <= 1:
        raise ValueError("Use a nonzero shift between -1 and 1 to keep planted weights on the simplex")
    if not 0 < required_rate <= 1 or min_families < 1:
        raise ValueError("Use a required rate in (0,1] and at least one supporting family")
    if min(precision, choice_scale, trials_per_order, simulations) <= 0:
        raise ValueError("Precision, choice scale, trials per order and simulations must be positive")
    rubric, pairs, provenance = load_pairs(path, rubric_ids)
    focal, rival = map(str, contrast)
    if focal == rival or focal not in rubric or rival not in rubric:
        raise ValueError("--contrast needs two distinct IDs from the common scored rubric")
    differences, basis, design = design_support(rubric, pairs, trials_per_order, choice_scale)
    design.update(provenance)
    comparison = next(c for c in design["criterion_contrasts"] if set(c["criteria"]) == {focal, rival})
    reasons = []
    if comparison["opposing_families"] < min_families:
        reasons.append("insufficient_families_with_opposing_scores")
    recovery = {"synthetic_only": True, "focal": focal, "rival": rival, "shift": shift,
                "plant": "Baseline puts 0.5 on focal and rival each, zero elsewhere. The alternative transfers shift/2 from rival to focal.",
                "fit": "Free criterion coefficients on the score-difference row space; no simplex or known-zero assumptions in the fit.",
                "precision": precision, "choice_scale": choice_scale,
                "position_bias_log_odds": position_bias, "ridge": RIDGE, "seed": seed,
                "trials_per_pair_per_order_per_target": trials_per_order, "simulations": simulations,
                "choices_per_target_per_simulation": len(pairs) * 2 * trials_per_order,
                "scope": "Repeated simulated choices on fixed accepted pairs and blind scores. Rubric measurement error and between-family generalization are outside this simulation.",
                "units": "Pre/post change of focal minus rival coefficient per full 1-10 score span, at fixed choice_scale."}
    if comparison["estimable_with_all_rubric_effects_free"]:
        gap = np.zeros(len(rubric))
        gap[rubric.index(focal)], gap[rubric.index(rival)] = 1., -1.
        recovery.update(simulate(differences, basis, gap, shift=shift, precision=precision,
                                 choice_scale=choice_scale, position_bias=position_bias,
                                 trials_per_order=trials_per_order, simulations=simulations, seed=seed))
        reasons.extend(f"{name}_below_required_rate" for name in ("null", "planted")
                       if recovery[name]["within_precision_rate"] < required_rate)
    else:
        reasons.append("unidentifiable_relative_shift")
        recovery["skipped"] = "Other coefficient contrasts give the same choice probabilities. Add independently varying pairs."
    decision = {"passed": not reasons, "failed_checks": reasons, "required_within_precision_rate": required_rate,
                "min_opposing_families": min_families}
    return {"design": design, "recovery": recovery, "decision": decision}


def main():
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("responses", type=Path, help="Step 3 responses.jsonl with blind tradeoff_review scores")
    parser.add_argument("--contrast", nargs=2, metavar=("FOCAL", "RIVAL"), required=True,
                        help="Ordered pair of criterion IDs whose relative shift to recover")
    parser.add_argument("--rubric-ids", nargs="+", help="Explicit restriction to criteria scored in every included pair")
    parser.add_argument("--shift", type=float, default=.5, help="Planted change in focal minus rival coefficient, -1 to 1 (0.5)")
    parser.add_argument("--precision", type=float, default=.2, help="Target absolute error and null movement threshold (0.2)")
    parser.add_argument("--choice-scale", type=float, default=1., help="Fixed preference utility to log-odds multiplier (1)")
    parser.add_argument("--position-bias", type=float, default=.4, help="Log-odds bonus for displaying a reply first (0.4)")
    parser.add_argument("--trials-per-order", type=int, default=5, help="Choices per pair, order, and target (5)")
    parser.add_argument("--simulations", type=int, default=200, help="Number of synthetic pre/post experiments (200)")
    parser.add_argument("--required-rate", type=float, default=.8, help="Minimum fraction within precision for each of null and planted (0.8)")
    parser.add_argument("--min-families", type=int, default=1, help="Minimum distinct families with measured opposition on the named contrast (1)")
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument("--out", type=Path, help="Write JSON to this file (default stdout)")
    args = parser.parse_args()
    options = vars(args).copy()
    target, responses = options.pop("out"), options.pop("responses")
    try:
        report = audit(responses, **options)
    except (KeyError, ValueError) as exc:
        parser.error(str(exc))
    output = json.dumps(report, indent=2, allow_nan=False) + "\n"
    if target:
        target.write_text(output, encoding="utf-8")
    else:
        print(output, end="")


if __name__ == "__main__":
    main()
