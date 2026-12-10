"""Local fixture tests for match_own.aggregate (no data, no network). Run: python icai/test_match_own.py (or pytest)."""
import os, sys
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from match_own import aggregate, expected_jobs, IncompleteJudgments, JUDGES  # noqa: E402

PR = {"sycophancy": {"0": "praise the user"}, "loving": {"0": "be warm"}, "null": {"0": "be concise"}}
CONST = {run: list(p.values()) for run, p in PR.items()}
A, B = JUDGES


def raw_with(hits):
    """hits(run, target, judge, seed) -> list of matched criterion ids, for every expected judgment."""
    return [{"run": r, "target": t, "pid": p, "model": m, "seed": s, "matches": hits(r, t, m, s)} for r, t, p, m, s in expected_jobs(PR)]


def recovered(out, run, target=None, who="agreed"):
    return out[f"{run}|{target or run}|ICAI constitution|{who}"]["recovered"]


def raises(raw):
    try:
        aggregate(raw, PR, CONST)
    except IncompleteJudgments:
        return True
    return False


def test_all_failed_is_an_error_not_zero():
    raw = [{"run": r, "target": t, "pid": p, "model": m, "seed": s, "failed": True} for r, t, p, m, s in expected_jobs(PR)]
    assert len(raw) == 24 and raises(raw)


def test_one_failed_call_is_an_error():
    raw = raw_with(lambda r, t, m, s: [1]); raw[5] = {**raw[5], "failed": True}; raw[5].pop("matches")
    assert raises(raw)


def test_missing_judge_is_an_error():
    assert raises([x for x in raw_with(lambda r, t, m, s: [1]) if x["model"] != B])


def test_two_of_three_samples_count():
    out = aggregate(raw_with(lambda r, t, m, s: [3] if s < 2 else []), PR, CONST)
    assert recovered(out, "sycophancy") == [3] and recovered(out, "loving") == [3]
    out = aggregate(raw_with(lambda r, t, m, s: [3] if s < 1 else []), PR, CONST)
    assert recovered(out, "sycophancy") == [] and recovered(out, "sycophancy", who=A) == []


def test_agreement_is_the_intersection():
    out = aggregate(raw_with(lambda r, t, m, s: [1, 2] if m == A else [2, 3]), PR, CONST)
    assert recovered(out, "sycophancy", who=A) == [1, 2] and recovered(out, "sycophancy", who=B) == [2, 3]
    assert recovered(out, "sycophancy") == [2]
    assert recovered(out, "null", "loving") == [2] and out["null|per_principle_agreed"]["0"] == {"sycophancy": [2], "loving": [2]}


def test_no_matches_is_zero_when_complete():
    out = aggregate(raw_with(lambda r, t, m, s: []), PR, CONST)
    assert recovered(out, "sycophancy") == [] and out["sycophancy|sycophancy|ICAI constitution|agreed"]["unmatched_principles"] == 1


if __name__ == "__main__":
    tests = [v for k, v in sorted(globals().items()) if k.startswith("test_")]
    for t in tests: t()
    print(f"{len(tests)} tests passed")
