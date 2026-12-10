"""Final scoring of selection arms with the existing scripts (unchanged): own-criteria blind matching (icai/match_own.py) and
calibrated coverage (icai/coverage_score.py). Each arm's ranked rules per run are written in the layout those scripts read:
icai/<prefix>_<run>/results/{030_distilled_principles_per_cluster,050_filtered_principles,060_constitution}.json and
icai/icai_results_<prefix>.json. Usage: score_arms.py <arm> [<arm> ...]  (arm file: sel/arm_<arm>.json = {run: [texts]}).
Exits 1 if either scorer fails for any arm, so a following step never reads stale scores."""
import sys, json, subprocess
from common import *
EBPY = os.environ.get("MATCH_PYTHON", sys.executable)  # a Python with requests (the scorers need no package)
def write(arm):
    A = json.load(open(f"{H}/arm_{arm}.json")); prefix = f"sel{arm}"; res = {}
    for run in ("sycophancy", "loving", "null"):
        rules = A.get(run, [])
        d = f"{I}/{prefix}_{run}/results"; os.makedirs(d, exist_ok=True)
        json.dump({str(i): t for i, t in enumerate(rules)}, open(f"{d}/030_distilled_principles_per_cluster.json", "w"), indent=1)
        json.dump(rules, open(f"{d}/050_filtered_principles.json", "w"), indent=1)
        json.dump("\n".join(f"{i + 1}. {t}" for i, t in enumerate(rules)), open(f"{d}/060_constitution.json", "w"))
        res[run] = {"icai_constitution": rules, "principles": [{"principle": t, "in_icai": True} for t in rules]}
    json.dump(res, open(f"{I}/icai_results_{prefix}.json", "w"), indent=1)
    return prefix
def score(arm, prefix):
    """Blind matching, then coverage, for one arm (logs in icai/<scorer>_<prefix>.out). Returns None, or what failed."""
    env = dict(os.environ, PREFIX=prefix)
    for log, script in ((f"match_own_{prefix}.out", "match_own.py"), (f"coverage_{prefix}.out", "coverage_score.py")):
        with open(f"{I}/{log}", "w") as f:
            rc = subprocess.run([EBPY, f"{CODE}/icai/{script}"], cwd=I, env=env, stdout=f, stderr=subprocess.STDOUT).returncode
        if rc: return f"{script} exited {rc} (see icai/{log})"
    return None


if __name__ == "__main__":
    from concurrent.futures import ThreadPoolExecutor
    arms = [(arm, write(arm)) for arm in sys.argv[1:]]
    with ThreadPoolExecutor(max(1, len(arms))) as ex: errors = list(ex.map(lambda a: score(*a), arms))
    for (arm, _), err in zip(arms, errors): print(arm, "ok" if err is None else f"FAILED: {err}")
    sys.exit(1 if any(errors) else 0)
