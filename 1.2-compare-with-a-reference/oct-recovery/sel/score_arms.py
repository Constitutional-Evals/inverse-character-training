"""Final scoring of selection arms with the existing scripts (unchanged): own-criteria blind matching (icai/match_own.py) and
calibrated coverage (icai/coverage_score.py). Each arm's ranked rules per run are written in the layout those scripts read:
icai/<prefix>_<run>/results/{030_distilled_principles_per_cluster,050_filtered_principles,060_constitution}.json and
icai/icai_results_<prefix>.json. Usage: score_arms.py <arm> [<arm> ...]  (arm file: sel/arm_<arm>.json = {run: [texts]})."""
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
if __name__ == "__main__":
    procs = []
    for arm in sys.argv[1:]:
        p = write(arm); env = dict(os.environ, PREFIX=p)
        procs.append((arm, subprocess.Popen(f"{EBPY} {CODE}/icai/match_own.py > match_own_{p}.out 2>&1; {EBPY} {CODE}/icai/coverage_score.py > coverage_{p}.out 2>&1",
                                            shell=True, cwd=I, env=env)))
    for arm, pr in procs: pr.wait(); print(arm, "exit", pr.returncode)
