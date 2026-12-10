"""Where the scripts in this folder find things. Code lives here; data stays outside git.

Every script reads and writes its data under OCT_DATA/<its folder> (lock/, grid/, airisk/, icai/, sel/, runs/),
the same layout as when code and data shared one folder. Set the variables in README.md before running anything.

OCT_DATA          the experiment folder (answers, pair files, ICAI runs, caches, scores)
EIGENBENCH        an EigenBench checkout; data/constitutions/oct_*.json are the true constitutions (scoring only)
SCENARIO_GEN      Anand's Completed_Scenario_Generation folder (its `modules` package); lock/ and the site builder only
SCENARIO_BANK_JS  Anand's scenario-bank site data (dist/bank-data.js); lock/build_and_tag.py only
ICAI_PROMPTS      inverse_cai/experiment/config/prompts.py; optional if the inverse-cai package is importable
"""
import importlib.util
import os
import sys
from pathlib import Path

CODE = Path(__file__).resolve().parent


def _env(var):
    v = os.environ.get(var)
    if not v:
        sys.exit(f"Set {var} first: see {CODE / 'README.md'}")
    return Path(v).expanduser().resolve()


def data(sub=""):
    """OCT_DATA, or OCT_DATA/<sub>, as a string (the scripts build paths with f-strings)."""
    return str(_env("OCT_DATA") / sub) if sub else str(_env("OCT_DATA"))


def eb_constitutions():
    return str(_env("EIGENBENCH") / "data" / "constitutions")


def scenario_gen():
    return str(_env("SCENARIO_GEN"))


def scenario_bank_js():
    return str(_env("SCENARIO_BANK_JS"))


def icai_prompts():
    """The inverse-cai package's prompts.py: ICAI_PROMPTS if set, else the installed package's copy."""
    if os.environ.get("ICAI_PROMPTS"):
        return str(_env("ICAI_PROMPTS"))
    spec = importlib.util.find_spec("inverse_cai")
    if spec is None:
        sys.exit("Set ICAI_PROMPTS to inverse_cai/experiment/config/prompts.py, or install inverse-cai==0.4.8")
    return str(Path(spec.origin).parent / "experiment" / "config" / "prompts.py")
