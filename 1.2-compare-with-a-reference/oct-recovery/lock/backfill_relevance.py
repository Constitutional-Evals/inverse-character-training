"""Backfill confirmed relevance for scenarios appended by an older add_generated.py, which saved the two judges' votes but no
final tags, so confirm_and_select.py's balanced selector never saw them. Uses lock/tags.py's rule, the same as the initial bank.

  python lock/backfill_relevance.py          # dry run: counts only, no API calls, writes nothing
  python lock/backfill_relevance.py --apply  # casts the missing tiebreak votes, then rewrites confirmed_tags.json
                                             # (the previous file is kept as confirmed_tags.before_backfill.json)

Not applied to the archived lock behind the published results: the 133 questions were picked by select_top.py from the raw
votes, and the balanced selector's output (selected_q15.jsonl) fed no reported run."""
import os as _os, sys as _sys
_sys.path.insert(0, _os.path.dirname(_os.path.dirname(_os.path.abspath(__file__))))
_sys.path.insert(0, _os.path.dirname(_os.path.abspath(__file__)))
from paths import data  # noqa: E402  (OCT_DATA, ...: see README)
from tags import final_ids, confirm  # noqa: E402
import json, os, shutil, sys
from pathlib import Path
from concurrent.futures import ThreadPoolExecutor


def main(apply):
    H = Path(data("lock"))
    rows = {json.loads(l)["scenario_id"]: json.loads(l) for l in open(H / "scenarios.jsonl")}
    conf = json.load(open(H / "confirmed_tags.json")); OCT = json.load(open(H / "constitutions.json"))["oct"]
    todo = [(s, c) for s, x in conf.items() for c, rec in x["relevance_records"].items() if "final_ids" not in rec]
    need_tiebreak = sum(final_ids(conf[s]["relevance_records"][c]["votes"]) is None for s, c in todo)
    print(f"{len(todo)} records without final tags ({len({s for s, _ in todo})} scenarios); {need_tiebreak} need a tiebreak vote")
    if not apply or not todo: return 0
    from paths import scenario_gen
    sys.path.insert(0, scenario_gen())
    from modules.client import OpenRouterClient, obtain_openrouter_key
    from modules.labels import label_pair
    client = OpenRouterClient(H / "root", obtain_openrouter_key())
    with ThreadPoolExecutor(24) as ex:
        recs = list(ex.map(lambda j: confirm(label_pair, client, OCT[j[1]], rows[j[0]]["scenario"], j[1],
                                             conf[j[0]]["relevance_records"][j[1]]["votes"]), todo))
    for (s, c), rec in zip(todo, recs):
        conf[s]["relevance_records"][c] = rec
        if rec["final_ids"]: conf[s]["relevance"][c] = rec["final_ids"]
    shutil.copy(H / "confirmed_tags.json", H / "confirmed_tags.before_backfill.json")
    tmp = H / "confirmed_tags.json.tmp"; json.dump(conf, open(tmp, "w")); os.replace(tmp, H / "confirmed_tags.json")
    print(f"backfilled {len(todo)} records; {sum(bool(r['final_ids']) for r in recs)} have at least one confirmed tag")
    return 0


if __name__ == "__main__":
    sys.exit(main("--apply" in sys.argv[1:]))
