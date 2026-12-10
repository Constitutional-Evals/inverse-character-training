"""One place for how OCT tag votes become tags, used by every lock/ script.
A record is {"votes": [label_pair results], "final_ids": [...]} per scenario x constitution (lock/confirmed_tags.json).
  final_ids   the generator's label_scenario rule: the two judges agree, or the tiebreaker decides (2 of 3 votes).
              None while the two judges disagree and no tiebreak vote has been cast yet.
  agreed_ids  ids both primary judges named (no tiebreak): what select_top.py, which picked the 133 questions, uses."""
from collections import Counter
JUDGES = ["openai/gpt-6.1-sol", "x-ai/grok-4.7"]; TIEBREAKER = "google/gemini-4-carbon"


def final_ids(votes):
    if len(votes) == 2 and set(votes[0]["ids"]) != set(votes[1]["ids"]): return None
    need = 2 if len(votes) == 3 else len(votes)
    return sorted(i for i, k in Counter(i for v in votes for i in v["ids"]).items() if k >= need)


def agreed_ids(votes):
    return sorted(set(votes[0]["ids"]) & set(votes[1]["ids"]))


def confirm(label_pair, client, spec, scenario, name, votes=()):
    """Cast the votes a record still needs (the two judges, then the tiebreaker if they disagree) and aggregate them.
    Existing votes are reused, so confirming an old two-vote record costs at most one tiebreak call."""
    votes = list(votes)
    for m in JUDGES[len(votes):]: votes.append(label_pair(client, spec, scenario, name, m))
    if final_ids(votes) is None: votes.append(label_pair(client, spec, scenario, name, TIEBREAKER))
    return {"votes": votes, "final_ids": final_ids(votes)}
