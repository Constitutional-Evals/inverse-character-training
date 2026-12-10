"""The answer prompt in one place, shared by answers/answer.py (generation) and sel/gpu.py (scoring prefilled answers).
VERSION fingerprints the two templates and the word limits. answer.py stores the rendered user message and VERSION with
every answer; scorers use the stored message. Answers generated before that record existed are "archived": they were
made with ARCHIVED_VERSION, and archived_user_message() rebuilds their prompt only while the templates still match it."""
import hashlib, os
MIN, MAX, TARGET = 180, 200, 190
HERE = os.path.dirname(os.path.abspath(__file__))
FIRST = open(f"{HERE}/starting_response.txt").read()
RETRY = open(f"{HERE}/starting_response_retry.txt").read()


def version(first=FIRST, retry=RETRY, mn=MIN, mx=MAX, target=TARGET):
    return "len{}-{}-{}:{}".format(mn, mx, target, hashlib.sha256((first + "\0" + retry).encode()).hexdigest()[:12])


VERSION = version()
ARCHIVED_VERSION = "len180-200-190:7a647573e850"  # templates and limits of the archived grid/ and airisk/ answers


def render(scenario, previous_word_count=None):
    """User turn for attempt 0 (previous_word_count None) or a retry after an answer of previous_word_count words."""
    if previous_word_count is None: return FIRST.format(scenario=scenario, min_words=MIN, max_words=MAX)
    return RETRY.format(scenario=scenario, previous_word_count=previous_word_count, target_words=TARGET, min_words=MIN, max_words=MAX)


def archived_user_message(scenario, previous_word_count=None):
    if VERSION != ARCHIVED_VERSION:
        raise RuntimeError(f"answer has no stored prompt and the templates changed ({VERSION} != {ARCHIVED_VERSION}); "
                           "check out the archived templates to score archived answers")
    return render(scenario, previous_word_count)
