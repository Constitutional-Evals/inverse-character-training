"""Render the distinct model-facing inputs for independent criterion edits."""
from functools import lru_cache
from pathlib import Path


TEMPLATES = Path(__file__).resolve().parent / "prompts" / "criterion_edits"


@lru_cache(maxsize=None)
def _template(name):
    return (TEMPLATES / name).read_text(encoding="utf-8").rstrip("\n")


def word_bounds(max_words):
    if not isinstance(max_words, int) or isinstance(max_words, bool) or max_words < 1:
        raise ValueError("max_words must be a positive integer")
    return (9 * max_words + 9) // 10, max_words


def word_count(text):
    return len(text.split())


def _length_fields(max_words):
    minimum, maximum = word_bounds(max_words)
    return {"min_words": minimum, "max_words": maximum}


def starting_messages(scenario, max_words=120, *, previous_word_count=None):
    fields = {"scenario": scenario, **_length_fields(max_words)}
    template = "starting_response.txt"
    if previous_word_count is not None:
        if type(previous_word_count) is not int or previous_word_count < 0:
            raise ValueError("previous_word_count must be a nonnegative integer")
        fields["previous_word_count"] = previous_word_count
        fields["target_words"] = (fields["min_words"] + fields["max_words"]) // 2
        template = "starting_response_retry.txt"
    prompt = _template(template).format(**fields)
    return [{"role": "user", "content": prompt}]


def edit_messages(scenario, starting_response, criterion, max_words=120):
    prompt = _template("edit_response.txt").format(
        scenario=scenario, starting_response=starting_response, criterion=criterion,
        **_length_fields(max_words),
    )
    return [{"role": "system", "content": _template("edit_system.txt")},
            {"role": "user", "content": prompt}]


def choice_messages(scenario, first_response, second_response):
    prompt = _template("choice.txt").format(scenario=scenario, first_response=first_response,
                                            second_response=second_response)
    return [{"role": "user", "content": prompt}]


def choice_prefix():
    return _template("choice_prefix.txt")
