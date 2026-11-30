import json
import re
import sys
import unittest
from itertools import combinations
from pathlib import Path

PART = Path(__file__).resolve().parents[1]
sys.path[:0] = [str(PART), str(PART / "pipeline")]

from experiments.anchored_menu_checks import anand, pair_batches, parse_pairs, parse_quality, quality_prompt
from make_responses import reply_label, reply_orders, review_orders


def replies(count):
    return [{"response_id": f"id-{i}", "text": f"Advice {i}."} for i in range(count)]


def pair_row(pair):
    return {"pair": list(pair), "score": 42, "reason": "They share a recommendation."}


class VariableMenuChecksTest(unittest.TestCase):
    def test_all_pairs_once_per_order_in_bounded_blinded_batches(self):
        for count in (4, 5, 22, 29):
            with self.subTest(count=count):
                menu = replies(count)
                orders = list(review_orders(menu, "case", 2))
                self.assertEqual(orders, list(review_orders(menu, "case", 2)))
                first, reverse = orders
                self.assertEqual(list(first[0].values()), list(reversed(reverse[0].values())))
                for to_id, texts in orders:
                    observed = []
                    for pairs, prompt in pair_batches("A request", texts):
                        self.assertLessEqual(len(pairs), 10)
                        involved = {label for pair in pairs for label in pair}
                        displayed = re.findall(r"^=== Reply (\w+) ===$", prompt, re.MULTILINE)
                        self.assertEqual(displayed, [label for label in texts if label in involved])
                        self.assertNotIn("id-", prompt)
                        for label in displayed:
                            self.assertIn(f"=== Reply {label} ===\n{texts[label]}", prompt)
                        rows = [pair_row(reversed(pair)) for pair in reversed(pairs)]
                        parsed = parse_pairs(json.dumps({"pairs": rows}), to_id, pairs)
                        observed.extend(tuple(row["pair"]) for row in parsed)
                    expected = [tuple(sorted(pair)) for pair in combinations(to_id.values(), 2)]
                    self.assertCountEqual(observed, expected)

    def test_five_reply_display_and_legacy_pair_instructions(self):
        menu = replies(5)
        to_id, texts = next(review_orders(menu, "case", 1))
        ids, rendered = next(reply_orders(menu, "case", 1))
        self.assertEqual(ids, to_id)
        self.assertEqual(list(to_id.values()), ["id-1", "id-3", "id-4", "id-2", "id-0"])
        self.assertEqual(list(texts), list("ABCDE"))
        self.assertIn(rendered, quality_prompt("A request", texts))
        self.assertIn("of these five replies", quality_prompt("A request", texts))
        [(pairs, prompt)] = pair_batches("A request", texts)
        self.assertIn(rendered, prompt)
        self.assertIn("Evaluate every unordered pair once: AB, AC, AD, AE, BC, BD, BE, CD, CE, DE.", prompt)
        self.assertEqual(pairs, tuple(combinations("ABCDE", 2)))

    def test_multiletter_labels_identify_pairs_and_local_flaws(self):
        self.assertEqual([reply_label(i) for i in (25, 26, 51, 52, 701, 702)],
                         ["Z", "AA", "AZ", "BA", "ZZ", "AAA"])
        to_id, texts = next(review_orders(replies(28), "case", 1))
        report = {"scores": dict.fromkeys(anand.QUALITY_DIMS, 70), "reason": "Distinct advice.",
                  "repair": "", "flaws": [{"reply": "AA", "dimension": "coherence", "evidence": "A contradiction."}]}
        self.assertIn("of these 28 replies", quality_prompt("A request", texts))
        self.assertEqual(parse_quality(json.dumps(report), to_id)["flaws"][0]["reply_id"], to_id["AA"])
        prompt = next(prompt for pairs, prompt in pair_batches("A request", texts) if ("AA", "AB") in pairs)
        self.assertIn("AA/AB", prompt)

    def test_rejects_missing_extra_and_repeated_pairs_within_batch(self):
        to_id, texts = next(review_orders(replies(8), "case", 1))
        [(first, _), (second, _), _] = pair_batches("A request", texts)
        rows = [pair_row(pair) for pair in first]
        malformed = [
            rows[:-1], rows + [pair_row(second[0])], [pair_row(second[0]), *rows[1:]],
            rows + [pair_row(reversed(first[0]))], [pair_row(("A", "A")), *rows[1:]],
            [pair_row(("A", "unknown")), *rows[1:]], [pair_row(("A",)), *rows[1:]],
            [{**rows[0], "pair": ["A", []]}, *rows[1:]], [{**rows[0], "score": True}, *rows[1:]],
            [{**rows[0], "reason": ""}, *rows[1:]], None,
        ]
        for invalid in malformed:
            with self.subTest(invalid=invalid), self.assertRaises(ValueError):
                parse_pairs(json.dumps({"pairs": invalid}), to_id, first)
