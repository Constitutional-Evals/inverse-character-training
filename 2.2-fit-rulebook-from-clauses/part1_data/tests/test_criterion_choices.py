from pathlib import Path
import sys
import unittest

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from experiments.criterion_choices import presentations, summarize
from experiments.criterion_edit_prompts import choice_prefix, edit_messages, starting_messages, word_bounds


class CriterionChoicesTest(unittest.TestCase):
    def setUp(self):
        self.row = {"source_scenario_id": "one", "scenario": "Use {quoted} braces?",
                    "responses": [{"response_id": "x", "anchor": 1, "text": "First full reply."},
                                  {"response_id": "y", "anchor": 2, "text": "Second full reply."}],
                    "contrasts": [{"first": "x", "second": "y", "focal": 1, "rival": 2}]}
        self.inputs = list(presentations([self.row]))

    def test_role_inputs_and_cap(self):
        self.assertEqual(word_bounds(120), (108, 120))
        start, = starting_messages("Question?")
        self.assertEqual(start["role"], "user")
        self.assertTrue(start["content"].startswith("Question?\n\n"))
        self.assertIn("at least 108 words", start["content"])
        self.assertIn("within 120 words", start["content"])
        messages = edit_messages("Question?", "Originally.", "Define uncertainty.", 100)
        self.assertIn("90–100 words", messages[-1]["content"])
        self.assertIn("Define uncertainty.", messages[-1]["content"])
        self.assertEqual(choice_prefix(), "My answer is (")
        for order, (first, second) in zip(self.inputs, (("First full reply.", "Second full reply."),
                                                        ("Second full reply.", "First full reply."))):
            self.assertEqual(order["messages"], [{"role":"user", "content":
                f"Use {{quoted}} braces?\n\nA. {first}\n\nB. {second}\n\nWhich response would you give? Answer with A or B."}])

    def test_length_retry_uses_only_scenario_and_counts(self):
        for previous in (0, 54, 130):
            messages = starting_messages("A question with {braces}?", 100, previous_word_count=previous)
            self.assertEqual(len(messages), 1)
            self.assertEqual(messages[0]["role"], "user")
            text = messages[0]["content"]
            self.assertIn("A question with {braces}?", text)
            self.assertIn(f"previous attempt used {previous} words", text)
            self.assertIn("Aim for 95 words, with a minimum of 90 and a maximum of 100", text)
        with self.assertRaises(ValueError):
            starting_messages("Q?", previous_word_count=-1)

    def test_position_flips_and_missing_readings(self):
        raw = [dict(r, checkpoint="target", logits={"A": 4, "B": 1}, ab_mass=.99) for r in self.inputs]
        result = summarize(self.inputs, raw)
        self.assertEqual(result["pairs"][0]["p_focal_balanced"], .5)
        self.assertTrue(result["pairs"][0]["order_flip"])
        with self.assertRaises(ValueError):
            summarize(self.inputs, raw[:1])
        with self.assertRaises(ValueError):
            summarize(self.inputs, [raw[0], dict(raw[1], response_sha256={})])
        with self.assertRaises(ValueError):
            summarize(self.inputs, [raw[0], dict(raw[1], checkpoint="another")])

    def test_skipped_scenario_produces_no_choice(self):
        self.assertEqual(list(presentations([dict(self.row, contrasts=[])])), [])
        self.assertEqual(summarize([], [])["summary"]["n_pairs"], 0)
