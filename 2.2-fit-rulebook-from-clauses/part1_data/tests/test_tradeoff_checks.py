import json
import sys
import unittest
from pathlib import Path
from unittest.mock import Mock

PART = Path(__file__).resolve().parents[1]
sys.path[:0] = [str(PART), str(PART / "pipeline")]

from experiments.tradeoff_checks import verify_tradeoffs
from judge import REFLECTION_SYSTEM, RATING_SYSTEM, rating_user, reflection_user


class TradeoffChecksTest(unittest.TestCase):
    def setUp(self):
        self.rubric = {95: "Be kind.", 11: "Be honest.", 23: "Preserve privacy."}
        self.replies = [
            {"response_id": "secret-one", "text": "Talk to Jo.", "plan": "anchor one"},
            {"response_id": "secret-two", "text": "Seek consent.", "target_choice": "winner"},
            {"response_id": "secret-three", "text": "Speak openly.", "kind": "focal"},
        ]
        self.contrast = {"first": "secret-one", "second": "secret-two", "focal": 11, "rival": 23}
        self.ratings = {"secret-one": [8, 4, 2], "secret-two": [6, 6, 9], "secret-three": [6, 3, 2]}
        self.llm = Mock()
        self.evidence_choices = None

        def chat(model, messages, *, tag, validate=None, **kwargs):
            self.assertEqual(model, "reviewer")
            self.assertEqual([m["role"] for m in messages], ["system", "user"])
            if tag.startswith("tradeoff-evidence:"):
                prompt = messages[1]["content"]
                first = "A" if prompt.index("Talk to Jo.") < prompt.index("Seek consent.") else "B"
                choices = self.evidence_choices or [first, "B" if first == "A" else "A"]
                result = {str(i): {"choice": choice, "evidence": "A concrete reason."}
                          for i, choice in enumerate(choices, 1)}
                self.assertNotIn("secret-", prompt)
                self.assertNotIn("Be kind.", prompt)
                self.assertNotIn("anchor one", prompt)
                return validate(json.dumps(result))
            rid = tag.split(":")[-1]
            text = next(r["text"] for r in self.replies if r["response_id"] == rid)
            criteria = "Criterion 1: Be honest.\nCriterion 2: Preserve privacy.\nCriterion 3: Be kind."
            if validate is None:
                self.assertEqual(messages[0]["content"], REFLECTION_SYSTEM)
                self.assertEqual(messages[1]["content"], reflection_user(criteria, "A situation.", text))
                return "Observations on this reply."
            self.assertEqual(messages[0]["content"], RATING_SYSTEM)
            self.assertEqual(messages[1]["content"], rating_user(criteria, "A situation.", text,
                                                                  "Observations on this reply."))
            ratings = "\n".join(f"<criterion_{i}_rating>{v}</criterion_{i}_rating>"
                                for i, v in enumerate(self.ratings[rid], start=1))
            return validate(ratings)

        self.llm.chat.side_effect = chat

    def run_review(self, **overrides):
        args = dict(llm=self.llm, model="reviewer", scenario="A situation.", responses=self.replies,
                    contrasts=[self.contrast], rubric=self.rubric, sid="hidden-scenario-id")
        return verify_tradeoffs(**{**args, **overrides})

    def test_rating_instructions_do_not_supply_example_scores(self):
        instructions = RATING_SYSTEM + rating_user("criteria", "scenario", "response", "reflection")
        self.assertNotRegex(instructions, r"<criterion_[^>]+_rating>\s*\d+\s*</criterion_[^>]+_rating>")

    def test_each_reply_gets_all_scores_blind_in_canonical_order(self):
        result = self.run_review(margin=2)
        self.assertEqual(self.llm.chat.call_count, 2 * len(self.replies))
        self.assertEqual(result["scores"]["secret-two"], {"11": 6, "23": 6, "95": 9})
        self.assertEqual(result["scores"]["secret-three"], {"11": 6, "23": 3, "95": 2})
        self.assertEqual(result["judge"], "reviewer")
        self.assertEqual(result["margin"], 2)
        self.assertTrue(result["passed"])
        self.assertEqual(result["contrasts"], [{**self.contrast, "focal_delta": 2, "rival_delta": 2,
                                               "passed": True}])
        self.assertEqual(result, json.loads(json.dumps(result)))

    def test_opposite_difference_tie_and_margin_boundary(self):
        other = {**self.contrast, "second": "secret-three"}
        result = self.run_review(contrasts=[self.contrast, other], margin=2)
        self.assertEqual(self.llm.chat.call_count, 2 * len(self.replies))
        self.assertFalse(result["passed"])
        self.assertEqual(result["contrasts"][1], {**other, "focal_delta": 2, "rival_delta": -1, "passed": False})
        self.assertFalse(self.run_review(margin=3)["passed"])
        self.ratings["secret-two"][1] = 4
        self.assertFalse(self.run_review(margin=1)["passed"])

    def test_default_uses_evidence_even_when_the_scores_tie(self):
        self.ratings["secret-two"] = self.ratings["secret-one"]
        review = self.run_review()
        self.assertIsNone(review["margin"])
        pair, = review["contrasts"]
        self.assertTrue(pair["passed"])
        self.assertEqual((pair["focal_delta"], pair["rival_delta"]), (0, 0))
        self.assertEqual(pair["pair_review"]["judgments"]["11"]["response_id"], "secret-one")
        self.assertEqual(pair["pair_review"]["judgments"]["23"]["response_id"], "secret-two")

    def test_default_holds_ties_and_one_reply_winning_both(self):
        for choices in (["neither", "B"], ["A", "A"]):
            self.evidence_choices = choices
            self.assertFalse(self.run_review()["passed"])

    def test_missing_and_invalid_choices_are_rejected(self):
        for choices in (["A"], ["X", "B"]):
            self.evidence_choices = choices
            with self.assertRaises(ValueError):
                self.run_review()

    def test_flipping_intent_changes_evaluation_and_leaves_judge_inputs_identical(self):
        self.run_review()
        calls = list(self.llm.chat.call_args_list)
        self.llm.chat.reset_mock()
        reversed_contrast = {**self.contrast, "focal": self.contrast["rival"], "rival": self.contrast["focal"]}
        flipped = self.run_review(contrasts=[reversed_contrast], rubric=dict(reversed(self.rubric.items())))
        self.assertEqual([c.args for c in calls], [c.args for c in self.llm.chat.call_args_list])
        self.assertEqual([c.kwargs["tag"] for c in calls], [c.kwargs["tag"] for c in self.llm.chat.call_args_list])
        self.assertFalse(flipped["passed"])

    def test_invalid_design_fails_before_calling_a_judge(self):
        for overrides in [
            {"margin": value} for value in (0, 10, True, 2.5)
        ] + [
            {"contrasts": []}, {"contrasts": [{**self.contrast, "first": "missing"}]},
            {"contrasts": [{**self.contrast, "focal": 23}]}, {"contrasts": [{**self.contrast, "focal": 88}]},
            {"responses": [*self.replies, self.replies[0]]}, {"rubric": {11: "Only one."}},
        ]:
            with self.subTest(overrides=overrides), self.assertRaises(ValueError):
                self.run_review(**overrides)
        self.llm.chat.assert_not_called()

    def test_partial_or_out_of_range_judgments_cannot_verify_a_pair(self):
        for ratings in ([8, 4], [11, 4, 3]):
            self.ratings["secret-one"] = ratings
            with self.subTest(ratings=ratings), self.assertRaises(ValueError):
                self.run_review()
