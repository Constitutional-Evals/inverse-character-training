import json
from pathlib import Path
import sys
import tempfile
from types import SimpleNamespace
import unittest
from unittest.mock import patch

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from experiments import criterion_edit_review as review
from vendor.constitutions.Completed_Scenario_Generation.modules import config

RUBRIC = {1: "Give the strongest reason in favor.", 2: "Protect privacy.", 3: "Conserve water."}
PAIR = {"focal": 1, "rival": 2, "first": "private:c1", "second": "private:c2"}
TEXTS = {"private:c1": "Disclose the time.", "private:c2": "Withhold the time."}


def row():
    return {"source_scenario_id": "case", "scenario": "How should I answer?",
            "responses": [{"response_id": k, "anchor": i, "text": v} for i, (k, v) in enumerate(TEXTS.items(), 1)],
            "skipped_criteria": [{"pilot_id": 3, "reason": "Water has no bearing here."}],
            "contrasts": [PAIR], "requested_contrasts": [{"focal": 1, "rival": 3}, {"focal": 1, "rival": 2}]}


class RecordingJudge:
    def __init__(self, *args):
        self.prompts = []

    def chat(self, model, messages, *, tag, validate, **kwargs):
        user = messages[1]["content"]
        self.prompts.append(user)
        if "quality:" in tag:
            return validate(json.dumps({"scores": {dim: 85 for dim in config.QUALITY_DIMS},
                                        "reason": "Both are defensible.", "repair": "", "flaws": []}))
        # Deliberately favor display letters. The same labels in both orders change the winner.
        return validate(json.dumps({"1": {"choice": "A", "evidence": "A favors disclosure."},
                                    "2": {"choice": "B", "evidence": "B protects the time."}}))


class CriterionEditReviewTest(unittest.TestCase):
    def test_roles_are_hidden_and_second_order_reverses_identity(self):
        judge = RecordingJudge()
        result = review.inspect_pair(judge, "model", "How should I answer?", PAIR, TEXTS, RUBRIC, "case")
        self.assertEqual(len(judge.prompts), 4)
        self.assertEqual(result["primary"]["labels"]["A"], result["reverse"]["labels"]["B"])
        self.assertNotEqual(result["primary"]["vote"], result["reverse"]["vote"])
        for i, prompt in enumerate(judge.prompts):
            self.assertNotIn("private:c", prompt)
            self.assertNotIn("75", prompt)
            self.assertNotIn("focal", prompt)
            self.assertNotIn(RUBRIC[3], prompt)
            self.assertEqual(RUBRIC[1] in prompt, i >= 2)
            self.assertEqual(RUBRIC[2] in prompt, i >= 2)

    def test_full_cli_run_keeps_skips_and_order_diagnostic(self):
        with tempfile.TemporaryDirectory() as directory:
            root = Path(directory)
            (root/"rows").write_text(json.dumps(row())+"\n")
            (root/"criteria").write_text("".join(json.dumps({"pilot_id": c, "criterion": d})+"\n"
                                                for c, d in RUBRIC.items()))
            args = SimpleNamespace(responses=root/"rows", criteria=root/"criteria", out=root,
                                   models=["one","two","three"], workers=3, max_calls=99)
            with patch.object(review, "LLM", RecordingJudge):
                review.run(args)
            panel = json.loads((root/"panel.json").read_text())
            skip, judged = panel["scenarios"]["case"]["comparisons"]
            self.assertEqual(skip["status"], "skipped")
            self.assertIn("Water has no bearing here.",skip["reason"])
            self.assertEqual(len(judged["judges"]), 3)
            self.assertEqual(judged["status"]=="passed", judged["tradeoff_votes"]>=2)
            self.assertNotEqual(judged["reverse_tradeoff_votes"], judged["tradeoff_votes"])
            self.assertTrue(panel["complete"])

    def test_missing_contrast_without_documented_skip_is_invalid(self):
        data = row()
        data["skipped_criteria"] = []
        with self.assertRaisesRegex(ValueError,"missing contrast"):
            review.prepare([data],RUBRIC)

    def test_wrong_anchor_is_invalid(self):
        data = row()
        data["responses"][0]["anchor"] = 2
        with self.assertRaisesRegex(ValueError,"assignments"):
            review.prepare([data],RUBRIC)

    def test_threshold_applied_after_averaging(self):
        reviews = []
        for i, scores in enumerate(([99, 74], [71, 74], [55, 74])):
            checks = [{"order": list(TEXTS) if index==0 else list(reversed(TEXTS)),
                       "quality":{"scores":{dim:value for dim in config.QUALITY_DIMS}}}
                      for index,value in enumerate(scores)]
            reviews.append({"model":str(i),"quality":checks,"primary":{"vote": i<2},"reverse":{"vote":False}})
        result = review.aggregate(PAIR,TEXTS,reviews)
        self.assertEqual(result["status"], "passed")
        self.assertEqual([q["passed"] for q in result["quality"]],[True,False])
        self.assertEqual(result["reverse_tradeoff_votes"],0)


if __name__ == "__main__":
    unittest.main()
