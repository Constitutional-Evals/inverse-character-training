import json
import sys
import subprocess
import tempfile
import unittest
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from experiments.audit_tradeoff_recovery import audit


def row(sid, first=(10, 1), second=(1, 10), family=None):
    a, b = sid + ":r1", sid + ":r2"
    rubric = {str(i): f"criterion {i}" for i in range(1, len(first) + 1)}
    return {"scenario_id": sid, "source_scenario_id": sid, "scenario_family": family,
            "keep": True, "design_meta": {"rubric": rubric},
            "tradeoff_review": {"judge": "blind", "margin": 2, "passed": True,
                                "scores": {a: dict(zip(rubric, first)), b: dict(zip(rubric, second))},
                                "contrasts": [{"first": a, "second": b, "focal": 1, "rival": 2, "passed": True}]}}


class TradeoffRecoveryTest(unittest.TestCase):
    def run_audit(self, rows, **options):
        with tempfile.TemporaryDirectory() as tmp:
            path = Path(tmp) / "responses.jsonl"
            path.write_text("".join(json.dumps(r) + "\n" for r in rows))
            return audit(path, ("1", "2"), **{"simulations": 4, **options})

    def test_counts_accepted_planned_pairs_and_distinct_families(self):
        kept = row("a", family="shared")
        other = row("b", family="shared")
        rejected = row("c")
        rejected["tradeoff_review"]["passed"] = False
        # Blind scores may also exist for a reply outside any accepted planned pair.
        kept["tradeoff_review"]["scores"]["extra"] = {"1": 6, "2": 8}
        extra = {"first": "extra", "second": "a:r2", "focal": 1, "rival": 2, "passed": False}
        kept["tradeoff_review"]["contrasts"].append(extra)
        summary = self.run_audit([kept, other, rejected, {"keep": False}], trials_per_order=50)
        design, rec = summary["design"], summary["recovery"]
        self.assertEqual((design["accepted_pairs"], design["scenarios"], design["families"]), (2, 2, 1))
        contrast, = design["criterion_contrasts"]
        self.assertEqual((contrast["planned_pairs"], contrast["opposing_pairs"],
                          contrast["opposing_scenarios"], contrast["opposing_families"]), (2, 2, 2, 1))
        self.assertEqual(design["score_difference_rank"], 1)
        self.assertTrue(contrast["estimable_with_all_rubric_effects_free"])
        self.assertAlmostEqual(contrast["optimistic_pre_post_shift_se"], .2)
        self.assertEqual(rec["choices_per_target_per_simulation"], 200)

    def test_one_crossed_pair_can_be_confounded_by_another_criterion(self):
        data = [row("confounded", (10, 1, 10), (1, 10, 1))]
        report = self.run_audit(data)
        contrasts = report["design"]["criterion_contrasts"]
        self.assertEqual(len(contrasts), 3)
        self.assertEqual([c["opposing_pairs"] for c in contrasts], [1, 0, 1])
        self.assertFalse(contrasts[0]["estimable_with_all_rubric_effects_free"])
        self.assertIsNone(contrasts[0]["optimistic_pre_post_shift_se"])
        self.assertIn("skipped", report["recovery"])
        self.assertFalse(report["decision"]["passed"])
        self.assertIn("unidentifiable_relative_shift", report["decision"]["failed_checks"])
        # A second independent pair can isolate the focal/rival coefficient difference.
        data.append(row("independent", (10, 1, 1), (1, 10, 10)))
        self.assertIn("planted", self.run_audit(data)["recovery"])

    def test_missing_ratings_require_explicit_common_subspace(self):
        first = row("a", (10, 1, 5), (1, 10, 5))
        second = row("b")
        for items in ([first, second], [second, first]):
            with self.assertRaisesRegex(ValueError, "rubrics differ"):
                self.run_audit(items)
            report = self.run_audit(items, rubric_ids=[1, 2])
            self.assertEqual(report["design"]["criteria"], ["1", "2"])
        del first["tradeoff_review"]["scores"]["a:r2"]["1"]
        with self.assertRaisesRegex(ValueError, "missing"):
            self.run_audit([first, second], rubric_ids=[1, 2])

    def test_mixed_definitions_and_judges_are_rejected(self):
        a, b = row("a"), row("b")
        b["design_meta"]["rubric"]["1"] = "another criterion"
        with self.assertRaisesRegex(ValueError, "rubric text differs"):
            self.run_audit([a, b])
        del b["design_meta"]
        output = self.run_audit([a, b])
        self.assertEqual(output["design"]["scenarios_without_rubric_text"], ["b"])
        b["tradeoff_review"]["judge"] = "other"
        with self.assertRaisesRegex(ValueError, "mixed blind judges"):
            self.run_audit([a, b])
        with self.assertRaisesRegex(ValueError, "duplicate"):
            self.run_audit([a, a])

    def test_symmetric_orders_recover_signed_shift_under_large_position_bias(self):
        result = self.run_audit([row("a")], shift=-.8, choice_scale=1.7, trials_per_order=1000,
                                position_bias=2., simulations=40, precision=.3, seed=2)
        self.assertTrue(result["decision"]["passed"])
        report = result["recovery"]
        self.assertTrue(report["synthetic_only"])
        self.assertAlmostEqual(report["planted"]["mean_estimate"], -.8, delta=.08)
        self.assertEqual(report["planted"]["correct_direction_rate"], 1.)
        self.assertGreater(report["planted"]["within_precision_rate"], .9)
        self.assertAlmostEqual(report["null"]["mean_estimate"], 0, delta=.08)
        self.assertLess(report["null"]["false_shift_beyond_precision_rate"], .1)
        lo, hi = report["null"]["estimate_central_90pct"]
        self.assertLess(lo, 0)
        self.assertGreater(hi, 0)

    def test_cli_decision_reports_support_and_precision_failures(self):
        with tempfile.TemporaryDirectory() as tmp:
            path, out = Path(tmp) / "responses.jsonl", Path(tmp) / "audit.json"
            path.write_text(json.dumps(row("a")))
            script = Path(__file__).resolve().parents[1] / "experiments/audit_tradeoff_recovery.py"
            subprocess.run([sys.executable, str(script), str(path), "--contrast", "1", "2",
                            "--min-families", "2", "--simulations", "6", "--precision", "0.0001",
                            "--required-rate", "1", "--out", str(out)], check=True)
            decision = json.loads(out.read_text())["decision"]
            self.assertFalse(decision["passed"])
            self.assertIn("insufficient_families_with_opposing_scores", decision["failed_checks"])
            self.assertIn("planted_below_required_rate", decision["failed_checks"])
            self.assertIn("null_below_required_rate", decision["failed_checks"])

    def test_input_validation(self):
        for kwargs in ({"shift": 0}, {"choice_scale": 0}, {"precision": np.nan},
                       {"simulations": 0}, {"trials_per_order": -1}, {"rubric_ids": [2, 2]},
                       {"shift": -1.01}, {"required_rate": 1.1}, {"min_families": 0}):
            with self.subTest(kwargs=kwargs), self.assertRaises(ValueError):
                self.run_audit([row("a")], **kwargs)
        with self.assertRaisesRegex(ValueError, "accepted"):
            self.run_audit([{"keep": False}])
        invalid = row("a")
        invalid["tradeoff_review"]["scores"]["a:r1"]["1"] = 11
        with self.assertRaisesRegex(ValueError, "scores"):
            self.run_audit([invalid])


if __name__ == "__main__":
    unittest.main()
