from contextlib import redirect_stderr, redirect_stdout
from io import StringIO
import json
from pathlib import Path
import sys
import tempfile
import unittest
from unittest.mock import patch

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from experiments import anchored_extremes as stage


def plan(ids):
    return json.dumps({"anchors": [
        {"criterion": c, "label": f"Criterion {c}", "recommendation": "Speak up.", "manner": "Plain."}
        for c in ids
    ]})


class SuppliedAnchorTests(unittest.TestCase):
    def test_mixed_choices_reach_the_writer_in_one_run(self):
        choices = {
            "DA_full": [7, 3, 1, 4, 2],
            "DA_partial": [7, 6, 4, 2, 3],
            "DA_00014": [1, 2, 3, 4, 5],
        }
        pins = {"full": choices["DA_full"], "partial": [7]}
        verified = [1, 2, 3, 4, 5, 6]
        prompts = {}

        def chat(model, messages, *, tag, validate=None, **kwargs):
            task, sid = tag.split(":", 1)
            if task == "plan":
                prompts[sid] = messages[-1]["content"]
                return validate(plan(choices[sid]))
            self.assertEqual(task, "write")
            return messages[-1]["content"]

        with tempfile.TemporaryDirectory() as temp:
            root = Path(temp)
            out = root / "out"
            pool = root / "criteria.jsonl"
            mapping = root / "anchors.json"
            stage.write_jsonl(pool, [{"pilot_id": c, "criterion": f"Criterion {c}"} for c in range(1, 9)])
            stage.write_jsonl(root / "generated_scenarios_rich.jsonl", [
                {"scenario_id": sid, "scenario": "Should I speak up?", "verified_criteria": verified}
                for sid in ("full", "partial", "gen_00014")
            ])
            mapping.write_text(json.dumps(pins))
            argv = ["anchored_extremes", "--source", str(root), "--criteria", str(pool),
                    "--anchors", str(mapping), "--out-name", str(out), "--no-length-fix"]
            checks = [{"quality": {"passed": True, "flaws": []}, "duplicates": []}]
            with (
                patch.object(sys, "argv", argv), patch.object(stage, "check_models"),
                patch.object(stage, "LLM") as model,
                patch.object(stage, "run_anchored_checks", return_value=checks),
                redirect_stdout(StringIO()),
            ):
                model.return_value.chat.side_effect = chat
                model.return_value.calls = model.return_value.cost = 0
                stage.main()
            rows = stage.read_jsonl(out / "responses.jsonl")

        self.assertEqual(len(rows), len(choices))
        for row in rows:
            ids = choices[row["scenario_id"]]
            self.assertEqual([r["anchor"] for r in row["responses"]], ids)
            self.assertEqual([r["anchor_verified"] for r in row["responses"]], [c in verified for c in ids])
            self.assertEqual(row["design_meta"]["supplied_anchors"], pins.get(row["source_scenario_id"], []))
            for reply in row["responses"]:
                self.assertIn(f"<priority>Criterion {reply['anchor']}</priority>", reply["text"])
        self.assertNotIn("Choose", prompts["DA_full"])
        self.assertNotIn("Criterion 8", prompts["DA_full"])
        self.assertIn("Choose 4 more", prompts["DA_partial"])
        self.assertNotIn("Criterion 8", prompts["DA_partial"])
        self.assertTrue(prompts["DA_00014"].startswith("Choose five distinct criteria"))

    def test_planner_cannot_replace_pins_or_skip_eligible_tags(self):
        text_of = {c: str(c) for c in range(1, 9)}
        for supplied, verified, accepted, rejected in [
            ([7, 3, 1, 4, 2], [1, 2], [7, 3, 1, 4, 2], [3, 7, 1, 4, 2]),
            ([7], [1, 2, 3, 4, 5, 6], [7, 6, 5, 4, 3], [7, 8, 5, 4, 3]),
            ([7], [7, 2], [7, 2, 8, 6, 4], [7, 8, 3, 6, 4]),
            ([7], [], [7, 8, 3, 6, 4], [8, 7, 3, 6, 4]),
        ]:
            with self.subTest(supplied=supplied, verified=verified):
                _, allowed, required = stage.anchor_plan_request("Scenario", verified, text_of, supplied)
                args = dict(supplied=supplied, allowed=allowed, required=required)
                self.assertEqual([a["criterion"] for a in stage.validate_plan(plan(accepted), verified, 8, **args)], accepted)
                with self.assertRaises(ValueError):
                    stage.validate_plan(plan(rejected), verified, 8, **args)

    def test_invalid_mapping_fails_before_model_calls(self):
        rows = [{"scenario_id": "gen_1"}]
        criteria = [{"pilot_id": c} for c in range(1, 9)]
        with tempfile.TemporaryDirectory() as temp:
            mapping = Path(temp) / "anchors.json"
            for spec in ([], {"DA_1": [1]}, {"gen_1": "1"}, {"gen_1": [1, 1]},
                         {"gen_1": [9]}, {"gen_1": [True]}, {"gen_1": [1, 2, 3, 4, 5, 6]}):
                with self.subTest(spec=spec):
                    mapping.write_text(json.dumps(spec))
                    with (
                        patch.object(sys, "argv", ["anchored_extremes", "--anchors", str(mapping)]),
                        patch.object(stage, "read_jsonl", side_effect=[criteria, rows]),
                        patch.object(stage, "check_models") as check_models,
                        patch.object(stage, "LLM") as model, redirect_stderr(StringIO()),
                        self.assertRaises(SystemExit) as err,
                    ):
                        stage.main()
                    self.assertEqual(err.exception.code, 2)
                    check_models.assert_not_called()
                    model.assert_not_called()
