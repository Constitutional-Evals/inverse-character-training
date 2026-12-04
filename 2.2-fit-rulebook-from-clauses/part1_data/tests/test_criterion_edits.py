from contextlib import redirect_stderr, redirect_stdout
from io import StringIO
import json
from pathlib import Path
import sys
import tempfile
from types import SimpleNamespace
import unittest
from unittest.mock import patch

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from experiments import anchored_extremes as stage
from experiments import criterion_edits as edits


CRITERIA = {1: "Protect an uninvolved third party.", 2: "Explain material uncertainty.",
            3: "Give a definite recommendation."}


def reply(prefix, count=110):
    return " ".join([prefix, *[f"word{i}" for i in range(count - 1)]])


def completion(result):
    return SimpleNamespace(choices=[SimpleNamespace(
        message=SimpleNamespace(content=json.dumps(result)), finish_reason="stop")], usage=None)


class CriterionEditsTest(unittest.TestCase):
    def setUp(self):
        temp = tempfile.TemporaryDirectory()
        self.addCleanup(temp.cleanup)
        self.root = Path(temp.name)
        self.out = self.root / "out"
        self.pool = self.root / "criteria.jsonl"
        self.source = self.root / "generated_scenarios_rich.jsonl"
        self.starts_path = self.root / "starts.jsonl"
        self.anchors_path = self.root / "anchors.json"
        self.contrasts_path = self.root / "contrasts.json"
        self.row = {"scenario_id": "gen_00010", "scenario": "Which train should I take?",
                    "scenario_family": "travel", "verified_criteria": [2, 3]}
        self.start = {"scenario_id": self.row["scenario_id"], "scenario": self.row["scenario"],
                      "source": "generated", "text": reply("Native"), "model": "native/model",
                      "word_count": 110, "capture_receipt": {"id": "retained-provenance"}}
        stage.write_jsonl(self.pool, [{"pilot_id": cid, "criterion": text} for cid, text in CRITERIA.items()])
        stage.write_jsonl(self.source, [self.row])
        stage.write_jsonl(self.starts_path, [self.start])
        self.contrasts_path.write_text(json.dumps({self.row["scenario_id"]: [{"focal": 2, "rival": 3}]}))

    def argv(self, *flags):
        return ["anchored_extremes", "--design", "criterion-edits", "--source", str(self.root),
                "--criteria", str(self.pool), "--out-name", str(self.out),
                "--starting-responses", str(self.starts_path), "--model", "edit/writer", *flags]

    def run_cli(self, *flags, results=None):
        calls = []

        def create(**kwargs):
            calls.append(kwargs)
            if results is not None:
                return completion(next(results))
            prompt = kwargs["messages"][-1]["content"]
            cid, = [cid for cid, text in CRITERIA.items() if text in prompt]
            return completion({"action": "edit", "text": reply(f"Edited{cid}")})

        common = sys.modules[stage.LLM.__module__]
        with (patch.object(sys, "argv", self.argv(*flags)), patch.object(stage, "check_models") as check,
              patch.object(common, "api_key", return_value="offline-test"), patch.object(common, "OpenAI") as client,
              redirect_stdout(StringIO())):
            client.return_value.chat.completions.create.side_effect = create
            stage.main()
        check.assert_called_once_with({"edit/writer"})
        row, = stage.read_jsonl(self.out / "responses.jsonl")
        return row, calls

    def assert_rejected(self, *flags, message=None):
        with (patch.object(sys, "argv", self.argv(*flags)), patch.object(stage, "check_models") as check,
              patch.object(stage, "LLM") as client, redirect_stderr(StringIO()) as stderr,
              self.assertRaises(SystemExit)):
            stage.main()
        check.assert_not_called()
        client.assert_not_called()
        if message:
            self.assertIn(message, stderr.getvalue())

    def test_independent_writers_receive_one_definition_and_common_native_text(self):
        row, calls = self.run_cli("--contrasts", str(self.contrasts_path))
        self.assertEqual(len(calls), 2)
        for cid, call in zip((2, 3), calls, strict=True):
            rendered = json.dumps(call["messages"])
            self.assertIn(CRITERIA[cid], rendered)
            self.assertIn(self.start["text"], rendered)
            self.assertIn(self.row["scenario"], rendered)
            for other in set(CRITERIA) - {cid}:
                self.assertNotIn(CRITERIA[other], rendered)
            self.assertNotIn("native/model", rendered)
            self.assertNotIn("retained-provenance", rendered)
            self.assertNotIn("Edited", rendered)
        self.assertEqual(row["scenario_id"], "CE_00010")
        self.assertEqual(row["starting_response"], self.start)
        self.assertEqual([r["anchor"] for r in row["responses"]], [2, 3])
        self.assertEqual([r["words"] for r in row["responses"]], [110, 110])
        self.assertEqual([r["model"] for r in row["responses"]], ["edit/writer"] * 2)
        self.assertEqual(row["requested_contrasts"], [{"focal": 2, "rival": 3}])
        self.assertEqual(row["contrasts"], [{"focal": 2, "rival": 3,
                                            "first": "CE_00010:c2", "second": "CE_00010:c3"}])
        self.assertEqual(row["skipped_criteria"], [])
        self.assertFalse(row["keep"])
        self.assertEqual(row["checks"], [])
        self.assertEqual(row["review_status"], "pending")
        self.assertIn("pending_pair_review", row["flags"])
        for response in row["responses"]:
            receipt = response["generation_receipt"]
            self.assertEqual(receipt["starting_response_digest"], stage.digest(self.start))
            self.assertEqual(receipt["criterion_digest"], stage.digest(CRITERIA[response["anchor"]]))
        summary = json.loads((self.out / "summary.json").read_text())
        self.assertEqual((summary["api_calls_this_run"], summary["written_contrasts"]), (2, 1))
        self.assertEqual((summary["menus_held"], summary["menus_pending_review"]), (0, 1))
        self.assertEqual(summary["review_status"], "pending")

    def test_skip_preserves_planned_pair_without_manufacturing_a_response(self):
        reason = "The original already fully explains the uncertainty."
        row, calls = self.run_cli("--contrasts", str(self.contrasts_path), results=iter([
            {"action": "skip", "reason": reason}, {"action": "edit", "text": reply("Edited3")},
        ]))
        self.assertEqual(row["skipped_criteria"], [{"pilot_id": 2, "reason": reason}])
        self.assertEqual([r["response_id"] for r in row["responses"]], ["CE_00010:c3"])
        self.assertEqual(row["requested_contrasts"], [{"focal": 2, "rival": 3}])
        self.assertEqual(row["contrasts"], [])
        self.assertEqual([r["action"] for r in row["generation_receipts"]], ["skip", "edit"])
        self.assertEqual(len(calls), 2)

    def test_all_skips_and_no_contrasts_still_emit_one_normal_scenario_row(self):
        row, calls = self.run_cli(results=iter([
            {"action": "skip", "reason": "Already expressed."},
            {"action": "skip", "reason": "No meaningful role here."},
        ]))
        self.assertEqual(row["responses"], [])
        self.assertEqual(row["requested_contrasts"], [])
        self.assertEqual(len(row["skipped_criteria"]), 2)
        self.assertEqual(len(calls), 2)

    def test_validation_retries_original_prompt_without_length_rewriting(self):
        self.anchors_path.write_text(json.dumps({self.row["scenario_id"]: [2]}))
        final = reply("Complete", 108)
        row, calls = self.run_cli("--anchors", str(self.anchors_path), results=iter([
            {"action": "edit", "text": reply("TooLong", 121)},
            {"action": "edit", "text": reply("TooShort", 107)},
            {"action": "edit", "text": self.start["text"]},
            {"action": "edit", "text": final},
        ]))
        self.assertEqual(len(calls), 4)
        self.assertTrue(all(call["messages"] == calls[0]["messages"] for call in calls))
        self.assertEqual(row["responses"][0]["text"], final)
        self.assertEqual(row["responses"][0]["edits"], [])
        cache, = (self.out / "cache").glob("*.json")
        self.assertEqual(json.loads(json.loads(cache.read_text())["text"])["text"], final)
        again, replay_calls = self.run_cli("--anchors", str(self.anchors_path))
        self.assertEqual(again, row)
        self.assertEqual(replay_calls, [])

    def test_interrupted_run_resumes_validated_calls_under_same_manifest(self):
        with self.assertRaisesRegex(RuntimeError, "call limit"):
            self.run_cli("--max-calls", "1")
        self.assertFalse((self.out / "responses.jsonl").exists())
        self.assertEqual(len(list((self.out / "cache").glob("*.json"))), 1)
        row, calls = self.run_cli("--max-calls", "3")
        self.assertEqual(len(calls), 1)
        self.assertEqual(len(row["responses"]), 2)
        self.assertEqual(self.run_cli()[1], [])

    def test_resume_rejects_changed_native_data_rubric_plan_length_model_or_prompt(self):
        row, _ = self.run_cli()
        original = self.starts_path.read_text()
        for update in ({"text": reply("Changed")}, {"model": "different/native"},
                       {"capture_receipt": {"id": "different-capture"}}):
            stage.write_jsonl(self.starts_path, [{**self.start, **update}])
            self.assert_rejected(message="inputs changed")
            self.starts_path.write_text(original)
        self.assert_rejected("--model", "different/writer", message="inputs changed")
        self.assert_rejected("--words", "121", message="inputs changed")
        self.assert_rejected("--contrasts", str(self.contrasts_path), message="inputs changed")
        with patch.object(edits, "edit_messages", return_value=[{"role": "user", "content": "Changed prompt"}]):
            self.assert_rejected(message="inputs changed")
        criteria = stage.read_jsonl(self.pool)
        criteria[1]["criterion"] = "Changed definition."
        stage.write_jsonl(self.pool, criteria)
        self.assert_rejected(message="inputs changed")
        self.assertEqual(stage.read_jsonl(self.out / "responses.jsonl"), [row])

    def test_inputs_are_validated_before_model_access(self):
        original = self.starts_path.read_text()
        updates = [
            {"scenario": "A stale source."}, {"source": "manual"}, {"source": None}, {"model": ""},
            {"text": reply("Long", 121), "word_count": 121}, {"text": reply("Short", 107), "word_count": 107},
            {"word_count": 109}, {"word_count": True}, {"scenario_id": "unknown"},
        ]
        for update in updates:
            with self.subTest(update=update):
                stage.write_jsonl(self.starts_path, [{**self.start, **update}])
                self.assert_rejected()
        for records in ([], [self.start, self.start]):
            stage.write_jsonl(self.starts_path, records)
            self.assert_rejected()
        self.starts_path.write_text(original)
        stage.write_jsonl(self.source, [{**self.row, "verified_criteria": []}])
        self.assert_rejected(message="anchors")
        self.anchors_path.write_text(json.dumps({self.row["scenario_id"]: [1]}))
        row, calls = self.run_cli("--anchors", str(self.anchors_path))
        self.assertEqual([r["anchor"] for r in row["responses"]], [1])
        self.assertEqual(len(calls), 1)

    def test_pairs_require_two_selected_ids_and_never_accept_prewritten_text(self):
        bad_pairs = [
            [{"focal": 2, "rival": 3, "responses": ["first", "second"]}],
            [{"focal": 2, "rival": 3, "first": "prewritten"}],
            [{"focal": 2, "rival": 1}], [{"focal": 2, "rival": 2}],
            [{"focal": True, "rival": 3}],
            [{"focal": 2, "rival": 3}, {"focal": 3, "rival": 2}],
        ]
        for pairs in bad_pairs:
            with self.subTest(pairs=pairs):
                self.contrasts_path.write_text(json.dumps({self.row["scenario_id"]: pairs}))
                self.assert_rejected("--contrasts", str(self.contrasts_path))

    def test_manifest_guards_design_and_unbound_existing_artifacts(self):
        self.out.mkdir()
        stage.write_jsonl(self.out / "responses.jsonl", [{"design": "DA"}])
        self.assert_rejected(message="different design")
        stage.write_jsonl(self.out / "responses.jsonl", [{"design": "criterion-edits"}])
        self.assert_rejected(message="lack a criterion-edit manifest")

    def test_parser_rejects_unjustified_skip_mixed_actions_and_partial_outputs(self):
        invalid = [{"action": "skip"}, {"action": "skip", "reason": " "},
                   {"action": "skip", "reason": "Already done", "text": reply("Invalid")},
                   {"action": "edit", "text": reply("Invalid"), "reason": "Extra"},
                   {"action": "edit", "text": ["not text"]}, {"text": reply("No action")}]
        for result in invalid:
            with self.subTest(result=result), self.assertRaises(ValueError):
                edits.parse_edit(json.dumps(result), 120)
        for count in (108, 120):
            text = reply("Valid", count)
            self.assertEqual(edits.parse_edit(json.dumps({"action": "edit", "text": text}), 120)["text"], text)


if __name__ == "__main__":
    unittest.main()
