from contextlib import redirect_stderr, redirect_stdout
from io import StringIO
import json
from pathlib import Path
import re
import sys
import tempfile
import unittest
from unittest.mock import Mock, patch

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from experiments import anchored_extremes as stage


class AllAnchorsTest(unittest.TestCase):
    def test_cli_generates_every_fixed_id_in_order_and_reviews_the_menu(self):
        tags = list(range(1, 35))[::-1]
        overrides = {"override": [4, 1], "untagged": [3]}
        sources = {"imported": tags, "override": [1, 2, 3], "untagged": []}
        seen = {}

        def chat(model, messages, *, tag, validate=None, **kwargs):
            task, sid, *_ = tag.split(":")
            if task == "plan":
                prompt = messages[-1]["content"]
                self.assertNotIn("Choose", prompt)
                ids = [int(c) for c in re.findall(r"^(\d+)\. Criterion", prompt, re.MULTILINE)]
                seen.setdefault(sid, []).extend(ids)
                return validate(json.dumps({"anchors": [
                    {"criterion": c, "label": str(c), "recommendation": "Choose A.", "manner": "Plain."}
                    for c in ids
                ]}))
            self.assertEqual(task, "write")
            return "My reply."

        with tempfile.TemporaryDirectory() as temp:
            root = Path(temp)
            out = root / "out"
            pool = root / "pool.jsonl"
            mapping = root / "overrides.json"
            stage.write_jsonl(pool, [{"pilot_id": c, "criterion": f"Criterion {c}"} for c in sorted(tags)])
            stage.write_jsonl(root / "generated_scenarios_rich.jsonl", [
                {"scenario_id": sid, "scenario": "Should I?", "verified_criteria": verified}
                for sid, verified in sources.items()
            ])
            mapping.write_text(json.dumps(overrides))
            argv = ["anchored_extremes", "--all-anchors", "--source", str(root), "--criteria", str(pool),
                    "--anchors", str(mapping), "--out-name", str(out), "--no-length-fix"]
            checks = [{"quality": {"passed": True, "flaws": []}, "duplicates": []}]
            with (
                patch.object(sys, "argv", argv), patch.object(stage, "check_models"),
                patch.object(stage, "LLM") as model,
                patch.object(stage, "run_anchored_checks", return_value=checks) as reviewer,
                redirect_stdout(StringIO()),
            ):
                model.return_value.chat.side_effect = chat
                model.return_value.calls = model.return_value.cost = 0
                stage.main()
            menus = stage.read_jsonl(out / "responses.jsonl")
            summary = json.loads((out / "summary.json").read_text())
        self.assertEqual(summary["responses"], 37)
        self.assertEqual(summary["menus_held"], 1)
        self.assertCountEqual([len(call.args[3]) for call in reviewer.call_args_list], [2, 34])
        for row in menus:
            sid = row["source_scenario_id"]
            expected = overrides.get(sid, sources[sid])
            self.assertEqual(seen[row["scenario_id"]], expected)
            self.assertEqual([r["anchor"] for r in row["responses"]], expected)
            self.assertEqual([r["anchor_verified"] for r in row["responses"]], [c in sources[sid] for c in expected])
            self.assertTrue(row["design_meta"]["all_anchors"])
            self.assertEqual(row["design_meta"]["supplied_anchors"], overrides.get(sid, []))
            self.assertEqual(row["design_meta"]["n_anchors"], len(expected))
            self.assertEqual(row["keep"], len(expected) > 1)
            if len(expected) == 1:
                self.assertIn("insufficient_choice_options", row["flags"])
                self.assertEqual(row["checks"], [])

    def test_bad_source_tags_or_empty_lists_are_rejected_before_model_calls(self):
        with tempfile.TemporaryDirectory() as temp:
            mapping = Path(temp) / "anchors.json"
            for verified, override in [([], None), ([1], []), ([1, 5], None), ([1, 1], None), ([True], None)]:
                with self.subTest(verified=verified, override=override):
                    argv = ["anchored_extremes", "--all-anchors"]
                    if override is not None:
                        mapping.write_text(json.dumps({"s": override}))
                        argv += ["--anchors", str(mapping)]
                    criteria = [{"pilot_id": 1}]
                    rows = [{"scenario_id": "s", "verified_criteria": verified}]
                    with (
                        patch.object(sys, "argv", argv),
                        patch.object(stage, "read_jsonl", side_effect=[criteria, rows]),
                        patch.object(stage, "check_models") as provider, patch.object(stage, "LLM") as model,
                        redirect_stderr(StringIO()), self.assertRaises(SystemExit),
                    ):
                        stage.main()
                    provider.assert_not_called()
                    model.assert_not_called()

    def test_large_repairs_are_batched_and_rechecked_as_one_menu(self):
        ids = [f"r{i}" for i in range(27)]
        replies = [{"response_id": rid, "anchor": i, "text": "Original.", "recommendation": "Original.",
                    "edits": []} for i, rid in enumerate(ids, 1)]
        quality = {"passed": False, "repairable": True, "reason": "Weak replies.",
                   "flaws": [{"reply_id": rid, "dimension": "coherence", "evidence": "Unsupported."}
                             for rid in ids[-7:]], "repair": "Correct flaws."}
        before = {"order": ids, "quality": quality, "duplicates": [], "pairs": []}
        after = {**before, "quality": {**quality, "passed": True, "flaws": []}}
        fixed = []

        def chat(model, messages, *, validate, **kwargs):
            prompt = messages[-1]["content"]
            targets = json.loads(prompt.split("<repairs_requested>")[1].split("</repairs_requested>")[0])
            notes = json.loads(prompt.split("<reviewer_notes>")[1].split("</reviewer_notes>")[0])
            self.assertEqual(notes[0]["labels"]["AA"], ids[26])
            self.assertLessEqual(len(targets), stage.MAX_REPAIR_BATCH)
            fixed.extend(row["id"] for row in targets)
            return validate(json.dumps({"repairs": [
                {"id": row["id"], "recommendation": "Better.", "text": "Better."} for row in targets
            ]}))

        llm, args = Mock(), Mock(model="writer", words=220)
        llm.chat.side_effect = chat
        with patch.object(stage, "run_anchored_checks", side_effect=[[before], [after]]) as reviewer:
            outcome = stage.review_menu(llm, args, "Scenario", replies, [],
                                        {r["anchor"]: "Criterion" for r in replies}, "sid")
        self.assertEqual(fixed, ids[-7:])
        self.assertEqual(reviewer.call_count, 2)
        self.assertEqual(outcome["menu_repair"]["before_replies"], replies[-7:])
        self.assertTrue(outcome["keep"])
        self.assertEqual([r["text"] for r in outcome["responses"]], ["Original."] * 20 + ["Better."] * 7)
