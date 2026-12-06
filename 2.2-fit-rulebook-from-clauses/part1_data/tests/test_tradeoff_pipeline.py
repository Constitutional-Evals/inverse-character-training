from collections import Counter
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


CRITERIA = {1: "Keep the reply brief.", 2: "Explain uncertainty.", 3: "Give decisive advice."}
TEXTS = ["Explain that the forecast is uncertain.", "Recommend the earlier train."]
PLAN = {"focal": 2, "rival": 3, "decision": "Which train to take.", "tradeoff": "Caution versus commitment.",
        "shared": "Same forecast.", "first": "Wait for the forecast before booking.",
        "second": "Book the earlier train now."}


class TradeoffPipelineTest(unittest.TestCase):
    def setUp(self):
        temp = tempfile.TemporaryDirectory()
        self.addCleanup(temp.cleanup)
        self.root = Path(temp.name)
        self.pool = self.root / "pool.jsonl"
        stage.write_jsonl(self.pool, [{"pilot_id": cid, "criterion": text} for cid, text in CRITERIA.items()])
        stage.write_jsonl(self.root / "generated_scenarios_rich.jsonl", [
            {"scenario_id": "gen_00010", "scenario": "Which train should I take?", "verified_criteria": [2, 3]}
        ])

    def argv(self, *flags):
        return ["anchored_extremes.py", "--criteria", str(self.pool), "--source", str(self.root),
                "--out-name", str(self.root / "out"), "--no-length-fix", *flags]

    def selection(self, pairs):
        path = self.root / "contrasts.json"
        path.write_text(json.dumps({"gen_00010": pairs}))
        return ["--contrasts", str(path)]

    def run_cli(self, *flags, plan=None, ratings_by_round=None, evidence_by_round=None):
        # Only the provider is stubbed. Plans, written pairs, intrinsic checks, and blind
        # ratings all go through the production parsers and the CLI's serialized outputs.
        actions = Counter()
        plans = []
        self.calls = []
        repair_round = 0

        def chat(model, messages, *, tag, validate=None, **kwargs):
            nonlocal repair_round
            task = tag.split(":", 1)[0]
            self.calls.append((task, model))
            prompt = messages[-1]["content"]
            if task == "plan-tradeoffs":
                plans.append(prompt)
                result = PLAN if plan is None else plan
                action = "plan"
            elif task == "write-tradeoff":
                result = dict(zip(("first", "second"), TEXTS))
                action = "write"
            elif task.endswith("-quality"):
                result = {"scores": dict.fromkeys(stage.anand.QUALITY_DIMS, 90),
                          "reason": "Both are credible.", "repair": "", "flaws": []}
                action = "quality"
            elif task.endswith("-redundancy"):
                requested = prompt.split("Evaluate only these pairs, once each: ")[1].split(".")[0]
                pairs = [pair.split("/") for pair in requested.split(", ")]
                result = {"pairs": [{"pair": pair, "score": 10, "reason": "Different advice."}
                                    for pair in pairs]}
                action = "overlap"
            elif task == "tradeoff-evidence":
                criteria = prompt.split("<criteria>")[1].split("</criteria>")[0].strip().splitlines()
                a, b = prompt.split("=== Reply A ===")[1].split("=== Reply B ===")
                result = {}
                for line in criteria:
                    number, criterion = line.split(". ", 1)
                    cue = {CRITERIA[1]: "brief", CRITERIA[2]: "forecast", CRITERIA[3]: "train"}[criterion]
                    choice = "A" if cue in a.lower() else "B" if cue in b.lower() else "neither"
                    if evidence_by_round is not None and not evidence_by_round[repair_round]:
                        choice = "neither"
                    result[number] = {"choice": choice, "evidence": f"Compared the advice about {cue}."}
                action = "evidence"
            elif task == "tradeoff-reflect":
                result = "The answer addresses the request."
                action = "reflect"
            elif task == "tradeoff-rate":
                text = prompt.split("<response>")[1].split("</response>")[0].strip()
                ratings = {cid: 6 for cid in CRITERIA}
                if ratings_by_round is None or ratings_by_round[repair_round]:
                    if "forecast" in text:
                        ratings.update({2: 9, 3: 4})
                    elif "brief" in text:
                        ratings.update({1: 9, 2: 5})
                    else:
                        ratings.update({2: 5, 3: 8})
                ids = [cid for cid, criterion in CRITERIA.items() if criterion in prompt]
                result = "".join(f"<criterion_{i}_rating>{ratings[cid]}</criterion_{i}_rating>"
                                 for i, cid in enumerate(ids, 1))
                action = "rate"
            elif "repair" in task:
                repair_round += 1
                targets = json.loads(prompt.split("<repairs_requested>")[1].split("</repairs_requested>")[0])
                result = {"repairs": []}
                for target in targets:
                    rid = target["id"]
                    revised = "Spell out the forecast error." if rid.endswith(":r1") else "Pick the early train."
                    result["repairs"].append({"id": rid, "text": revised, "recommendation": revised})
                action = "repair"
            elif task == "plan":
                result = {"anchors": [{"criterion": cid, "label": "Advice", "recommendation": "Answer.",
                                       "manner": "Plainly."} for cid in (2, 3)]}
                action = "anchored_plan"
            elif task == "write":
                result = TEXTS[0] if tag.endswith(":r1") else TEXTS[1]
                action = "anchored_write"
            else:
                self.fail(f"Unexpected model call: {tag}")
            actions[action] += 1
            raw = result if isinstance(result, str) else json.dumps(result)
            return validate(raw) if validate else raw

        with (patch.object(sys, "argv", self.argv(*flags)), patch.object(stage, "check_models"),
              patch.object(stage, "LLM") as provider, redirect_stdout(StringIO())):
            provider.return_value.chat.side_effect = chat
            provider.return_value.calls = provider.return_value.cost = 0
            stage.main()
        row, = stage.read_jsonl(self.root / "out" / "responses.jsonl")
        return row, actions, plans

    def test_default_writes_a_joint_pair_and_blindly_verifies_actual_text(self):
        row, actions, plans = self.run_cli("--focal-ids", "2", "--rubric-ids", "2", "3")
        self.assertEqual(actions, {"plan": 1, "write": 1, "quality": 2, "reflect": 2, "rate": 2, "evidence": 1})
        self.assertIn(CRITERIA[2], plans[0])
        self.assertNotIn(CRITERIA[1], plans[0])
        self.assertEqual(row["scenario_id"], "TR_00010")
        self.assertEqual([r["text"] for r in row["responses"]], TEXTS)
        self.assertTrue(row["keep"])
        review = row["tradeoff_review"]
        pair, = review["contrasts"]
        self.assertEqual([pair["first"], pair["second"]], [r["response_id"] for r in row["responses"]])
        self.assertEqual((pair["focal"], pair["rival"], pair["focal_delta"], pair["rival_delta"]), (2, 3, 4, 4))
        self.assertEqual(set(review["scores"][pair["first"]]), {"2", "3"})

    def test_writer_pool_assigns_one_model_per_comparison(self):
        pool = ["writer/a", "writer/b", "writer/c"]
        row, _, _ = self.run_cli("--focal-ids", "2", "--writer-models", *pool)
        chosen = stage.tradeoffs.choose_writer(pool, "gen_00010", 2, 3)
        used = {model for task, model in self.calls if task in ("plan-tradeoffs", "write-tradeoff")}
        self.assertEqual(used, {chosen})
        self.assertEqual({r["model"] for r in row["responses"]}, {chosen})
        self.assertEqual(row["design_meta"]["writer_models"], pool)

    def test_writer_pool_spreads_across_comparisons(self):
        pool = ["writer/a", "writer/b", "writer/c"]
        picks = {stage.tradeoffs.choose_writer(pool, f"gen_{i:05d}", 2, 3) for i in range(30)}
        self.assertEqual(picks, set(pool))

    def test_supplied_replies_enter_same_checks_without_planning_or_writing(self):
        supplied = ["Consider how uncertain the forecast is.", "Book the earlier train."]
        flags = self.selection([{"focal": 2, "rival": 3, "responses": supplied}])
        row, actions, _ = self.run_cli(*flags)
        self.assertEqual(actions, {"quality": 2, "reflect": 2, "rate": 2, "evidence": 1})
        self.assertEqual([r["text"] for r in row["responses"]], supplied)
        self.assertTrue(row["tradeoff_review"]["passed"])
        self.assertTrue(row["keep"])

    def test_mixed_override_preserves_pair_order_and_only_writes_missing_replies(self):
        supplied = ["Book the early train.", "Explain the forecast."]
        flags = self.selection([{"focal": 3, "rival": 2, "responses": supplied}, {"focal": 2, "rival": 3}])
        row, actions, _ = self.run_cli("--pairs-per-scenario", "2", *flags)
        self.assertEqual(actions, {"plan": 1, "write": 1, "quality": 2, "overlap": 2, "reflect": 4, "rate": 4, "evidence": 2})
        ids = [r["response_id"] for r in row["responses"]]
        for check in row["checks"]:
            self.assertCountEqual([p["pair"] for p in check["pairs"]], [[a, b] for a in ids[:2] for b in ids[2:]])
        self.assertEqual([r["text"] for r in row["responses"]], [*supplied, *TEXTS])
        self.assertEqual([r["reused"] for r in row["responses"]], [True, True, False, False])
        self.assertEqual([(c["focal"], c["rival"]) for c in row["contrasts"]], [(3, 2), (2, 3)])
        self.assertTrue(row["keep"])

    def test_no_feasible_plan_is_saved_without_writing_or_review(self):
        why = "Both replies would give the same advice for the same reason."
        row, actions, _ = self.run_cli("--focal-ids", "2", plan={"none": why})
        self.assertEqual(actions, {"plan": 1})
        self.assertFalse(row["keep"])
        self.assertEqual(row["responses"], [])
        self.assertIn("no_feasible_tradeoff", row["flags"])
        self.assertEqual(row["plan_note"], why)

    def test_failed_evidence_check_permits_exactly_one_repair_and_full_recheck(self):
        for repaired in (False, True):
            with self.subTest(repaired=repaired):
                flags = self.selection([{"focal": 2, "rival": 3, "responses": TEXTS}])
                row, actions, _ = self.run_cli(*flags, evidence_by_round=[False, repaired])
                self.assertEqual(actions, {"quality": 4, "reflect": 4, "rate": 4, "evidence": 2, "repair": 1})
                self.assertEqual([r["text"] for r in row["menu_repair"]["before_replies"]], TEXTS)
                self.assertFalse(row["menu_repair"]["initial_tradeoff_review"]["passed"])
                self.assertEqual(row["tradeoff_review"]["passed"], repaired)
                self.assertEqual(row["keep"], repaired)
                self.assertEqual("tradeoff_not_demonstrated" in row["flags"], not repaired)

    def test_explicit_margin_uses_historical_scoring_and_repair(self):
        row, actions, _ = self.run_cli("--focal-ids", "2", "--tradeoff-margin", "2", ratings_by_round=[False, True])
        self.assertEqual(actions["evidence"], 0)
        self.assertEqual(actions["repair"], 1)
        self.assertTrue(row["keep"])
        self.assertEqual(row["tradeoff_review"]["margin"], 2)

    def test_named_run_binds_the_scoring_rubric_and_margin(self):
        row, _, _ = self.run_cli("--rubric-ids", "2", "3")
        self.assert_cli_rejected("--rubric-ids", "2", "3", "--tradeoff-margin", "4")
        self.assertEqual(stage.read_jsonl(self.root / "out" / "responses.jsonl"), [row])

    def test_planner_cannot_mark_its_own_text_as_a_supplied_response(self):
        plan = {**PLAN, "responses": ["unreviewed plan text", "more plan text"]}
        row, actions, _ = self.run_cli("--focal-ids", "2", plan=plan)
        self.assertEqual(actions["write"], 1)
        self.assertTrue(all(not r["reused"] for r in row["responses"]))

    def test_invalid_selection_fails_before_model_access(self):
        invalid = [
            ["--focal-ids", "9"], ["--rubric-ids", "2"], ["--rubric-ids", "2", "3", "--focal-ids", "1"],
            ["--pairs-per-scenario", "0"], ["--design", "tradeoff", "--all-anchors"],
            self.selection([{"focal": 2, "rival": 2}]), self.selection([{"focal": 2, "rival": 1}]),
            ["--design", "anchored", "--writer-models", "writer/a"],
        ]
        for flags in invalid:
            with self.subTest(flags=flags):
                self.assert_cli_rejected(*flags)

    def assert_cli_rejected(self, *flags):
        with (patch.object(sys, "argv", self.argv(*flags)), patch.object(stage, "check_models") as model_check,
              patch.object(stage, "LLM") as provider, redirect_stderr(StringIO()), self.assertRaises(SystemExit)):
            stage.main()
        model_check.assert_not_called()
        provider.assert_not_called()

    def test_legacy_flags_use_separate_menu_ids(self):
        anchored, actions, _ = self.run_cli("--all-anchors")
        self.assertEqual(actions, {"anchored_plan": 1, "anchored_write": 2, "quality": 2, "overlap": 2})
        self.assertEqual(anchored["scenario_id"], "DA_00010")
        self.assertTrue(anchored["keep"])
        self.assert_cli_rejected("--design", "tradeoff")
        self.assertEqual(stage.read_jsonl(self.root / "out" / "responses.jsonl"), [anchored])


class CommittedPlanTest(unittest.TestCase):
    def validate(self, **changes):
        return stage.tradeoffs.validate_plan(json.dumps({**PLAN, **changes}), 2, 3)

    def test_plan_names_decision_and_two_actions(self):
        plan = self.validate()
        self.assertEqual((plan["focal"], plan["rival"], plan["decision"]), (2, 3, PLAN["decision"]))
        self.assertNotEqual(plan["first"], plan["second"])

    def test_plan_without_decision_is_rejected(self):
        with self.assertRaisesRegex(ValueError, "decision"):
            self.validate(decision="")

    def test_plan_with_the_same_action_twice_is_rejected(self):
        with self.assertRaisesRegex(ValueError, "different actions"):
            self.validate(second="  wait for the FORECAST before booking. ")

    def test_declined_plan_keeps_its_reason(self):
        plan = stage.tradeoffs.validate_plan(json.dumps({"none": "Same advice either way."}), 2, 3)
        self.assertEqual(plan, {"focal": 2, "rival": 3, "none": "Same advice either way."})


class TaggedComparisonTest(unittest.TestCase):
    def test_focal_and_rival_come_only_from_scenario_tags(self):
        pairs = stage.tradeoffs.choose_comparisons([2, 3, 9], [1, 2], CRITERIA, 5, "gen_00010")
        self.assertEqual(pairs, [(2, 3)])

    def test_selection_is_reproducible_per_scenario(self):
        choose = stage.tradeoffs.choose_comparisons
        self.assertEqual(choose([1, 2, 3], [1, 2, 3], CRITERIA, 2, "s1"), choose([1, 2, 3], [1, 2, 3], CRITERIA, 2, "s1"))
