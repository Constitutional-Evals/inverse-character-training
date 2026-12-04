import unittest
from argparse import Namespace
from pathlib import Path
from tempfile import TemporaryDirectory
from experiments.local_checkpoints import batch_seed, completion, reserve_output


class Tokenizer:
    def decode(self, tokens, **kwargs):
        return " ".join(str(i) for i in tokens if i != 99)


class LocalCheckpointTests(unittest.TestCase):
    def test_in_bounds_text_still_requires_eos(self):
        self.assertFalse(completion([4, 5, 6], {99}, Tokenizer(), (3, 3))["accepted"])

    def test_eos_ends_text_before_padding(self):
        result = completion([4, 5, 6, 99, 0], {99}, Tokenizer(), (3, 3))
        self.assertTrue(result["accepted"])
        self.assertEqual(result["text"], "4 5 6")
        self.assertEqual(result["token_count"], 4)

    def test_out_of_range_text_is_retained_for_retry_audit(self):
        result = completion([4, 99], {99}, Tokenizer(), (3, 3))
        self.assertFalse(result["accepted"])
        self.assertEqual(result["text"], "4")

    def test_fresh_draws_are_reproducible(self):
        seed = batch_seed(7, 1, ["A", "B"])
        self.assertEqual(seed, batch_seed(7, 1, ["A", "B"]))
        self.assertNotEqual(seed, batch_seed(7, 2, ["A", "B"]))
        self.assertNotEqual(seed, batch_seed(7, 1, ["B", "A"]))


    def test_reservation_blocks_failed_run_and_legacy_finals(self):
        with TemporaryDirectory() as tmp:
            src = Path(tmp) / "inputs.jsonl"
            src.write_text("{}\n")
            args = Namespace(action="score", inputs=src, output=Path(tmp) / "choices.jsonl")
            reserve_output(args)
            src.write_text('{"changed":true}\n')
            with self.assertRaises(FileExistsError):
                reserve_output(args)
            args.output = Path(tmp) / "older-choices.jsonl"
            args.output.write_text("old output\n")
            with self.assertRaises(FileExistsError):
                reserve_output(args)
