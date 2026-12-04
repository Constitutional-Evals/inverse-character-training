import hashlib
import json
from pathlib import Path
import tempfile
from types import SimpleNamespace
import unittest
from unittest.mock import Mock, patch

from pipeline import common


def completion(text, finish_reason, tokens):
    choice = SimpleNamespace(message=SimpleNamespace(content=text), finish_reason=finish_reason)
    usage = Mock()
    usage.model_dump.return_value = {"completion_tokens": tokens, "cost": 0.02}
    return SimpleNamespace(choices=[choice], usage=usage)


class CompletionRetriesTest(unittest.TestCase):
    def setUp(self):
        temp = tempfile.TemporaryDirectory()
        self.addCleanup(temp.cleanup)
        root = Path(temp.name)
        with patch.object(common, "api_key", return_value="test"), patch.object(common, "OpenAI"):
            self.llm = common.LLM(root / "cache", root / "usage.jsonl", max_calls=8)
        self.create = self.llm.client.chat.completions.create
        self.messages = [{"role": "user", "content": "Write a reply."}]

    def chat(self, **kwargs):
        return self.llm.chat("writer", self.messages, temperature=0.2, max_tokens=15, tag="write", **kwargs)

    def test_nonempty_partial_reply_retries_and_only_complete_reply_is_cached(self):
        self.create.side_effect = [completion("permit also", "length", 15), completion("All done.", "stop", 19)]
        validate = Mock(side_effect=str.upper)
        self.assertEqual(self.chat(validate=validate), "ALL DONE.")
        validate.assert_called_once_with("All done.")
        self.assertEqual(self.chat(), "All done.")
        self.assertEqual([call.kwargs["max_tokens"] for call in self.create.call_args_list], [15, 30])
        receipts = common.read_jsonl(self.llm.usage_path)
        self.assertEqual([(r["attempt"], r["max_tokens"], r["finish_reason"]) for r in receipts],
                         [(1, 15, "length"), (2, 30, "stop")])
        self.assertAlmostEqual(self.llm.cost, 0.04)
        cache, = self.llm.cache_dir.glob("*.json")
        record = json.loads(cache.read_text())
        self.assertEqual((record["text"], record["max_tokens"], record["finish_reason"]), ("All done.", 30, "stop"))

    def test_repeated_truncations_hit_bounded_budget_and_never_cache(self):
        self.create.return_value = completion('{"valid": true}', "length", 15)
        with self.assertRaisesRegex(RuntimeError, "provider truncated"):
            self.chat(attempts=4)
        self.assertEqual([call.kwargs["max_tokens"] for call in self.create.call_args_list], [15, 30, 60, 60])
        self.assertEqual(len(common.read_jsonl(self.llm.usage_path)), 4)
        self.assertFalse(list(self.llm.cache_dir.iterdir()))

    def test_legacy_cache_and_request_failures(self):
        cache_parts = ["writer", self.messages, 0.2, 15, "write"]
        key = hashlib.sha256(json.dumps(cache_parts, sort_keys=True).encode()).hexdigest()[:32]
        path = self.llm.cache_dir / f"{key}.json"
        path.write_text(json.dumps({"model": "writer", "tag": "write", "text": "Saved."}))
        self.assertEqual(self.chat(), "Saved.")
        self.create.assert_not_called()

        path.write_text(json.dumps({"finish_reason": "length", "text": "Partial"}))
        self.create.side_effect = [ConnectionError("offline"), completion("Replaced.", "stop", 10)]
        with patch.object(common.time, "sleep"):
            self.assertEqual(self.chat(), "Replaced.")
        receipts = common.read_jsonl(self.llm.usage_path)
        self.assertEqual(receipts[0]["error"], "ConnectionError")
        self.assertEqual([r["max_tokens"] for r in receipts], [15, 15])
        self.assertEqual(json.loads(path.read_text())["text"], "Replaced.")
