import json
import unittest
from pathlib import Path
from tempfile import TemporaryDirectory
from unittest.mock import patch

from profiler import validation
from profiler.kernels.attention_model import _backing, _request

_LOG = """engine: the arena: 3 of 3 pieces in reserved huge pages
engine:   reserved huge pages   8.00GiB / arena_5.00GiB,kv_1.00GiB,ckpt_0.00GiB / arena_3.00GiB,kv_1.00GiB,ckpt_0.00GiB
"""


def leg(arm):
    return {
        "arm": arm,
        "cards": 2,
        "revision": "rev",
        "flags": [],
        "model": "example",
        "binary": arm,
        "arena_pieces": 3,
        "kv_reserved_gib": 1,
        "available_before_gib": 30,
        "available_after_gib": 30,
        "requests": [
            {
                "id": str(n),
                "prompt_tokens": n,
                "tokens": 32,
                "finish": "length",
                "sha": "same",
                "bad": [],
                "prefill_tps": 100 if arm == "A" else 95,
                "ttft": 0.5,
                "decode_tps": 80,
            }
            for n in (120, 240)
        ],
    }


class Validation(unittest.TestCase):
    def test_reserved_memory_must_be_observed(self):
        self.assertEqual(_backing(_LOG), (3, 1.0))
        for text in (
            "",
            _LOG.replace("3 of", "2 of"),
            _LOG.replace("kv_1", "kv_0", 1),
            _LOG + "fell back from reserved huge pages",
        ):
            with self.assertRaises(ValueError):
                _backing(text)

    def test_extract_reference_user_turn(self):
        body = _request({"text": "<|im_start|>user\nfirst\nsecond<|im_end|>", "thinking": False})
        self.assertEqual(body["messages"][0]["content"], "first\nsecond")
        with self.assertRaises(ValueError):
            _request({"text": "missing"})

    def test_complete_pairs(self):
        rows = [leg(a) for a in "ABBA"]
        rows[3]["requests"][0]["prefill_tps"] = 102
        stats = validation.summarize(rows)[0]["metrics"]["prefill_tps"]
        self.assertEqual(stats["A"], {"median": 101, "min": 100, "max": 102})
        self.assertAlmostEqual(stats["change"], 95 / 101 - 1)
        with self.assertRaisesRegex(ValueError, "ABBA"):
            validation.summarize(rows[:-1])
        rows[1]["requests"][0]["sha"] = "different"
        with self.assertRaisesRegex(ValueError, "output mismatch"):
            validation.summarize(rows)

    def test_stop_at_first_mismatch(self):
        with TemporaryDirectory() as tmp:
            root = Path(tmp)
            (root / "comparison.json").write_text(json.dumps({"revision": "rev", "kernel": "flash-next-attention"}))
            for arm in "AB":
                folder = root / f"build-{arm}"
                folder.mkdir()
                (folder / "verified.json").write_text("{}")

            def fake(cmd, **kwargs):
                self.assertEqual(cmd[0], root / "launcher")
                folder = cmd[-3]
                folder.mkdir()
                row = leg(cmd[-4])
                if row["arm"] == "B":
                    row["model"] = "wrong"
                (folder / "result.json").write_text(json.dumps(row))

            with patch("profiler.validation.subprocess.run", side_effect=fake) as launch, patch("time.sleep"):
                with self.assertRaisesRegex(ValueError, "configuration"):
                    validation.validate(root, root / "launcher", root / "out", 5, 1)
                self.assertEqual(launch.call_count, 2)
                self.assertFalse((root / "out/summary.json").exists())
