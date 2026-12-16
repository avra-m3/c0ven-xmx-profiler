import unittest
from pathlib import Path
from tempfile import TemporaryDirectory

from profiler.registry import ADAPTERS
from profiler.spec import candidates
from profiler.timing import workloads_for

ENDS = [255000, 524288, 1000000, 1048576]


class LongContext(unittest.TestCase):
    def test_scope_and_schedule_parity(self):
        for model in ("qwen4", "flash-next"):
            for family in ("attention", "index-score", "index-score-tiles"):
                name = f"{model}-{family}"
                original = ADAPTERS[name]
                long = ADAPTERS[name + "-long"]
                self.assertNotEqual(original.fingerprint(), long.fingerprint())
                self.assertIsNone(long.worker)
                self.assertEqual(original.kernel.module, long.kernel.module)
                for field in ("parameters", "rejected", "baseline"):
                    self.assertEqual(
                        [row[field] for row in candidates(original.kernel, None)],
                        [row[field] for row in candidates(long.kernel, None)],
                    )
                self.assertTrue(all(w["position"] + w["rows"] <= 32768 for w in original.workloads))
                self.assertEqual([w["position"] + w["rows"] for w in long.workloads], ENDS)
                self.assertTrue(all(w["cards"] == 2 and w["weight"] == 1 for w in long.workloads))
                with self.assertRaises(ValueError):
                    workloads_for(long.kernel.name, [1, 1, 1])

    def test_attention_arguments_and_reference(self):
        with TemporaryDirectory() as tmp:
            root = Path(tmp)
            tests = root / "core/tests"
            tests.mkdir(parents=True)
            (tests / "attn_test.cpp").write_text("  ze::Library lib(rt);\nCase{1000, true, 2, 16u}")
            for model, heads in (("qwen4", 16), ("flash-next", 24)):
                a = ADAPTERS[model + "-attention-long"]
                args = a.arguments({"sg": 8}, 9)
                self.assertEqual(list(map(int, args)), [8, 9, *(v for end in ENDS for v in (end - 256, 256, 256, 2))])
                a.configure(root, "20.1.0", False)
                self.assertIn(f"Case{{1048576u - n, false, 2, {heads}u}}", (tests / "profile_check.cpp").read_text())
                lines = [f"p_attn_xmx, {h} query heads, rows 0-40: max error 0 ok" for h in [8, 8, 16] + [12] * 9]
                final = f"p_attn_xmx, {heads // 2} query heads, rows 1048535-1048575: max error 0 ok"
                self.assertEqual(a.verdict(0, "\n".join([*lines, final, "PASS"])), "PASS")
                self.assertEqual(a.verdict(0, "\n".join([*lines, lines[0], "PASS"])), "DEVICE_FAILURE")

    def test_index_check_and_timing_use_distinct_shapes(self):
        with TemporaryDirectory() as tmp:
            root = Path(tmp)
            tests = root / "core/tests"
            tests.mkdir(parents=True)
            for model in ("qwen4", "flash-next"):
                for suffix in ("", "-tiles"):
                    a = ADAPTERS[model + "-index-score" + suffix + "-long"]
                    a.configure(root, "20.1.0", False)
                    check = (tests / "profile_check.cpp").read_text()
                    timing = a.source(root)
                    self.assertIn("{1,1048575,2}", check)
                    self.assertNotIn("{1,1048575,2}", timing)
                    for end in ENDS:
                        self.assertIn(f"{{64,{end - 64},2}}", timing)
                    if suffix:
                        self.assertIn("#define PROFILE_TILES", timing)
                        self.assertEqual(a.arguments({"tile": 0}, 3), ["3", "128", "16", "64"])
                        self.assertFalse(a.comparison_supported({"tile": 1}))
