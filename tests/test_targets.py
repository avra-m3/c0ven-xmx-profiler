import json
import unittest
from dataclasses import replace
from pathlib import Path
from tempfile import TemporaryDirectory
from unittest.mock import patch

import benchmark
from profiler import ranking
from profiler.kernels import attention_test, attention_timing
from profiler.kernels.attention import FLASH, QWEN4
from profiler.spec import candidates
from profiler.targets import measured_scope, shortlist, target


class Targets(unittest.TestCase):
    def setUp(self):
        self.chip = "bmg-g21"
        self.manifest = {"device": self.chip, "kernel": QWEN4.name, "revision": "example"}
        self.gpu = {"ip": "20.1.0", "device_id": 1, "driver": "42"}
        self.params = {"sg": 8, "k": 2, "v": 4}

    def test_alias_only_is_inconclusive(self):
        plan = list(candidates(QWEN4, [self.params]))
        coverage = benchmark._coverage(
            {**self.manifest, "plan": plan}, [{**plan[0], "isa": {"through_eot_sha256": "a"}}]
        )
        self.assertEqual(coverage["independent_alternatives"], 0)
        self.assertEqual(coverage["planned_not_timed"], [plan[1]["id"]])

    def test_per_tile_edges(self):
        rows = [
            {"id": str(i), "parameters": {"tile": t, "unroll": u}}
            for i, (t, u) in enumerate(((0, 2), (0, 6), (1, 2), (1, 8)))
        ]
        self.assertEqual(ranking.search_edges(rows, {"1"}), {"1": {"unroll": "high"}})

    def test_scope(self):
        with self.assertRaises(ValueError):
            target(replace(QWEN4, architecture="other"), self.chip)
        with self.assertRaises(ValueError):
            measured_scope(QWEN4, self.manifest, {**self.gpu, "ip": "20.2.0"})
        a = measured_scope(QWEN4, self.manifest, self.gpu)
        b = measured_scope(QWEN4, self.manifest, {**self.gpu, "device_id": 2})
        self.assertNotEqual(a, b)
        self.assertEqual(a["chip"], b["chip"])

    def test_only_same_chip_parameters_can_transfer(self):
        hints = {**target(QWEN4, self.chip), "candidates": [self.params]}
        plan = list(candidates(QWEN4, shortlist(QWEN4, self.chip, hints)))
        self.assertEqual([r["parameters"] for r in plan], [QWEN4.baseline, self.params])
        for change in (
            {"chip": "bmg-g31"},
            {"kernel": FLASH.name},
            {"architecture": "other"},
            {"winner": "unverified"},
            {"candidates": [{**self.params, "sg": 3}]},
            {"candidates": []},
        ):
            with self.subTest(change=change), self.assertRaises(ValueError):
                shortlist(QWEN4, self.chip, {**hints, **change})

    def test_control_and_benchmark_use_selected_model(self):
        with TemporaryDirectory() as tmp:
            root = Path(tmp)
            tests = root / "core/tests"
            tests.mkdir(parents=True)
            (tests / "attn_test.cpp").write_text(
                "  ze::Library lib(rt);\n    const uint32_t pos0 = cs.pos0;\n"
                '    const char *module = cs.heads == 16u ? "qwen4_35b_attn" : "qwen4exp_attn";\n'
                "    // The reference.\n"
            )
            kernel = root / "kernels/models/qwen4/prompt_attn.cl"
            kernel.parent.mkdir(parents=True)
            kernel.write_text("convert_half(ov[m] / lr[m])")
            attention_test.configure(root, "20.1.0", True, QWEN4)
            self.assertIn("convert_half(-ov[m]", kernel.read_text())
            for spec, other in ((QWEN4, FLASH), (FLASH, QWEN4)):
                driver = attention_timing.source(root, spec)
                self.assertIn(f"models/{spec.model}/kernel_sizes.h", driver)
                self.assertIn(f'"{spec.module}"', driver)
                self.assertNotIn(other.module, driver)

    def test_search_edges_only_count_varied_timed_parameters(self):
        rows = [{"id": str(i), "parameters": {"sg": 4, "unroll": i}} for i in (0, 1, 2, 6)]
        self.assertEqual(
            ranking.search_edges(rows, {"0", "1", "2", "6"}), {"2": {"unroll": "low"}, "6": {"unroll": "high"}}
        )
        self.assertEqual(ranking.search_edges(rows[:1], {"0"}), {})

    def test_timing_exports_hints_without_model_evidence(self):
        with TemporaryDirectory() as tmp:
            root = Path(tmp)
            folder = root / "trials/search"
            folder.mkdir(parents=True)
            (root / "trials/search_repeat").mkdir()
            rows = list(candidates(QWEN4, [self.params]))
            reports = []
            for row in rows:
                samples = [
                    {"case": i, "arm": arm, "gpu_ns": 80 if arm and not row["baseline"] else 100, "submit_ns": 1}
                    for i in range(len(attention_timing.WORKLOADS))
                    for _ in range(3)
                    for arm in (0, 1, 1, 0)
                ]
                reports.append(
                    {
                        **row,
                        "device": self.gpu,
                        "proof": {"status": "PASS", "control": False},
                        "samples": samples,
                        "isa": dict.fromkeys(
                            (
                                "grf_count",
                                "slm_size",
                                "private_size",
                                "spill_size",
                                "dpas_sites",
                                "required_work_group_size",
                            )
                        ),
                    }
                )
            self.manifest["plan"] = rows
            for r in reports:
                r["isa"]["through_eot_sha256"] = "same"
            self.enterContext(patch("sys.argv", ["benchmark.py", "measure", tmp, "--launcher", "example"]))
            self.enterContext(patch("benchmark.timing._baseline", return_value=(self.manifest, rows[0], root)))
            (root / "timing.json").write_text("{}")
            self.enterContext(patch("benchmark.timing.measure", return_value=reports))
            self.assertEqual(benchmark._main(), 0)
            result = json.loads((folder / "decision.json").read_text())
            self.assertEqual(result["coverage"]["independent_alternatives"], 1)
            self.assertEqual(result["coverage"]["not_requested"], 126)
            self.assertEqual(set(result["coverage"]["instructions"].values()), {"same"})
            self.assertEqual(result["scope"]["gpu"], self.gpu)
            self.assertEqual(result["nominee"], rows[1]["id"])
            self.assertEqual(result["shapes"][0]["parameters"], self.params)
            self.assertEqual(result["search_edges"], {rows[1]["id"]: {"sg": "low", "k": "low", "v": "high"}})
            hints = json.loads((folder / "chip-hints.json").read_text())
            self.assertEqual(shortlist(QWEN4, self.chip, hints), [self.params])
