import json
import unittest
from pathlib import Path
from tempfile import TemporaryDirectory
from unittest.mock import patch

from profiler import comparison


class Comparison(unittest.TestCase):
    def setUp(self):
        tmp = TemporaryDirectory()
        self.addCleanup(tmp.cleanup)
        self.run = Path(tmp.name)
        self.manifest = {"revision": "a" * 40}
        self.base = {"id": "production", "baseline": True, "parameters": {"x": 1}}
        self.other = {"id": "other", "baseline": False, "parameters": {"x": 2}}
        self.rows = [(self.manifest, self.base), (self.manifest, self.other)]
        self.enterContext(patch.object(comparison, "screened", return_value=self.rows))
        self.folder = self.run / "trials/test"
        self.folder.mkdir(parents=True)
        (self.run / "manifest.json").write_text(json.dumps(self.manifest))
        self.decision = {
            "scope": {"gpu": {"device_id": 1}},
            "production": "production",
            "repeated": ["other"],
            "nominee": None,
        }
        self.rank = self.enterContext(patch.object(comparison, "_trial"))
        self.rank.return_value = (
            [{**r, "promising": False} for _, r in self.rows],
            {"workloads": [], "scope": self.decision["scope"]},
        )

    def choose(self, exploratory=False):
        (self.folder / "decision.json").write_text(json.dumps(self.decision))
        return comparison._selection(self.run, "test", exploratory)

    def test_inconclusive_requires_explicit_opt_in(self):
        with self.assertRaisesRegex(ValueError, "retain production"):
            self.choose()
        _, base, candidate, evidence = self.choose(True)
        self.assertTrue(evidence["exploratory"])
        self.assertIsNone(evidence["nominee"])
        self.assertEqual(base, self.base)
        self.assertEqual(candidate, self.other)

    def test_cannot_elevate_unconfirmed_result(self):
        self.decision["nominee"] = "other"
        with self.assertRaisesRegex(ValueError, "inconsistent"):
            self.choose(True)
        self.decision["repeated"] = []
        with self.assertRaisesRegex(ValueError, "independent"):
            self.choose(True)

    def test_cannot_relabel_gpu(self):
        self.decision["scope"] = {"gpu": {"device_id": 2}}
        with self.assertRaisesRegex(ValueError, "inconsistent"):
            self.choose(True)

    def test_confirmed_result(self):
        self.rank.return_value[0][1]["promising"] = True
        self.decision["nominee"] = "other"
        _, _, _, evidence = self.choose()
        self.assertEqual(evidence["nominee"], "other")
        self.assertFalse(evidence["exploratory"])

    def test_no_output_in_production_tree(self):
        with self.assertRaisesRegex(ValueError, "outside"):
            comparison.prepare(self.run, self.run, self.run / "nested", "test")
        self.assertFalse((self.run / "nested").exists())

    def test_prepare_refuses_harness_only_launch(self):
        out = self.run / "comparison"
        snapshot = self.enterContext(patch.object(comparison.compiler, "snapshot"))
        manifest = {**self.manifest, "kernel": "gemm-bf16-tiles"}
        tiled = {**self.other, "parameters": {"tile": 4, "unroll": 2}}
        with (
            patch.object(comparison, "_selection", return_value=(manifest, self.base, tiled, {})),
            self.assertRaisesRegex(ValueError, "requires a host launch change"),
        ):
            comparison.prepare(self.run, self.run / "engine", out, "test")
        snapshot.assert_not_called()
        self.assertFalse(out.exists())

    def test_build_refuses_previously_staged_harness_only_launch(self):
        spec = {
            "revision": self.manifest["revision"],
            "device": "bmg-g21",
            "kernel": "gemm-bf16-tiles",
            "B": {**self.other, "parameters": {"tile": 4, "unroll": 2}},
        }
        (self.run / "comparison.json").write_text(json.dumps(spec))
        with self.assertRaisesRegex(ValueError, "requires a host launch change"):
            comparison.build(self.run, 1)
        self.assertFalse((self.run / "build-B").exists())

    def test_model_comparison_keeps_supported_launches(self):
        supported = {
            "gemm-bf16-tiles": {"tile": 0, "unroll": 2},
            "gemm-bf16": {"unroll": 2},
            "qwen4-attention": {"sg": 8, "k": 2, "v": 4},
        }
        for name, params in supported.items():
            with self.subTest(name=name):
                comparison._check_launch(name, params)
