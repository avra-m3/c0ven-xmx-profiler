import json
import unittest
from pathlib import Path
from tempfile import TemporaryDirectory
from unittest.mock import patch

from test_timing import report

import benchmark
from profiler import ranking, regimes, timing
from profiler.registry import ADAPTERS


class Suites(unittest.TestCase):
    def test_dense_generation_separates_correctness_exploration_and_holdout(self):
        for adapter in ADAPTERS.values():
            if not adapter.regimes:
                continue
            for l2, groups in [(1, 8), (1, 16), (16, 128), (64, 512)]:
                hw = regimes.HardwareEnvelope(l2 << 20, groups)
                suites = timing._suites(adapter.kernel.name, hw)
                self.assertEqual(suites, adapter.regimes.generate(hw))
                for phase in ("exploration", "holdout"):
                    hot = {r["regime"] for r in suites[phase] if r["residency"] == "hot"}
                    self.assertTrue({"small-grid", "many-tiles", "partial-tiles"} <= hot)
                    self.assertTrue({"token-sweep-small", "token-sweep-medium", "token-sweep-large"} <= hot)
                    contexts = [r for r in suites[phase] if r["residency"] == "producer-consumer"]
                    omitted = [
                        r
                        for r in suites["coverage_gaps"]
                        if r["residency"] == "producer-consumer" and r["phase"] == phase
                    ]
                    self.assertEqual(len(contexts) + len(omitted), len(hot) - 3)
                    self.assertGreater(len(contexts), 0)
                    for row in suites[phase]:
                        self.assertGreater(row["reference_groups"], 0)
                        self.assertEqual(row["k"] % 32, 0)
                        self.assertLessEqual(row["working_set_bytes"], 256 << 20)
                        slots = row["ring_slots"]
                        if row["residency"] == "hot":
                            self.assertEqual(slots, 1)
                        elif row["residency"] == "producer-consumer":
                            self.assertEqual(slots, 1)
                            self.assertGreater(row["working_set_bytes"], 2 * row["weight_bytes"])
                        else:
                            self.assert_odd(slots)
                            rotating = row["working_set_bytes"]
                            if row["residency"] == "shared-operand":
                                rotating -= row["weight_bytes"]
                            self.assertGreater(rotating, 2 * hw.l2_bytes)
                source = adapter.regimes.source(suites)
                self.assertIn("#define EXPLORE_CASES", source)
                self.assertIn("#define HOLDOUT_CASES", source)
                self.assertIn('if (phase != "exploration" && phase != "holdout")', source)

    def assert_odd(self, n):
        self.assertEqual(n % 2, 1)
        self.assertGreaterEqual(n, 3)

    def test_generated_coordinates_track_hardware_not_current_engine(self):
        spec = ADAPTERS["gemm-f16-tiles"].regimes
        first = spec.generate(regimes.HardwareEnvelope(4 << 20, 32))["exploration"]
        second = spec.generate(regimes.HardwareEnvelope(16 << 20, 128))["exploration"]
        self.assertGreater(second[0]["reference_groups"], first[0]["reference_groups"])
        self.assertGreater(second[0]["weight_bytes"], first[0]["weight_bytes"])

    def test_footprint_clipping_cannot_stand_in_for_wide_weights(self):
        suites = timing._suites("gemm-f16-tiles", regimes.HardwareEnvelope(64 << 20, 8))
        (gap,) = (
            row for row in suites["coverage_gaps"] if row["phase"] == "exploration" and row["regime"] == "wide-weights"
        )
        self.assertEqual(gap["target_weight_bytes"], 128 << 20)
        self.assertEqual(gap["actual_weight_bytes"], 8 << 20)
        self.assertFalse(any(row["regime"] == "wide-weights" for row in suites["exploration"]))

    def test_unsupported_or_invalid_is_loud(self):
        with self.assertRaisesRegex(ValueError, "no regime timing adapter"):
            timing._suites("qwen4-attention", regimes.HardwareEnvelope(16 << 20, 128))
        with self.assertRaises(ValueError):
            regimes.HardwareEnvelope(1, 128)
        with self.assertRaises(ValueError):
            regimes.HardwareEnvelope(16 << 20, 32.5)


class Decisions(unittest.TestCase):
    @staticmethod
    def _rank(rows, workloads):
        ranks = ranking.rank(rows, workloads)
        regimes.paired_evidence(ranks, rows, "base")
        return ranks

    def test_specialists_do_not_get_pruned_and_holdout_can_falsify(self):
        work = [{"weight": 1, "regime": r, "residency": "hot"} for r in ("short", "long")]
        first = self._rank(
            [
                report("base", [(100, 100)] * 2),
                report("a", [(100, 75), (100, 150)]),
                report("b", [(100, 140), (100, 80)]),
            ],
            work,
        )
        self.assertEqual(regimes.retain(first, "base", work, 1), ["a", "b"])
        holdout = self._rank(
            [
                report("base", [(100, 100)] * 2),
                report("a", [(100, 140), (100, 150)]),
                report("b", [(100, 140), (100, 85)]),
            ],
            work,
        )
        shortlist = regimes.shortlists(first, "base", work, 1)
        small, large = regimes.decide(first, holdout, "base", work, work, shortlisted=shortlist)
        self.assertIsNone(small["winner"])
        self.assertEqual(small["holdout"][0]["status"], "regression")
        self.assertEqual(large["winner"], "b")

    def test_holdout_cannot_rerank_or_promote_cross_group_candidates(self):
        work = [{"weight": 1, "regime": "small", "residency": r} for r in ("hot", "streaming")]
        first = self._rank(
            [
                report("base", [(100, 100)] * 2),
                report("a", [(140, 100), (80, 100)]),
                report("b", [(110, 100), (150, 100)]),
            ],
            work,
        )
        holdout = self._rank(
            [
                report("base", [(100, 100)] * 2),
                report("a", [(108, 100), (82, 100)]),
                report("b", [(170, 100), (140, 100)]),
            ],
            work,
        )
        shortlisted = regimes.shortlists(first, "base", work, 1)
        self.assertEqual(shortlisted, {("small", "hot"): ["a"], ("small", "streaming"): ["b"]})
        hot, stream = regimes.decide(first, holdout, "base", work, work, shortlisted=shortlisted)
        self.assertEqual(hot["holdout"][0]["id"], "b")
        self.assertEqual(hot["winner"], "a")
        self.assertEqual(stream["winner"], "b")
        holdout = self._rank(
            [
                report("base", [(100, 100)] * 2),
                report("a", [(98, 100), (82, 100)]),
                report("b", [(170, 100), (140, 100)]),
            ],
            work,
        )
        hot, _ = regimes.decide(first, holdout, "base", work, work, shortlisted=shortlisted)
        self.assertIsNone(hot["winner"])

    def test_holdout_respects_first_qualified_candidate_in_exploration_order(self):
        work = [{"weight": 1, "regime": "small", "residency": "hot"}]
        first = self._rank([report("base", [(100, 100)]), report("a", [(140, 100)]), report("b", [(110, 100)])], work)
        shortlisted = regimes.shortlists(first, "base", work, 2)
        holdout = self._rank([report("base", [(100, 100)]), report("a", [(108, 100)]), report("b", [(170, 100)])], work)
        (hot,) = regimes.decide(first, holdout, "base", work, work, shortlisted=shortlisted)
        self.assertEqual(hot["shortlisted"], ["a", "b"])
        self.assertEqual(hot["winner"], "a")

    def test_requires_every_block_to_beat_observed_baseline_drift(self):
        work = [{"weight": 1, "regime": "short", "residency": "hot"}]
        base = report("base", [(100, 100)])
        base["samples"][1]["gpu_ns"] = base["samples"][2]["gpu_ns"] = 92
        alt = report("alt", [(100, 75)])
        alt["samples"][1]["gpu_ns"] = alt["samples"][2]["gpu_ns"] = 95
        ranked = self._rank([base, alt], work)
        self.assertEqual(regimes.retain(ranked, "base", work, 1), [])

    def test_regime_cli_keeps_phase_and_artifact_boundaries(self):
        kernel = "gemm-f16-tiles"
        gpu = {"ip": "20.1.0", "device_id": 1, "driver": 1}
        workload = {
            "weight": 1,
            "residency": "hot",
            "regime": "small",
            "series": "small",
            "rows": 32,
            "k": 32,
            "band": 0,
            "mode": 0,
            "half": 0,
            "ring_slots": 1,
        }
        suites = {
            "exploration": [{**workload, "tokens": 8}],
            "holdout": [{**workload, "tokens": 16}],
            "coverage_gaps": [],
        }
        baseline = {"id": "base"}
        with TemporaryDirectory() as temp:
            root = Path(temp)
            manifest = {"kernel": kernel, "device": "bmg-g21", "revision": "a", "plan": []}
            (root / "timing.json").write_text(json.dumps({"hardware": {}, "suites": suites}))
            seen = []

            def measure(run, launcher, timeout, rounds, trial, selected, resume, *, phase):
                seen.append((phase, selected))
                (run / "trials" / trial).mkdir(parents=True)
                reports = [report("base", [(100, 100)]), report("alt", [(100, 75)])]
                for item in reports:
                    item["isa"]["through_eot_sha256"] = item["id"]
                    item["device"] = gpu
                return reports

            with (
                patch("benchmark.timing._baseline", return_value=(manifest, baseline, root)),
                patch("benchmark.timing.measure", side_effect=measure),
                patch("sys.argv", ["benchmark.py", "measure", temp, "--launcher", "launcher"]),
            ):
                self.assertEqual(benchmark._main(), 0)
            self.assertEqual(seen, [("exploration", None), ("holdout", {"alt"})])
            first = root / "trials/search"
            last = root / "trials/search_holdout"
            data = json.loads((first / "decision.json").read_text())
            self.assertEqual(data["regimes"][0]["winner"], "alt")
            self.assertEqual(data["regimes"][0]["shortlisted"], ["alt"])
            self.assertEqual(data["confirm_limit"], 3)
            self.assertNotIn("nominee", data)
            self.assertNotIn("aggregate_rank", (last / "ranking.csv").read_text())
            self.assertEqual(json.loads((last / "ranking.json").read_text())["workloads"], suites["holdout"])
