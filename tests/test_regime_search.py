import json
import unittest
from argparse import Namespace
from itertools import product
from pathlib import Path
from tempfile import TemporaryDirectory
from typing import ClassVar
from unittest.mock import patch

import benchmark
from profiler.adapter import Work
from profiler.regime_search import crossovers, diagnostics, explore
from profiler.regimes import HardwareEnvelope
from profiler.registry import ADAPTERS
from profiler.spec import candidates


def case(speedup, unstable=False):
    return {
        "speedup": speedup,
        "noise": 0.03,
        "paired_range": [speedup - 0.005, speedup + 0.005],
        "relative_mad": [0.001, 0.002],
        "submit_ns": [120, 130],
        "candidate_ns": 50,
        "regression": speedup < 0.97,
        "unstable": unstable,
    }


class Adaptive(unittest.TestCase):
    workloads: ClassVar = [{"regime": "small"}, {"regime": "large"}]
    plan: ClassVar = [{"id": f"{x}{y}", "parameters": {"x": x, "y": y}} for x, y in product(range(4), range(4))]

    def test_budget_and_specialists(self):
        observed = []

        def measure(batch, selected):
            self.assertEqual(batch, len(observed))
            observed.append(selected)
            return [
                {
                    **r,
                    "cases": [
                        case(s) for s in {"00": (1, 1), "33": (1.8, 0.6), "03": (0.7, 1.8)}.get(r["id"], (0.8, 0.8))
                    ],
                }
                for r in self.plan
                if r["id"] in selected | {"00"}
            ]

        rows, log = explore(self.plan, "00", self.workloads, 6, measure, batch_size=2)
        self.assertEqual(sum(map(len, observed)), 6)
        self.assertEqual(len(set.union(*observed)), 6)
        self.assertEqual(len(rows), 7)
        self.assertEqual(rows[0]["id"], "00")
        self.assertFalse(log["exhaustive"])
        steps = [details for batch in log["batches"] for details in batch["selected"].values()]
        self.assertIn({"strategy": "neighbour", "leader": "33", "group": ["small"]}, steps)
        self.assertIn({"strategy": "neighbour", "leader": "03", "group": ["large"]}, steps)

    def test_reject_incomplete(self):
        with self.assertRaisesRegex(ValueError, "incomplete"):
            explore(self.plan, "00", self.workloads, 3, lambda *_: [])

    def test_baseline_only(self):
        baseline = {**self.plan[0], "cases": [case(1), case(1)]}
        rows, log = explore(self.plan[:1], "00", self.workloads, 3, lambda _, ids: [baseline] if not ids else [])
        self.assertEqual(rows, [baseline])
        self.assertTrue(log["exhaustive"])


class Evidence(unittest.TestCase):
    def test_crossovers_are_brackets(self):
        workloads = [
            {"m": m, "n": n, "residency": r} for m, n, r in [(128, 16, "hot"), (32, 16, "hot"), (64, 16, "cold")]
        ]
        rows = [{"id": "c", "cases": [case(0.8), case(1.2), case(1.1)]}]
        got = crossovers(rows, workloads, "p", ("m", "n"))
        self.assertEqual(len(got), 1)
        self.assertEqual(got[0]["axis"], "m")
        self.assertEqual(got[0]["fixed"], {"n": 16})
        self.assertEqual(got[0]["bounds"], [32, 128])
        self.assertEqual(got[0]["preferred"], ["c", "p"])
        rows[0]["cases"][0]["unstable"] = True
        self.assertEqual(crossovers(rows, workloads, "p", ("m", "n")), [])

    def test_diagnostics_tag_sources(self):
        data = diagnostics(
            [{"id": "p", "resources": {"spill_size": 0, "unknown": None}, "cases": [case(1)]}],
            [{}],
            lambda _: Work("f16", 300, 100),
        )[0]
        self.assertEqual(data["measured"]["gpu_ns"], 50)
        self.assertEqual(data["static"], {"spill_size": 0})
        self.assertEqual(data["estimated"]["useful_gflops"], 6)
        self.assertIn("dram_bytes", data["unavailable"])


class Integration(unittest.TestCase):
    def test_adaptive_rounds_and_holdout_use_distinct_batches(self):
        # Use the real ranker and CLI orchestration with deterministic synthetic timestamps.
        adapter = ADAPTERS["gemm-f16"]
        plan = [r for r in candidates(adapter.kernel) if not r["rejected"]][:6]
        self.assertGreaterEqual(len(plan), 4)
        baseline = plan[0]
        manifest = {"kernel": adapter.kernel.name, "plan": plan}
        gpu = {"test": 1}
        caps = HardwareEnvelope(8 << 20, 32)
        suites = adapter.regimes.generate(caps)
        spec = {"hardware": {"l2_bytes": caps.l2_bytes, "parallel_groups": caps.parallel_groups}, "suites": suites}
        evidence = {}

        def timed(run, launcher, timeout, rounds, name, selected, resume, *, phase):
            self.assertNotIn(name, evidence)
            evidence[name] = (phase, selected)
            (run / "trials" / name).mkdir(parents=True)
            rows = []
            for r in plan:
                if r != baseline and r["id"] not in selected:
                    continue
                samples = [
                    {
                        "case": i,
                        "arm": arm,
                        "gpu_ns": 100
                        if r == baseline or arm == 0
                        else 75
                        if w["regime"] == "token-sweep-small"
                        else 125,
                        "submit_ns": 300,
                    }
                    for i, w in enumerate(suites[phase])
                    for _ in range(rounds)
                    for arm in (0, 1, 1, 0)
                ]
                resources = dict.fromkeys(
                    (
                        "grf_count",
                        "slm_size",
                        "private_size",
                        "spill_size",
                        "dpas_sites",
                        "required_work_group_size",
                    ),
                    1,
                )
                rows.append(
                    {
                        **r,
                        "samples": samples,
                        "device": gpu,
                        "proof": {"status": "PASS", "control": False},
                        "isa": {**resources, "through_eot_sha256": r["id"]},
                    }
                )
            return rows

        args = Namespace(
            launcher=Path("/launcher"),
            timeout=90,
            rounds=3,
            resume=False,
            trial="sample",
            budget=3,
            confirm=1,
            calibrated_diagnostics=False,
        )
        with (
            TemporaryDirectory() as tmp,
            patch("benchmark.measured_scope", return_value={"gpu": gpu}),
            patch("benchmark.timing.measure", side_effect=timed),
            patch("profiler.adaptive.screened", return_value=[(manifest, row) for row in plan]),
            patch("profiler.adaptive.verified") as proof_check,
        ):
            run = Path(tmp)
            benchmark._regime_trial(args, run, manifest, baseline, spec)
            self.assertEqual(proof_check.call_count, len(plan))
            folder = run / "trials/sample"
            ranked = json.loads((folder / "ranking.json").read_text())
            log = json.loads((folder / "adaptive.json").read_text())
            result = json.loads((folder / "decision.json").read_text())
            self.assertEqual(len(ranked["rows"]), args.budget + 1)
            self.assertFalse(log["exhaustive"])
            self.assertEqual(evidence["sample_holdout"][0], "holdout")
            self.assertEqual(evidence["sample_holdout"][1], set(result["repeated"]))
            winning = [r for r in result["regimes"] if r["winner"]]
            self.assertEqual([(r["regime"], r["residency"]) for r in winning], [("token-sweep-small", "hot")])
            winner = winning[0]["winner"]
            self.assertEqual(result["repeated"], [winner])
            self.assertEqual(winning[0]["shortlisted"], [winner])
            self.assertEqual(result["confirm_limit"], 1)
            cross = json.loads((folder / "crossovers.json").read_text())
            self.assertEqual(cross["scope"], result["scope"])
            for phase in ("exploration", "holdout"):
                brackets = [r for r in cross["phases"][phase] if r["candidate"] == winner]
                sweep = [w for w in suites[phase] if w["series"] == "token-sweep"]
                self.assertEqual(len(brackets), 1)
                self.assertEqual(brackets[0]["bounds"], [w["tokens"] for w in sweep[:2]])
                self.assertEqual(brackets[0]["preferred"], [winner, baseline["id"]])
            self.assertTrue((folder / "diagnostics.json").is_file())
