import copy
import json
import subprocess
import sys
import tempfile
import unittest
from pathlib import Path

from profiler import regimes, transfer

_DIGESTS = {"A": "a" * 64, "B": "b" * 64, "C": "c" * 64}
_SCOPE = {
    "architecture": "xe2",
    "chip": "bmg-g21",
    "kernel": "gemm-f16",
    "revision": "fixture",
    "gpu": {"driver": "test", "ip": "20.1.0", "device_id": 42},
}


def _shape(tokens: int, residency: str = "streaming", **fields: int) -> dict:
    return {
        "tokens": tokens,
        "rows": 512,
        "k": 256,
        "regime": "wide",
        "residency": residency,
        "ring_slots": 3,
        **fields,
    }


def _phase(n: int, ns: int) -> dict:
    case = {
        "baseline_ns": 100,
        "candidate_ns": ns,
        "speedup": 100 / ns,
        "paired_range": [1.2, 1.4],
        "noise": 0.01,
        "unstable": False,
        "regression": False,
    }
    return {
        "phase": "exploration" if n == 10 else "holdout",
        "scope": copy.deepcopy(_SCOPE),
        "workloads": [{**_shape(n), "weight": 1, "working_set_bytes": 10000}],
        "rows": [
            {"id": "A", "parameters": {"tile": 0}, "cases": [case]},
            {"id": "B", "parameters": {"tile": 1}, "cases": [case]},
        ],
    }


def _export(ns: int = 80, winner: str | None = "B", holdout: int = 100) -> dict:
    return transfer.build_model(
        _SCOPE,
        "A",
        ("tokens",),
        {"exploration": _phase(10, 75), "holdout": _phase(holdout, ns)},
        [
            {
                "regime": "wide",
                "residency": "streaming",
                "winner": winner,
                "parameters": {"tile": 1} if winner else None,
                "status": "confirmed" if winner else "inconclusive",
            },
        ],
        _DIGESTS,
    )


def _observations(**arms):
    return {sid: {"instructions": _DIGESTS[sid], "gpu_ns": ns} for sid, ns in arms.items()}


def _trace(*rows: dict) -> dict:
    return {"schema": 1, "scope": copy.deepcopy(_SCOPE), "workloads": list(rows)}


class TransferTest(unittest.TestCase):
    def test_bounds_and_context(self):
        model = _export()
        report = transfer.recommend(
            model,
            _trace(
                {"shape": _shape(10)},
                {"shape": _shape(60)},
                {"shape": _shape(101)},
                {"shape": _shape(60, "hot")},
                {"shape": _shape(60, ring_slots=7)},
                {"shape": {**_shape(60), "rows": 1024}},
            ),
        )
        rows = report["workloads"]
        self.assertEqual([r["kind"] for r in rows], ["measured", "estimated"] + ["outside_support"] * 4)
        self.assertEqual([r["schedule"] for r in rows], ["B", "B", "A", "A", "A", "A"])
        self.assertEqual(rows[0]["baseline_ns"], 100)
        self.assertNotIn("candidate_ns", rows[1])
        self.assertEqual(rows[1]["estimated_speedup"], 1.25)

    def test_no_winner_keeps_production(self):
        model = _export(winner=None)
        row = transfer.recommend(model, _trace({"shape": _shape(90)}))["workloads"][0]
        self.assertEqual(row["kind"], "no_confirmed_win")
        self.assertEqual(row["schedule"], "A")

    def test_refuse_unsafe_evidence(self):
        with self.assertRaisesRegex(ValueError, "stable paired"):
            _export(ns=100)
        with self.assertRaisesRegex(ValueError, "overlap"):
            _export(holdout=10)
        model = _export()
        trace = _trace({"shape": _shape(90)})
        trace["scope"]["gpu"]["driver"] = "not the measured driver"
        with self.assertRaisesRegex(ValueError, "scope"):
            transfer.recommend(model, trace)

    def test_independent_trace_metrics_keep_denominators(self):
        model = _export()
        trace = _trace(
            {"shape": _shape(10), "observations": _observations(A=[100] * 6, B=[75] * 6)},
            {"shape": _shape(20), "observations": _observations(A=[100] * 6, B=[60] * 6, C=[40] * 6)},
            {"shape": _shape(30), "observations": _observations(A=[100] * 6, B=[75] * 6)},
            {"shape": _shape(40), "observations": _observations(A=[100] * 6, C=[75] * 6)},
            {"shape": _shape(101), "observations": _observations(A=[90] * 6, B=[110] * 6)},
            {"shape": _shape(102)},
        )
        before = copy.deepcopy(model)
        result = transfer.validate(model, trace)
        self.assertEqual(before, model)
        self.assertEqual(
            [r["score"] for r in result["workloads"]],
            ["used_by_model", "scored", "scored", "missing_observations", "scored", "missing_observations"],
        )
        stats = result["summary"]
        self.assertEqual(stats["unseen"], 5)
        self.assertEqual(stats["covered_unseen"], 3)
        self.assertEqual(
            stats["unseen_estimates"],
            {
                "scored": 2,
                "hit_rate": 0.5,
                "median_regret": 0.25,
                "worst_regret": 0.5,
            },
        )
        self.assertEqual(stats["unseen_policy"]["scored"], 3)
        self.assertAlmostEqual(stats["unseen_policy"]["hit_rate"], 2 / 3)

    def test_only_missing_cases_yield_null(self):
        trace = _trace({"shape": _shape(70), "observations": _observations(A=[100] * 6)})
        stats = transfer.validate(_export(), trace)["summary"]["unseen_estimates"]
        self.assertEqual(stats, {"scored": 0, "hit_rate": None, "median_regret": None, "worst_regret": None})

    def test_reject_malformed_and_duplicate_trace_samples(self):
        with self.assertRaisesRegex(ValueError, "unique"):
            transfer.recommend(_export(), _trace({"shape": _shape(20)}, {"shape": {**_shape(20), "regime": "other"}}))
        for samples in ([1] * 5, [0] * 6, [float("nan")] * 6, [True] * 6):
            with self.assertRaises(ValueError):
                transfer.validate(_export(), _trace({"shape": _shape(30), "observations": _observations(A=samples)}))

    def test_trace_does_not_need_a_regime_label(self):
        shape = _shape(60)
        del shape["regime"]
        row = transfer.recommend(_export(), _trace({"shape": shape}))["workloads"][0]
        self.assertEqual(row["kind"], "estimated")

    def test_reject_wrong_instruction_stream(self):
        evidence = _observations(A=[100] * 6, B=[50] * 6)
        evidence["B"]["instructions"] = _DIGESTS["C"]
        with self.assertRaisesRegex(ValueError, "instruction digest"):
            transfer.validate(_export(), _trace({"shape": _shape(60), "observations": evidence}))

    def test_export_from_completed_regime_artifacts(self):
        script = Path(__file__).resolve().parents[1] / "transfer.py"
        a, b = _phase(10, 75), _phase(100, 80)
        hw = {"l2_bytes": 4194304, "parallel_groups": 64}
        suites = {p["phase"]: p["workloads"] for p in (a, b)}
        decision = {
            "hardware": hw,
            "scope": _SCOPE,
            "suite": "regimes",
            "production": "A",
            "repeated": ["B"],
            "coverage": {"instructions": _DIGESTS},
            "regimes": regimes.decide(a["rows"], b["rows"], "A", a["workloads"], b["workloads"]),
        }
        with tempfile.TemporaryDirectory() as name:
            run = Path(name)
            first = run / "trials" / "search"
            second = first.with_name("search_holdout")
            first.mkdir(parents=True)
            second.mkdir()
            (run / "timing.json").write_text(json.dumps({"hardware": hw, "suites": suites}))
            (first / "decision.json").write_text(json.dumps(decision))
            (first / "ranking.json").write_text(json.dumps(a))
            (second / "ranking.json").write_text(json.dumps(b))
            out = run / "model.json"
            cmd = (sys.executable, str(script), "export", str(first), "--out", str(out))
            subprocess.run(cmd, check=True, capture_output=True)
            model = json.loads(out.read_text())
            self.assertEqual(model["axes"], ["k", "rows", "tokens"])
            row = transfer.recommend(model, _trace({"shape": _shape(80)}))["workloads"][0]
            self.assertEqual(row["kind"], "estimated")
            self.assertEqual(row["schedule"], "B")
            decision["regimes"][0]["winner"] = "A"
            (first / "decision.json").write_text(json.dumps(decision))
            result = subprocess.run((*cmd[:-1], str(run / "rejected.json")), capture_output=True, check=False)
            self.assertEqual(result.returncode, 2)
            self.assertIn(b"regime decision does not match", result.stderr)
            self.assertFalse((run / "rejected.json").exists())

    def test_cli_round_trip_and_no_overwrites(self):
        script = Path(__file__).resolve().parents[1] / "transfer.py"
        with tempfile.TemporaryDirectory() as name:
            model, trace, out = (Path(name) / p for p in ("model.json", "trace.json", "out.json"))
            model.write_text(json.dumps(_export()))
            trace.write_text(json.dumps(_trace({"shape": _shape(80)})))
            cmd = (sys.executable, str(script), "recommend", str(model), str(trace), "--out", str(out))
            subprocess.run(cmd, check=True, capture_output=True)
            self.assertEqual(json.loads(out.read_text())["workloads"][0]["kind"], "estimated")
            self.assertEqual(subprocess.run(cmd, capture_output=True, check=False).returncode, 2)


if __name__ == "__main__":
    unittest.main()
