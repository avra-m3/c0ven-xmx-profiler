import json
import unittest
from pathlib import Path
from tempfile import TemporaryDirectory
from unittest.mock import patch

from profiler import calibration as cal
from profiler.adapter import Work
from profiler.registry import ADAPTERS

_PROOF = {"ip": "20.1.0", "device_id": 1}


def trace(noisy=False):
    lines = ["DEVICE 20.1.0 1 42 1000"]
    for i in range(4):
        for r in range(3):
            for a in (0, 1, 1, 0):
                lines.append(f"SAMPLE {i} {r} {a} {100 + (100 if noisy and a else 0)} 5")
        lines.append(f"WORK {i} {1000 * (i + 1)}")
    return "\n".join([*lines, "PASS"])


class Calibration(unittest.TestCase):
    def test_uses_measured_units_per_ns(self):
        rates = cal._rates(trace(), _PROOF, 3)["rates"]
        self.assertEqual(rates["tf32"]["per_ns"], 30)
        self.assertEqual(rates["copy"]["per_ns"], 40)
        for text in (
            trace(True),
            trace()[:-5],
            trace().replace("WORK 0", "WORK 2"),
            trace().replace("DEVICE 20.1.0 1", "DEVICE 20.1.0 2"),
            trace().replace("SAMPLE 3", "BAD 3"),
        ):
            with self.assertRaises(ValueError):
                cal._rates(text, _PROOF, 3)

    def test_model_is_not_a_clamped_utilization_measurement(self):
        rates = cal._rates(trace(), _PROOF, 3)["rates"]
        a = cal.roofline(Work("f16", 500, 400), 100, rates)
        self.assertEqual(a["model_limit"], "compute")
        self.assertEqual(a["compute_fraction"], 0.5)
        self.assertEqual(a["bandwidth_fraction"], 0.1)
        self.assertEqual(cal.roofline(Work("bf16", 20, 400), 100, rates)["model_limit"], "memory")
        self.assertEqual(cal.roofline(Work("bf16", 20, 400), 1, rates)["model_limit"], "above_reference")
        for ns in (0, -1, float("nan"), float("inf")):
            with self.assertRaises(ValueError):
                cal.roofline(Work("f16", 1, 1), ns, rates)

    def test_every_registered_shape_has_a_work_model(self):
        for name, adapter in ADAPTERS.items():
            for shape in adapter.workloads:
                work = adapter.estimate(shape)
                self.assertIn(work.precision, ("tf32", "bf16", "f16"), name)
                self.assertGreater(work.flops, 0)
                self.assertGreater(work.traffic, 0)
        gate = ADAPTERS["moe-gate-up-q4-k-file"]
        self.assertEqual(gate.estimate(gate.workloads[0]).flops, 4 * 11 * 128 * 256)
        self.assertEqual(ADAPTERS["gemm-bf16"].estimate({"tokens": 2, "rows": 3, "k": 4}), Work("bf16", 48, 64))

    def test_analysis_replays_raw_trace_and_rejects_driver_change(self):
        with TemporaryDirectory() as tmp:
            root = Path(tmp)
            folder = root / "trials/search"
            folder.mkdir(parents=True)
            log = root / "rates.log"
            log.write_text(trace())
            manifest = {"kernel": "gemm-f16"}
            record = {"data": "test"}
            cal._write(root / "rates-build.json", record)
            data = {
                "status": "PASS",
                "manifest": cal._identity(manifest),
                "proof": _PROOF,
                "build": cal._identity(record),
                "log": str(log),
                "hash": cal._hash(log),
                "rounds": 3,
            }
            cal._write(root / "calibration.json", data)
            gpu = cal._rates(trace(), _PROOF, 3)["gpu"]
            context = {"scope": {"gpu": gpu}, "workloads": [ADAPTERS["gemm-f16"].workloads[0]]}
            rows = [{"id": "a", "resources": {}, "cases": [{"candidate_ns": 100, "unstable": False}]}]
            self.enterContext(patch.object(cal.timing, "_baseline", return_value=(manifest, {}, root)))
            self.enterContext(patch.object(cal, "verified", return_value=(root, _PROOF)))
            self.enterContext(patch.object(cal, "screened", return_value=[]))
            self.enterContext(patch.object(cal, "_trial", return_value=(rows, context)))
            cal.analyze(root, "search")
            self.assertEqual(json.loads((folder / "roofline.json").read_text())["rows"][0]["id"], "a")
            gpu["driver"] = "43"
            with self.assertRaisesRegex(ValueError, "driver"):
                cal.analyze(root, "search")
            log.write_text("changed")
            with self.assertRaisesRegex(ValueError, "stale"):
                cal.analyze(root, "search")
