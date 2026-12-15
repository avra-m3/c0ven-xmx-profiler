import csv
import io
import unittest
from contextlib import redirect_stdout
from pathlib import Path
from tempfile import TemporaryDirectory
from unittest.mock import patch

from profiler import report as exports
from profiler import timing
from profiler.ranking import by_shape, confirmations, nominate, rank
from profiler.timing import _parse


def report(name, times):
    samples = [
        {"case": case, "arm": arm, "round": r, "gpu_ns": pair[arm], "submit_ns": 10}
        for case, pair in enumerate(times)
        for r in range(4)
        for arm in (0, 1, 1, 0)
    ]
    return {
        "id": name,
        "parameters": {},
        "proof": {"status": "PASS", "control": False},
        "isa": {
            "grf_count": 128,
            "slm_size": 0,
            "private_size": None,
            "spill_size": 0,
            "dpas_sites": 1,
            "required_work_group_size": [16, 1, 1],
        },
        "samples": samples,
        "device": {"ip": "20.1.0"},
    }


class Ranking(unittest.TestCase):
    def setUp(self):
        self.base = report("base", [(100, 100), (200, 200)])
        self.good = report("fast", [(100, 90), (200, 150)])
        self.weights = [{"weight": 3}, {"weight": 1}]

    def test_weighted_total_and_independent_repeat(self):
        result = rank([self.base, self.good], self.weights)
        self.assertAlmostEqual(result[0]["speedup"], 500 / 420)
        self.assertEqual(result[0]["cases"][0]["rank"], 1)
        self.assertEqual(result[0]["cases"][1]["samples_per_arm"], 8)
        self.assertIsNone(nominate(result, []))
        self.assertEqual(nominate(result, rank([self.base, self.good], self.weights)), "fast")
        uncertain = rank([self.base, report("fast", [(100, 99.5), (200, 200)])], self.weights)
        self.assertIsNone(nominate(result, uncertain))

    def test_shape_winner_is_not_a_global_nominee(self):
        short = report("short", [(100, 80), (200, 230)])
        long = report("long", [(100, 120), (200, 150)])
        shapes = [{"rows": 63, "bucket": 64, "weight": 1}, {"rows": 64, "bucket": 64, "weight": 2}]
        first = rank([self.base, short, long], shapes)
        self.assertEqual(confirmations(first, "base", 1), ["short", "long"])
        self.assertIsNone(nominate(first, first))
        self.assertEqual([r["winner"] for r in by_shape(first, first, "base", shapes)], ["short", "long"])
        repeat = rank([self.base, short, report("long", [(100, 120), (200, 199)])], shapes)
        winners = by_shape(first, repeat, "base", shapes)
        self.assertEqual(winners[0]["shape"], {"rows": 63, "bucket": 64})
        self.assertEqual([r["winner"] for r in winners], ["short", None])
        self.assertIsNone(winners[1]["parameters"])

    def test_unconfirmed_shape_retains_production(self):
        rows = rank([self.base, self.good], self.weights)
        self.assertEqual(confirmations(rows, "base", 1), ["fast"])
        self.assertFalse(any(r["winner"] for r in by_shape(rows, [], "base", self.weights)))
        for sample in self.good["samples"]:
            if sample["case"] == 0 and sample["round"] < 2:
                sample["gpu_ns"] *= 1.5
        repeat = rank([self.base, self.good], self.weights)
        self.assertEqual([r["winner"] for r in by_shape(rows, repeat, "base", self.weights)], [None, "fast"])

    def test_csv_includes_each_pair(self):
        with TemporaryDirectory() as tmp:
            root = Path(tmp)
            rows = rank([self.base, self.good], self.weights)
            timing._write(root / "ranking.json", {"workloads": self.weights, "rows": rows})
            exports.export(root)
            with (root / "ranking.csv").open(newline="") as f:
                records = list(csv.DictReader(f))
            self.assertEqual(len(records), 4)
            self.assertEqual(records[0]["id"], "fast")
            self.assertEqual(records[0]["private_size"], "")
            self.assertEqual(records[0]["spill_size"], "0")

    def test_regression_disqualifies_aggregate_gain(self):
        result = rank([self.base, report("bad", [(100, 110), (200, 100)])], self.weights)
        self.assertGreater(result[0]["speedup"], 1)
        self.assertTrue(result[0]["cases"][0]["regression"])
        self.assertFalse(result[0]["promising"])

    def test_unstable_samples(self):
        for s in self.good["samples"]:
            if s["round"] < 2:
                s["gpu_ns"] *= 1.5
        rows = rank([self.base, self.good], self.weights)
        self.assertTrue(next(r for r in rows if r["id"] == "fast")["cases"][0]["unstable"])

    def test_reject_control_failure_and_different_device(self):
        for status in ("NUMERICAL_FAILURE", "SKIPPED", "TIMEOUT", "BUILD_FAILURE", "DEVICE_FAILURE"):
            self.good["proof"]["status"] = status
            with self.assertRaises(ValueError):
                rank([self.base, self.good], self.weights)
        self.good["proof"] = {"status": "PASS", "control": True}
        with self.assertRaises(ValueError):
            rank([self.base, self.good], self.weights)
        self.good["proof"]["control"] = False
        self.good["device"]["ip"] = "different"
        with self.assertRaises(ValueError):
            rank([self.base, self.good], self.weights)


class Samples(unittest.TestCase):
    def test_exact_count_and_order(self):
        proof = {"ip": "20.1.0", "device_id": 1}
        data = "DEVICE 20.1.0 1 42 1000\n" + "".join(
            f"SAMPLE 0 {r} {a} 100.0 10.0\n" for r in range(3) for a in (0, 1, 1, 0)
        )
        device, samples = _parse(data, proof, 1, 3)
        self.assertEqual(device["driver"], "42")
        self.assertEqual(len(samples), 12)
        for bad in (
            data[:-26],
            data.replace("20.1", "20.2"),
            data.replace("100.0", "nan"),
            data.replace("0 0 0", "0 0 1", 1),
        ):
            with self.assertRaises(ValueError):
                _parse(bad, proof, 1, 3)


class Resumption(unittest.TestCase):
    def test_resume_reruns_baseline_and_requires_matching_input(self):
        tmp = TemporaryDirectory()
        self.addCleanup(tmp.cleanup)
        root = Path(tmp.name)
        self.enterContext(redirect_stdout(io.StringIO()))
        exe = root / "example"
        exe.write_text("fake")
        manifest = {"kernel": "flash-next-attention"}
        base = {"id": "production", "baseline": True, "isa": {}, "parameters": {"sg": 16}}
        other = {**base, "id": "other", "baseline": False}
        proof = {"ip": "20.1.0", "device_id": 1, "status": "PASS", "control": False}
        self.enterContext(patch.object(timing, "_baseline", return_value=(manifest, base, root)))
        self.enterContext(patch.object(timing, "_inputs", return_value={}))
        self.enterContext(patch.object(timing, "verified", return_value=(root, proof)))
        self.enterContext(patch.object(timing, "screened", return_value=[(manifest, base), (manifest, other)]))
        timing._write(
            root / "timing.json", {"exe": str(exe), "inputs": timing._digest({}), "sha256": timing._hash(exe)}
        )

        def run(launcher, args, timeout, log):
            data = "DEVICE 20.1.0 1 42 1000\n" + "".join(
                f"SAMPLE {case} {r} {arm} 100 5\n"
                for case in range(len(timing.ADAPTERS[manifest["kernel"]].workloads))
                for r in range(3)
                for arm in (0, 1, 1, 0)
            )
            log.write_text(data)
            return 0, data

        launch = self.enterContext(patch.object(timing, "execute", side_effect=run))
        timing.measure(root, exe, 30, 3, "test")
        timing.measure(root, exe, 30, 3, "test", resume=True)
        self.assertEqual(launch.call_count, 3)
        with self.assertRaisesRegex(ValueError, "inputs changed"):
            timing.measure(root, exe, 30, 4, "test", resume=True)
        with self.assertRaisesRegex(ValueError, "inputs changed"):
            timing.measure(
                root, exe, 30, 3, "test", resume=True, weights=[2] * len(timing.ADAPTERS[manifest["kernel"]].workloads)
            )
