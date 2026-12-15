import io
import json
import unittest
from contextlib import redirect_stdout
from dataclasses import replace
from pathlib import Path
from tempfile import TemporaryDirectory
from unittest.mock import patch

from profiler import compiler
from profiler.kernels.flash_next_attention import SPEC
from profiler.offline import run
from profiler.spec import candidates


class Offline(unittest.TestCase):
    def setUp(self):
        tmp = TemporaryDirectory()
        self.addCleanup(tmp.cleanup)
        self.root = Path(tmp.name)
        self.out = self.root / "run"
        self.binary = self.root / "normal.bin"
        self.binary.write_bytes(b"normal")
        self.source = self.root / "checkout"
        self.source.mkdir()
        self.spec = replace(
            SPEC,
            name="other",
            axes={"x": (1, 2, 3)},
            baseline={"x": 1},
            apply=self.apply_schedule,
            constraints=lambda p: [],
            screen=lambda p, info: [],
        )
        self.info = {"through_eot_sha256": "same", "slm_size": 0}
        self.builds = []
        self.enterContext(redirect_stdout(io.StringIO()))
        self.enterContext(patch.object(compiler, "toolchain", return_value={"compiler": "test"}))
        self.enterContext(patch.object(compiler, "snapshot", return_value=("rev", {"Dockerfile": b"1"})))
        self.enterContext(patch.object(compiler, "disassemble", return_value=self.info))
        self.build = self.enterContext(patch.object(compiler, "build", side_effect=self.compile_case))

    def apply_schedule(self, src, p):
        (src / "Dockerfile").write_text(str(p["x"]))

    def compile_case(self, work, kernel, device):
        x = int((work / "src/Dockerfile").read_text())
        self.builds.append(x)
        (work / "build.log").write_text(f"build {x}")
        binary = work / "native.bin"
        binary.write_bytes(b"native")
        return self.info.copy(), [binary]

    def sweep(self, resume=False):
        return run(
            self.spec, list(candidates(self.spec)), self.source, "HEAD", "bmg-g21", self.binary, self.out, resume, 1
        )

    def results(self):
        return [json.loads(line) for line in (self.out / "candidates.jsonl").read_text().splitlines()]

    def test_equal_instructions_still_build_all_and_resume(self):
        self.assertTrue(self.sweep())
        self.assertTrue(self.sweep(resume=True))
        self.assertEqual(self.builds, [1, 2, 3])
        self.assertEqual(len(self.results()), 3)
        second = self.results()[1]
        (self.out / second["id"] / second["directory"] / "native.bin").write_bytes(b"damaged")
        self.assertTrue(self.sweep(resume=True))
        self.assertEqual(self.builds, [1, 2, 3, 2])

    def test_interruption(self):
        def interrupt(*args):
            if self.build.call_count == 2:
                raise KeyboardInterrupt
            return self.compile_case(*args)

        self.build.side_effect = interrupt
        with self.assertRaises(KeyboardInterrupt):
            self.sweep()
        self.build.side_effect = self.compile_case
        self.assertTrue(self.sweep(resume=True))
        self.assertEqual(self.builds.count(1), 1)
        self.assertEqual(self.builds.count(2), 1)
        self.assertEqual(len(self.results()), 3)

    def test_failed_build_retains_reason_and_retries(self):
        self.build.side_effect = ValueError("compiler failed")
        self.assertFalse(self.sweep())
        self.assertEqual(self.results()[0]["rejected"], ["compiler failed"])
        self.build.side_effect = self.compile_case
        self.assertTrue(self.sweep(resume=True))
        self.assertEqual(self.builds, [1, 2, 3])

    def test_failed_baseline_stops_other_builds(self):
        def mismatch(*args):
            info, artifacts = self.compile_case(*args)
            return {**info, "through_eot_sha256": "other"}, artifacts

        self.build.side_effect = mismatch
        self.assertFalse(self.sweep())
        self.assertEqual(self.build.call_count, 1)
        self.assertEqual(self.results()[0]["rejected"], ["baseline mismatch: through_eot_sha256"])

    def test_changed_baseline_source_stops_before_compilation(self):
        self.spec = replace(self.spec, baseline={"x": 2})
        self.assertFalse(self.sweep())
        self.build.assert_not_called()

    def test_changed_manifest_is_refused(self):
        self.assertTrue(self.sweep())
        self.binary.write_bytes(b"different")
        with self.assertRaisesRegex(ValueError, "inputs changed"):
            self.sweep(resume=True)

    def test_checkout_cannot_hold_output(self):
        self.out = self.source / "run"
        with self.assertRaisesRegex(ValueError, "outside"):
            self.sweep()
        self.assertFalse(self.out.exists())
