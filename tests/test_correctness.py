import io
import json
import unittest
from contextlib import redirect_stdout
from pathlib import Path
from tempfile import TemporaryDirectory
from unittest.mock import patch

from profiler import correctness as checks
from profiler.kernels.attention import QWEN4
from profiler.kernels.attention_test import verdict

_NATIVE = "NATIVE 20.1.0 1\n"
_CASE = "p_attn_xmx, 12 query heads, rows 0-40: max error 1.00e-04 ok\n"
_PASS = _NATIVE + _CASE * 12 + "PASS\n"


class Correctness(unittest.TestCase):
    def setUp(self):
        tmp = TemporaryDirectory()
        self.addCleanup(tmp.cleanup)
        self.root = Path(tmp.name)
        self.manifest = {"device": "bmg-g21", "kernel": "flash-next-attention"}
        self.row = {"id": "test", "baseline": True}
        self.folder = self.root / "test"
        self.folder.mkdir()
        self.launcher = self.root / "launcher"
        self.launcher.write_text("launcher")
        self.bundle = {"key": "one"}
        self.enterContext(redirect_stdout(io.StringIO()))

        def bundle(run, manifest, row, control):
            return run / ("negative-control" if control else row["id"]), self.bundle

        self.enterContext(patch.object(checks, "_bundle", bundle))

    def attempt(self, code, output):
        def execute(launcher, args, timeout, log):
            log.write_text(output)
            return code, output

        with patch.object(checks, "execute", execute):
            status = checks._check(self.root, self.manifest, self.row, False, self.launcher, 60)
        proof = json.loads((self.folder / "correctness.json").read_text())
        self.assertEqual(proof["exit_code"], code)
        self.assertEqual(proof["status"], status)
        return status

    def test_classification_and_gate(self):
        for code, output, status in (
            (75, "", "ADMISSION_DENIED"),
            (76, _PASS, "GUARD_STOP"),
            (77, "SKIP", "SKIPPED"),
            (124, "", "TIMEOUT"),
            (1, "no GPU", "DEVICE_FAILURE"),
            (0, _PASS.replace("20.1", "20.2"), "DEVICE_FAILURE"),
            (0, _NATIVE + "PASS\n", "DEVICE_FAILURE"),
            (1, _NATIVE + _CASE.replace(" ok", " FAIL") + "1 case(s) over tolerance", "NUMERICAL_FAILURE"),
        ):
            with self.subTest(status=status):
                self.assertEqual(self.attempt(code, output), status)
                with self.assertRaises(ValueError):
                    checks.verified(self.root, self.manifest, self.row)

    def test_pass_expires_on_rebuild(self):
        self.assertEqual(self.attempt(0, _PASS), "PASS")
        checks.verified(self.root, self.manifest, self.row)
        self.bundle["key"] = "two"
        with self.assertRaises(ValueError):
            checks.verified(self.root, self.manifest, self.row)

    def test_resume_requires_fresh_controls_and_matching_pass(self):
        rows = [(self.manifest, self.row), (self.manifest, {"id": "variant", "baseline": False})]
        for name in ("negative-control", "variant"):
            (self.root / name).mkdir()
        self.enterContext(patch.object(checks, "screened", side_effect=lambda _: iter(rows)))
        self.outputs = iter(())

        def execute(launcher, args, timeout, log):
            code, output = next(self.outputs)
            log.write_text(output)
            return code, output

        self.enterContext(patch.object(checks, "execute", execute))
        for control in ((0, _PASS), (76, _PASS), (124, "")):
            self.outputs = iter([(0, _PASS), control])
            self.assertFalse(checks.check(self.root, self.launcher, 60, resume=True))

        start = [(0, _PASS), (1, _NATIVE + "wrote past attention output")]
        self.outputs = iter([*start, (75, "")])
        self.assertFalse(checks.check(self.root, self.launcher, 60))
        self.outputs = iter([*start, (0, _PASS)])
        self.assertTrue(checks.check(self.root, self.launcher, 60, resume=True))
        self.outputs = iter(start)
        self.assertTrue(checks.check(self.root, self.launcher, 60, resume=True))

        variant = rows[1][1]
        for timeout, device in ((61, 1), (60, 2)):
            self.assertFalse(checks._reusable(self.root, self.manifest, variant, self.launcher, timeout, device))
        self.launcher.write_text("changed")
        self.assertFalse(checks._reusable(self.root, self.manifest, variant, self.launcher, 60, 1))
        self.launcher.write_text("launcher")
        folder = self.root / "variant"
        proof = json.loads((folder / "correctness.json").read_text())
        (folder / proof["log"]).write_text("truncated")
        self.outputs = iter([*start, (76, "")])
        self.assertFalse(checks.check(self.root, self.launcher, 60, resume=True))

    def test_dispatch_identity_includes_geometry_and_environment(self):
        info = {"through_eot_sha256": "same", "execution_env": {}}

        def key(sg=4, k=2, isa=info):
            row = {"parameters": {"sg": sg, "k": k, "v": 1}, "isa": isa}
            return checks._dispatch_key("qwen4-attention", row)

        self.assertEqual(key(), key(k=4))
        self.assertNotEqual(key(), key(sg=8))
        self.assertNotEqual(key(), key(isa={**info, "execution_env": {"grf_count": "256"}}))
        self.assertNotEqual(key(), key(isa={**info, "through_eot_sha256": "other"}))

    def test_truncated_results(self):
        self.assertEqual(verdict(0, _NATIVE + _CASE * 11 + "PASS\n"), "DEVICE_FAILURE")
        self.assertEqual(verdict(1, _NATIVE + "wrote past attention output"), "NUMERICAL_FAILURE")

    def test_qwen4_requires_its_own_cases_and_failing_control(self):
        one = _CASE.replace("12 query", "16 query")
        two = _CASE.replace("12 query", "8 query")
        cases = _CASE * 9 + one + two * 2
        self.assertEqual(verdict(0, cases + "PASS\n", QWEN4), "PASS")
        self.assertEqual(verdict(0, _PASS, QWEN4), "DEVICE_FAILURE")
        failure = cases + "1 case(s) over tolerance"
        self.assertEqual(verdict(1, failure.replace(" ok", " FAIL", 1), QWEN4), "DEVICE_FAILURE")
        self.assertEqual(verdict(1, failure.replace(one, one.replace(" ok", " FAIL")), QWEN4), "NUMERICAL_FAILURE")

    def test_launcher_contract(self):
        launcher = self.root / "launcher"
        launcher.write_text('#!/bin/sh\nprintf "%s\\n" "$@"\nexit 77\n')
        launcher.chmod(0o700)
        log = self.root / "log"
        status, text = checks.execute(launcher, ["test file"], 30, log)
        self.assertEqual(status, 77)
        self.assertEqual(text.splitlines(), ["timeout", "--foreground", "-k", "5", "30", "test file"])
        self.assertEqual(text, log.read_text())
