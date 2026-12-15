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
        self.bundle = {"key": "one"}
        self.enterContext(redirect_stdout(io.StringIO()))
        self.enterContext(patch.object(checks, "_bundle", return_value=(self.folder, self.bundle)))

    def attempt(self, code, output):
        with patch.object(checks, "execute", return_value=(code, output)):
            status = checks._check(self.root, self.manifest, self.row, False, Path("launcher"), 60)
        proof = json.loads((self.folder / "correctness.json").read_text())
        self.assertEqual(proof["exit_code"], code)
        self.assertEqual(proof["status"], status)
        return status

    def test_classification_and_gate(self):
        for code, output, status in (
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

    def test_only_numerical_failure_is_an_accepted_control(self):
        rows = [(self.manifest, self.row), (self.manifest, {"id": "variant", "baseline": False})]
        self.enterContext(patch.object(checks, "screened", return_value=rows))
        for control in ("PASS", "TIMEOUT", "NUMERICAL_FAILURE"):
            with patch.object(checks, "_check", side_effect=["PASS", control, "PASS"]) as call:
                ok = checks.check(self.root, Path("launcher"), 60)
                self.assertEqual(ok, control == "NUMERICAL_FAILURE")
                self.assertEqual(call.call_count, 3 if ok else 2)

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
