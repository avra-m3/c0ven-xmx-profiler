import unittest
from dataclasses import replace
from pathlib import Path
from tempfile import TemporaryDirectory

from profiler.adapter import register
from profiler.registry import ADAPTERS


class Registry(unittest.TestCase):
    def test_invalid_registration(self):
        adapter = ADAPTERS["qwen4-attention"]
        for rows in ([adapter, adapter], [replace(adapter, modules=())], [replace(adapter, workloads=[])]):
            with self.assertRaises(ValueError):
                register(rows)

    def test_family_inputs_invalidate_proofs(self):
        with TemporaryDirectory() as tmp:
            file = Path(tmp) / "fixture.cpp"
            adapter = replace(ADAPTERS["flash-next-attention"], sources=(file,))
            file.write_text("v1")
            old = adapter.fingerprint()
            file.write_text("v2")
            self.assertNotEqual(old, adapter.fingerprint())
