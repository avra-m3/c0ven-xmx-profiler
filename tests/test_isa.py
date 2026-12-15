import unittest
from pathlib import Path
from tempfile import TemporaryDirectory

from profiler.isa import differences, inspect
from profiler.kernels.flash_next_attention import SPEC

_META = """kernels:
  - name: other
    execution_env:
      private_size: 99
  - name: example
    execution_env:
      required_work_group_size: [ 256, 1, 1 ]
      grf_count: 256
      simd_size: 16
      slm_size: 65536
      spill_size: 0
    payload_arguments:
      - size: 8
kernels_misc_info:
  - name: example
"""
_ASM = "  dpas.8x8 (16|M0)\n(W) dpas.8x8 (16|M0)\n// end of thread\n"


class Inspection(unittest.TestCase):
    def setUp(self):
        tmp = TemporaryDirectory()
        self.addCleanup(tmp.cleanup)
        self.root = Path(tmp.name)
        (self.root / ".ze_info").write_text(_META)
        self.asm = self.root / ".text.example.asm"
        self.asm.write_text(_ASM)
        for file in (".note.intelgt.compat", ".misc.buildOptions", "native.bin"):
            (self.root / file).write_bytes(b"example")

    def read(self):
        return inspect(self.root, "example", self.root / "native.bin")

    def test_unknown_is_not_zero(self):
        info = self.read()
        self.assertIsNone(info["private_size"])
        self.assertEqual(info["spill_size"], 0)
        self.assertEqual(info["dpas_sites"], 2)
        self.assertFalse(SPEC.screen(SPEC.baseline, info))
        for key, value in {
            "slm_size": None,
            "required_work_group_size": [64, 1, 1],
            "simd_size": 8,
            "private_size": 128,
            "spill_size": 64,
            "grf_count": None,
            "dpas_sites": 0,
        }.items():
            with self.subTest(key=key):
                self.assertTrue(SPEC.screen(SPEC.baseline, {**info, key: value}))

    def test_equivalence_only_ignores_padding(self):
        reference = self.read()
        self.asm.write_text(_ASM + "mov null\n")
        (self.root / "native.bin").write_bytes(b"padding changed")
        info = self.read()
        self.assertNotEqual(info["asm_sha256"], reference["asm_sha256"])
        self.assertEqual(differences(info, reference), [])
        self.assertTrue(differences({**info, "slm_size": 0}, reference))
        self.asm.write_text("add r0\n" + _ASM)
        self.assertIn("baseline mismatch: through_eot_sha256", differences(self.read(), reference))

    def test_ambiguous_or_incomplete_dump(self):
        self.asm.write_text("dpas.8x8")
        with self.assertRaisesRegex(ValueError, "end of thread"):
            self.read()
        (self.root / ".ze_info").write_text(_META.replace("other", "example"))
        with self.assertRaisesRegex(ValueError, "one entry"):
            self.read()
