import unittest
from dataclasses import replace
from pathlib import Path
from tempfile import TemporaryDirectory

from profiler.kernels.attention import QWEN4
from profiler.kernels.flash_next_attention import SPEC
from profiler.spec import candidates


class Schedules(unittest.TestCase):
    def test_grid(self):
        rows = list(candidates(SPEC))
        self.assertEqual(len(rows), 64)
        self.assertEqual(len({r["id"] for r in rows}), 64)
        self.assertTrue(rows[0]["baseline"])
        self.assertEqual(sum(r["baseline"] for r in rows), 1)
        self.assertFalse(any(r["rejected"] for r in rows))

    def test_explicit_includes_baseline_once(self):
        schedule = {"v": 1, "k": 2, "sg": 4}
        rows = list(candidates(SPEC, [schedule, SPEC.baseline, schedule]))
        self.assertEqual(rows, list(candidates(SPEC))[:2])
        self.assertEqual(list(candidates(SPEC, [])), rows[:1])

    def test_constraints_preserve_invalid_rows(self):
        spec = replace(SPEC, axes={**SPEC.axes, "sg": (2, 16)})
        rows = list(candidates(spec))
        self.assertEqual(len(rows), 32)
        self.assertEqual(sum(bool(r["rejected"]) for r in rows), 16)
        self.assertIn("whole rows", rows[1]["rejected"][0])
        bad = list(candidates(SPEC, [{"sg": 8, "v": 0, "k": 0}]))
        self.assertEqual(len(bad[1]["rejected"]), 2)

    def test_wrong_shape_and_boolean(self):
        for row in ({}, {"sg": True, "k": 2, "v": 4}, {**SPEC.baseline, "extra": 1}):
            with self.subTest(row=row), self.assertRaises(ValueError):
                list(candidates(SPEC, [row]))

    def test_distinct_grids(self):
        flash = {r["id"] for r in candidates(SPEC)}
        qwen = {r["id"] for r in candidates(QWEN4) if not r["rejected"]}
        self.assertEqual(len(qwen), 128)
        self.assertFalse(flash & qwen)
        self.assertIn("/qwen4/prompt.cpp.o", QWEN4.objects[0])
        self.assertFalse(QWEN4.constraints({**QWEN4.baseline, "sg": 2}))

    def test_rewrite_preserves_sparse_path_and_accumulation(self):
        for spec in (SPEC, QWEN4):
            with self.subTest(model=spec.model):
                self.check_tile(spec)

    def check_tile(self, spec):
        with TemporaryDirectory() as tmp:
            root = Path(tmp)
            header = root / "core/models" / spec.model / "layout.h"
            test = root / "core/tests/attn_test.cpp"
            launch = "cs.heads == 16u ? 16u : Q_ATT_XMX_SG"
            guard = spec.model.upper() + "_LAYOUT_H"
            tile = root / "kernels/shared/qwen-family/attn_xmx.h"
            for path in (header, tile, test):
                path.parent.mkdir(parents=True)
            layout = f"#define {guard}\n#define Q_ATT_XMX_SG 16  // groups"
            sparse = "if (runs[u]) { uint i = 0; i < 2; }"
            original = (
                "k += 4) int8 b[4]; uint i = 0; i < 4; i++) uint i = 0; i < 4; i += 2) "
                "if (whole[u]) { m < 8; m += 2) uint w[2][16]; uint i = 0; i < 2; uint i = 0; i < 2; } " + sparse
            )
            for row in candidates(spec):
                test.write_text(launch)
                header.write_text(layout)
                tile.write_text(original)
                params = row["parameters"]
                spec.apply(root, params)
                expected = params["sg"] if spec == QWEN4 else 16
                self.assertEqual(test.read_text(), f"cs.heads == 16u ? {expected}u : Q_ATT_XMX_SG")
                result = tile.read_text()
                if (params["k"], params["v"]) != (4, 2):
                    self.assertTrue(
                        result.startswith(
                            f"#ifdef {guard}\n#define ATT_K_BATCH {params['k']}\n#define ATT_V_BATCH {params['v']}\n"
                            "#else\n#define ATT_K_BATCH 4\n#define ATT_V_BATCH 2\n#endif\n"
                        )
                    )
                    result = result.replace("ATT_K_BATCH", str(params["k"])).replace("ATT_V_BATCH", str(params["v"]))
                if row["baseline"]:
                    self.assertEqual((header.read_text(), result), (layout, original))
                self.assertIn(f"SG {params['sg']} ", header.read_text())
                self.assertIn(f"int8 b[{params['k']}];", result)
                self.assertIn(f"i < {params['k']}; i += 2)", result)
                self.assertIn(f"uint w[{params['v']}][16];", result)
                self.assertTrue(result.endswith(sparse))
            test.write_text(launch)
            tile.write_text(original.replace("k += 4)", "k += 8)"))
            with self.assertRaisesRegex(ValueError, "occurrences"):
                spec.apply(root, spec.baseline)
