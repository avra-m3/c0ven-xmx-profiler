import unittest
from pathlib import Path
from tempfile import TemporaryDirectory

from profiler.kernels.native import _verdict
from profiler.registry import ADAPTERS
from profiler.spec import candidates


class Native(unittest.TestCase):
    def test_independent_expert_names_and_scopes(self):
        ids = set()
        for projection in ("gate-up", "down"):
            for layout in ("file", "runs"):
                a = ADAPTERS[f"moe-{projection}-q4-k-{layout}"]
                self.assertEqual(a.kernel.module.endswith("_file"), layout == "file")
                self.assertEqual(a.kernel.axes["unroll"], (0, 1, 2, 4, 6, 8, 10, 12, 16))
                self.assertEqual(len(a.workloads), 4)
                self.assertIn(a.kernel.entry, a.source(Path()))
                ids.update(r["id"] for r in candidates(a.kernel))
                self.assertIsNone(a.worker)
        self.assertEqual(len(ids), 36)

    def test_expert_dispatch_matrix(self):
        experts = [a for name, a in ADAPTERS.items() if name.startswith("moe-")]
        self.assertEqual(len({(a.kernel.module, a.kernel.entry) for a in experts}), 80)
        for a in experts:
            wide = a.kernel.module.endswith("_wide")
            if wide:
                self.assertEqual(a.kernel.entry, "moe_gate_up_t")
            width = 160 if wide else 64
            self.assertIn(f"#define GROUP_WIDTH {width}u", a.source(Path()))
            self.assertTrue(all(w["rows"] % width == 0 for w in a.workloads))
            self.assertEqual({w["experts"] for w in a.workloads}, {1, 3})
        a = ADAPTERS["moe-down-iq1-m-file"]
        s = a.workloads[-1]
        self.assertEqual(a.estimate(s).traffic, 3 * 2560 * 2 * 56 + 2 * 83 * (2560 + 512))

    def test_unroll_is_scoped_to_projection_and_layout(self):
        a = ADAPTERS["moe-gate-up-q4-k-runs"]
        with TemporaryDirectory() as tmp:
            file = Path(tmp) / "kernels/quant/qgemm.cl"
            file.parent.mkdir(parents=True)
            original = "  for (uint u = 0; u < units; u++) {\n    const uint s = u % UNITS_PER_BLOCK;\n}"
            file.write_text(original)
            a.kernel.apply(Path(tmp), a.kernel.baseline)
            self.assertEqual(file.read_text(), original)
            a.kernel.apply(Path(tmp), {"unroll": 2})
            self.assertIn("!defined(LAYOUT_FILE)", file.read_text())
            self.assertIn("if (!(u < units)) break;", file.read_text())
            file.write_text("changed")
            with self.assertRaises(ValueError):
                a.kernel.apply(Path(tmp), a.kernel.baseline)

    def test_control_requires_numerical_failure(self):
        self.assertEqual(_verdict(2, 0, "CASE 0 PASS\nCASE 1 PASS\nPASS"), "PASS")
        self.assertEqual(_verdict(2, 0, "CASE 0 PASS\nPASS"), "DEVICE_FAILURE")
        self.assertEqual(_verdict(2, 1, "CASE 0 FAIL"), "NUMERICAL_FAILURE")
        self.assertEqual(_verdict(2, 1, "invalid module"), "DEVICE_FAILURE")
        self.assertEqual(_verdict(2, 1, "CASE 0 FAIL\nCASE 1 FAIL"), "DEVICE_FAILURE")

    def test_native_screen(self):
        screen = ADAPTERS["moe-down-q4-k-file"].kernel.screen
        info = {"simd_size": 16, "grf_count": 256, "dpas_sites": 1, "private_size": None, "spill_size": None}
        self.assertFalse(screen({}, info))
        for k, v in (("simd_size", 8), ("dpas_sites", 0), ("grf_count", None), ("private_size", 4), ("spill_size", 8)):
            self.assertTrue(screen({}, {**info, k: v}))

    def test_decode_variants(self):
        entries = [
            a
            for a in ADAPTERS.values()
            if a.kernel.entry in ("mv_xmx_bf16", "hc_up_mix_xmx") and not a.kernel.name.endswith("-verify")
        ]
        self.assertEqual(len(entries), 8)
        for a in entries:
            limit = 8 if a.kernel.module.endswith("_r8") else 16
            self.assertEqual(max(w["tokens"] for w in a.workloads), limit)
            self.assertIn(1, {w["tokens"] for w in a.workloads})
        a = ADAPTERS["common-r8-mv-xmx-bf16"]
        with TemporaryDirectory() as tmp:
            file = Path(tmp) / "kernels/common.cl"
            file.parent.mkdir()
            file.write_text("  for (uint k = k0; k < k0 + kc; k += 16) { compute(); }")
            a.kernel.apply(Path(tmp), {"unroll": 2})
            self.assertIn("if (!(k < k0 + kc)) break;", file.read_text())
            self.assertIn("#if STEP_ROWS == 8", file.read_text())

    def test_verification_shapes(self):
        entries = {a.kernel.module: a for key, a in ADAPTERS.items() if key.endswith("-verify")}
        self.assertEqual(set(entries), {"common_r8", "qwen4_35b_r8", "qwen4exp_r8", "qwen4exp_e256_r8"})
        for a in entries.values():
            for n, k in {(w["rows"], w["k"]) for w in a.workloads}:
                widths = [w["tokens"] for w in a.workloads if w["rows"] == n and w["k"] == k]
                self.assertEqual(widths, list(range(1, 9)))
            self.assertIn(a.kernel.module + ".bin", a.source(Path()))
        a = entries["common_r8"]
        self.assertEqual(len(a.workloads), 64)
        self.assertEqual(a.check_arguments(a.kernel.baseline), ["16", "0", "1"])
        for split in (1, 2, 4, 8, 16):
            p = {"split": split, "unroll": 2}
            self.assertTrue(all(w["k"] % (16 * split) == 0 for w in a.workloads))
            self.assertFalse(a.comparison_supported(p))
            self.assertEqual(a.arguments(p, 5), ["5", "16", str(split), str(16 * split)])
        with TemporaryDirectory() as tmp:
            root = Path(tmp)
            file = root / "kernels/common.cl"
            file.parent.mkdir()
            loop = "  for (; k + 64u <= kend; k += 64u) { compute(); }"
            file.write_text(loop)
            a.kernel.apply(root, a.kernel.baseline)
            self.assertEqual(file.read_text(), loop)
            a.kernel.apply(root, {"unroll": 2, "split": 8})
            self.assertIn("if (!(k + 64u <= kend)) break;", file.read_text())
            self.assertEqual(file.read_text().count("compute();"), 3)
            file.write_text(loop + loop)
            with self.assertRaises(ValueError):
                a.kernel.apply(root, a.kernel.baseline)

    def test_verification_mixer_build(self):
        a = ADAPTERS["qwen4exp-e256-r8-hc-up-mix-xmx-verify"]
        with TemporaryDirectory() as tmp:
            root = Path(tmp)
            tests = root / "core/tests"
            tests.mkdir(parents=True)
            file = root / "kernels/shared/qwen-family/hc_decode.h"
            file.parent.mkdir(parents=True)
            file.write_text("  for (uint k = 0; k < Q_HC_LR; k += 16) { compute(); }\nx = mix * Q_HC_MEAN;\n        xb")
            a.kernel.apply(root, {"unroll": 1})
            self.assertIn("#if STEP_ROWS == 8 && Q_EMBD == 2560 && RT_EXPERTS == 256", file.read_text())
            self.assertIn("opencl_unroll_hint(1)", file.read_text())
            a.configure(root, "20.1.0", True)
            self.assertIn(" = -mix * Q_HC_MEAN;", file.read_text())
            self.assertIn("../ze/arch.cpp", (tests / "CMakeLists.txt").read_text())
            self.assertIn('ip = "20.1.0"', (tests / "profile_check.cpp").read_text())

    def test_dense_precision_is_local_to_default_tile(self):
        for kind, guard in (("bf16", "&& defined(BF16)"), ("f16", "&& !defined(BF16)")):
            a = ADAPTERS["gemm-" + kind]
            with TemporaryDirectory() as tmp:
                root = Path(tmp)
                file = root / "kernels/gemm.cl"
                file.parent.mkdir()
                file.write_text("  for (uint k = 0; k < K; k += 16) { compute(); }")
                a.kernel.apply(root, {"unroll": 4})
                self.assertIn(guard, file.read_text())
                self.assertIn("TM == 8", file.read_text())
                self.assertEqual(file.read_text().count("if (!(k < K)) break;"), 3)
                self.assertIn('"gemm_' + kind + '"', a.source(root))
                self.assertEqual(a.arguments({"unroll": 4}, 7), ["7"])

    def test_short_dense_launch_and_output_modes(self):
        for suffix, width, local in (("n1", 64, 64), ("n2", 128, 64), ("n2s9", 288, 144), ("n2s11", 352, 176)):
            a = ADAPTERS["gemm-bf16-t4" + suffix]
            driver = a.source(Path())
            self.assertIn('"gemm_bf16_t4' + suffix + '"', driver)
            self.assertIn("#define TILE_M 32u", driver)
            self.assertIn(f"#define TILE_N {width}u", driver)
            self.assertIn(f"#define LOCAL_SIZE {local}u", driver)
            self.assertEqual({w["mode"] for w in a.workloads}, {0, 1, 2})
            shape = next(w for w in a.workloads if w["half"])
            diff = a.estimate({**shape, "half": 0}).traffic - a.estimate(shape).traffic
            self.assertEqual(diff, 2 * shape["tokens"] * shape["rows"])

    def test_gdn_chunk_replay(self):
        for model, precision in (("qwen4", "tf32"), ("flash-next", "f16")):
            for stage in ("wy", "state", "intra"):
                a = ADAPTERS[f"{model}-gdn-{stage}"]
                self.assertTrue(any(w["rows"] > 64 and w["rows"] % 64 for w in a.workloads))
                self.assertEqual(a.estimate(a.workloads[0]).precision, precision)
                if stage == "state":
                    driver = a.source(Path())
                    self.assertIn("#define STATE_PASS 1", driver)
                    self.assertIn("f.copy.copy(st,state.data()", driver)
                    self.assertIn("f.copy.copy(w,wu.data()", driver)
                    self.assertIn("LOCAL_SIZE,restore", driver)

    def test_qwen_entries_bind_their_own_shapes(self):
        for name, entry, field in (
            ("qwen4-index-score", "p_idx_score_xmx", "position"),
            ("qwen4-gdn-wy", "p_gdn_wy_prep", "keys"),
            ("qwen4-vision-attention", "v_attn", "queries"),
        ):
            a = ADAPTERS[name]
            driver = a.source(Path())
            self.assertIn(f'"{entry}"', driver)
            self.assertNotIn("@FIXTURE@", driver)
            self.assertNotIn("@CASES@", driver)
            self.assertTrue(all(field in w for w in a.workloads))
            self.assertTrue(all(w["weight"] == 1 for w in a.workloads))
            self.assertTrue(a.fingerprint())

    def test_flash_next_modules_and_unsigned_step(self):
        for name, module in (("index-score", "qwen4exp_attn"), ("vision-attention", "qwen4exp_vision_attn")):
            a = ADAPTERS["flash-next-" + name]
            self.assertEqual(a.modules, (module,))
            driver = a.source(Path())
            self.assertIn("#define FLASH_NEXT 1", driver)
            self.assertIn("models/qwen4exp/", driver)
            self.assertIn(f'"{module}"', driver)
        with TemporaryDirectory() as tmp:
            root = Path(tmp)
            file = root / "kernels/shared/vit.h"
            file.parent.mkdir(parents=True)
            file.write_text("  for (uint key0 = 0; key0 < npos; key0 += 16u) { update(); }")
            ADAPTERS["flash-next-vision-attention"].kernel.apply(root, {"unroll": 2})
            self.assertEqual(file.read_text().count("key0 += 16u"), 2)
            self.assertEqual(file.read_text().count("update();"), 2)

    def test_expansion_keeps_tail_and_rejects_early_exit(self):
        a = ADAPTERS["qwen4-vision-attention"]
        with TemporaryDirectory() as tmp:
            root = Path(tmp)
            path = root / "kernels/models/qwen4/vision_attn.cl"
            path.parent.mkdir(parents=True)
            loop = "  for (uint key0 = 0; key0 < npos; key0 += 16) { if (x) { update(); } }"
            path.write_text(loop)
            a.kernel.apply(root, {"unroll": 2})
            self.assertEqual(path.read_text().count("update();"), 2)
            self.assertIn("if (!(key0 < npos)) break;", path.read_text())
            path.write_text(loop.replace("update();", "continue;"))
            with self.assertRaises(ValueError):
                a.kernel.apply(root, {"unroll": 2})
