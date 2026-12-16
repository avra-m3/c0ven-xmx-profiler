import unittest
from pathlib import Path
from tempfile import TemporaryDirectory

from profiler.correctness import _dispatch_key
from profiler.ranking import search_edges
from profiler.registry import ADAPTERS
from profiler.spec import candidates


class Tiles(unittest.TestCase):
    def test_check_and_benchmark_use_same_dimensions(self):
        tiled = [a for a in ADAPTERS.values() if "tile" in a.kernel.axes]
        self.assertEqual(len(tiled), 84)
        for a in tiled:
            self.assertEqual(a.kernel.baseline, {"unroll": 0, "tile": 0})
            launches = set()
            for tile in a.kernel.axes["tile"]:
                params = {"tile": tile, "unroll": 2}
                self.assertEqual(a.comparison_supported(params), tile == 0, a.kernel.name)
                dims = a.check_arguments(params)
                self.assertEqual(a.arguments(params, 7), ["7", *dims])
                self.assertIn("{" + ",".join(dims) + "}", a.source(Path()))
                launches.add(tuple(dims))
                if a.kernel.name.startswith("moe-"):
                    self.assertTrue(all(w["rows"] % int(dims[0]) == 0 for w in a.workloads))
            self.assertEqual(len(launches), len(a.kernel.axes["tile"]))

    def test_equal_code_different_groups_is_not_an_alias(self):
        name = "qwen4-index-score-tiles"
        kernel = ADAPTERS[name].kernel
        rows = list(candidates(kernel, [{"tile": 1, "unroll": 0}]))
        isa = {"through_eot_sha256": "same", "execution_env": {}}
        self.assertEqual(len({_dispatch_key(name, {**r, "isa": isa}) for r in rows}), 2)
        self.assertEqual(search_edges(rows, {r["id"] for r in rows}), {})

    def test_vision_maps_distinct_rows_to_subgroups(self):
        kernel = ADAPTERS["qwen4-vision-attention-tiles"].kernel
        with TemporaryDirectory() as tmp:
            path = Path(tmp) / "kernels/models/qwen4/vision_attn.cl"
            path.parent.mkdir(parents=True)
            original = "t0 = 16 * get_group_id(1);\n  for (uint key0 = 0; key0 < npos; key0 += 16) { update(); }"
            path.write_text(original)
            kernel.apply(Path(tmp), kernel.baseline)
            self.assertEqual(path.read_text(), original)
            kernel.apply(Path(tmp), {"tile": 1, "unroll": 2})
            self.assertIn("get_num_sub_groups() + get_sub_group_id()", path.read_text())
            self.assertEqual(path.read_text().count("update();"), 2)

    def test_short_tile_changes_only_selected_product(self):
        a = ADAPTERS["gemm-bf16-tiles"]
        with TemporaryDirectory() as tmp:
            root = Path(tmp)
            cmake = root / "kernels/CMakeLists.txt"
            cmake.parent.mkdir()
            cl = root / "kernels/gemm.cl"
            cl.write_text("  for (uint k = 0; k < K; k += 16) { compute(); }")
            head = "engine_add_kernel_module(gemm_bf16 SOURCE kernels/gemm.cl SOURCE_HPG kernels/gemm_hpg.cl\n"
            cmake.write_text(head + " " * 25 + "OPTIONS -DBF16 -cl-intel-256-GRF-per-thread)")
            params = {"tile": 4, "unroll": 2}
            a.kernel.apply(root, params)
            self.assertIn("-DTM=4 -DTN=2 -DGEMM_SG=11", cmake.read_text())
            self.assertIn("TM == 4 && TN == 2 && GEMM_SG == 11", cl.read_text())
            self.assertEqual(a.check_arguments(params), ["352", "32", "176"])
