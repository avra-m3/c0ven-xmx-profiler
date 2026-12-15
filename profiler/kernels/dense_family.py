"""Dense FP16 and BF16 products with float output and the production tile geometry."""

from pathlib import Path

from profiler.kernels import work
from profiler.kernels.native import Native, native


def _dense(bf: bool) -> Native:
    kind = "bf16" if bf else "f16"
    return Native(
        name="gemm-" + kind,
        module="gemm_" + kind,
        entry="gemm",
        cl="kernels/gemm.cl",
        loop="  for (uint k = 0; k < K; k += 16) {",
        prefix="#if TM == 8 && TN == 2 && GEMM_SG == 4 && " + ("" if bf else "!") + "defined(BF16)\n",
        suffix="#endif\n",
        damage=("post(r[j][m] * scale, mode)", "-post(r[j][m] * scale, mode)"),
        fixture=Path(__file__).with_name("dense.cpp"),
        shapes=[
            {"tokens": m, "rows": n, "k": k, "band": band}
            for m, n, k, band in ((37, 300, 320, 0), (100, 513, 2560, 1), (128, 1024, 1024, 4))
        ],
        objects=("core/tests/CMakeFiles/gemm_test.dir/gemm_test.cpp.o",),
        family=Path(__file__),
        estimate=lambda shape: work.dense(shape, kind),
        defines=f"#define USE_BF16 {int(bf)}\n",
    )


ADAPTERS = [native(_dense(bf)) for bf in (False, True)]
