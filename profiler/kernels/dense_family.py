"""Dense FP16 and BF16 products with production tile geometries and output modes."""

from functools import partial
from pathlib import Path

from profiler.kernels import work
from profiler.kernels.dense_regimes import dense_suites
from profiler.kernels.native import Native, native


def _dense(bf: bool, tm: int = 8, tn: int = 2, sg: int = 4) -> Native:
    kind = "bf16" if bf else "f16"
    suffix = "" if tm == 8 else f"_t4n{tn}" + (f"s{sg}" if sg != 4 else "")
    module = "gemm_" + kind + suffix
    cases = (
        (37, 300, 320, 0, 0, 0),
        (100, 513, 2560, 1, 0, 0),
        (128, 1024, 1024, 4, 0, 0),
        (37, 2560, 320, 0, 1, 1),
        (64, 4, 10240, 0, 2, 0),
        (33, 324, 320, 1, 0, 1),
    )
    return Native(
        name=module.replace("_", "-"),
        module=module,
        entry="gemm",
        cl="kernels/gemm.cl",
        loop="  for (uint k = 0; k < K; k += 16) {",
        prefix=f"#if TM == {tm} && TN == {tn} && GEMM_SG == {sg} && " + ("" if bf else "!") + "defined(BF16)\n",
        suffix="#endif\n",
        damage=("post(r[j][m] * scale, mode)", "-post(r[j][m] * scale, mode)"),
        fixture=Path(__file__).with_name("dense.cpp"),
        shapes=[
            {"tokens": m, "rows": n, "k": k, "band": band, "mode": mode, "half": half}
            for m, n, k, band, mode, half in cases
        ],
        objects=("core/tests/CMakeFiles/gemm_test.dir/gemm_test.cpp.o",),
        family=Path(__file__),
        regimes=partial(dense_suites, mstep=tm * 8, nstep=tn * 16 * sg),
        regime_sources=(Path(__file__).with_name("dense_regimes.py"),),
        transfer_axes=("tokens", "rows", "k"),
        crossover_fields=("series", "band", "mode", "half", "ring_slots"),
        estimate=lambda shape: work.dense(shape, kind),
        defines=(
            f"#define USE_BF16 {int(bf)}\n"
            f"#define TILE_M {tm * 8}u\n#define TILE_N {tn * 16 * sg}u\n#define LOCAL_SIZE {sg * 16}u\n"
        ),
    )


ADAPTERS = [native(_dense(bf)) for bf in (False, True)]
ADAPTERS.extend(native(_dense(True, 4, tn, sg)) for tn, sg in ((1, 4), (2, 4), (2, 9), (2, 11)))
