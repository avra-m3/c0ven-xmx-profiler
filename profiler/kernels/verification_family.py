"""One through eight live rows on the narrow Xe2 verification path."""

from dataclasses import replace
from pathlib import Path

from profiler.adapter import Adapter
from profiler.kernels.decode_family import _decode
from profiler.kernels.native import native
from profiler.spec import Schedule


def _verification(model: str = "", experts: int = 0) -> Adapter:
    spec = _decode(8, model, experts if model == "qwen4exp" else 0)
    spec = replace(
        spec,
        family=Path(__file__),
        extra_sources=("../ze/arch.cpp",),
        regime_sources=(spec.family,),
        name=spec.name + "-verify",
        defines=spec.defines + "#define PROFILE_VERIFY\n",
    )
    if model:
        return native(
            replace(
                spec,
                cl="kernels/shared/qwen-family/hc_decode.h",
                prefix=f"#if STEP_ROWS == 8 && Q_EMBD == {spec.shapes[0]['rows'] // 4} && RT_EXPERTS == {experts}\n",
                shapes=[{**spec.shapes[0], "tokens": m} for m in range(1, 9)],
            )
        )

    # Zero selects the production split for each projection. All K dimensions
    # must admit the largest split in complete 16-element DPAS reads.
    splits = (0, 1, 2, 4, 8, 16)
    projections = (
        (260, 8192, 8, 256),
        (324, 10240, 8, 320),
        (257, 2048, 4, 0),
        (513, 2560, 4, 0),
        (640, 2048, 4, 0),
        (640, 2560, 4, 0),
        (32, 2048, 16, 0),
        (48, 2560, 16, 0),
    )
    shapes = [
        {"tokens": m, "rows": n, "k": k, "split": split, "mode": int(bool(post)), "post": post}
        for n, k, split, post in projections
        for m in range(1, 9)
    ]
    table = ",".join(f"{{16,{s},{16 * s or 1}}}" for s in splits)
    base = native(
        replace(
            spec,
            shapes=shapes,
            defines=spec.defines + f"#define PROFILE_TILES {table}\n",
            loop="  for (; k + 64u <= kend; k += 64u) {",
            damage=("if (n < N) y[(ulong)row * y_stride + n] = v;", "if (n < N) y[(ulong)row * y_stride + n] = -v;"),
        )
    )

    def launch(params: Schedule) -> list[str]:
        split = params["split"]
        return ["16", str(split), str(16 * split or 1)]

    return replace(
        base,
        kernel=replace(base.kernel, axes={"split": splits, **base.kernel.axes}, baseline={"split": 0, "unroll": 0}),
        check_arguments=launch,
        arguments=lambda p, rounds: [str(rounds), *launch(p)],
        comparison_supported=lambda p: p["split"] == 0,
    )


ADAPTERS = [
    _verification(),
    _verification("qwen4", 256),
    _verification("qwen4exp", 512),
    _verification("qwen4exp", 256),
]
