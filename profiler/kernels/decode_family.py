"""Narrow and full BF16 step products with and without stream mixing."""

from pathlib import Path

from profiler.adapter import Work
from profiler.kernels.native import Native, native


def _estimate(shape: dict) -> Work:
    m, n, k = shape["tokens"], shape["rows"], shape["k"]
    output = m * (4 * n + 2 * shape["post"]) if "post" in shape else m * (4 * n + 6 * (n // 4) + 9 * n // 32)
    return Work("bf16", 2 * m * n * k, 2 * (m + n) * k + output)


def _decode(limit: int, model: str = "", experts: int = 0) -> Native:
    narrow = "_r8" if limit == 8 else ""
    flash = model == "qwen4exp"
    guard = f"#if STEP_ROWS == {limit}"
    if model:
        module = ("qwen4exp" if flash else "qwen4_35b") + ("_e256" if experts == 256 else "")
        if flash:
            guard += f" && Q_EXPERTS == {experts}"
        n, k = (10240, 320) if flash else (8192, 256)
        shapes = [{"tokens": m, "rows": n, "k": k} for m in (1, 7, 8, 9, 15, 16) if m <= limit]
        damage = (" = mix * Q_HC_MEAN;\n        xb", " = -mix * Q_HC_MEAN;\n        xb")
    else:
        module = "common"
        shapes = [
            {"tokens": m, "rows": n, "k": k, "split": split, "mode": mode, "post": post}
            for m, n, k, split, mode, post in (
                (1, 129, 256, 1, 0, 128),
                (7, 512, 2048, 8, 1, 256),
                (8, 2048, 2560, 16, 2, 2048),
                (9, 513, 320, 4, 1, 512),
                (16, 2560, 2048, 8, 0, 2560),
            )
            if m <= limit
        ]
        damage = ("y_stride + n] = v;", "y_stride + n] = -v;")
    entry = "hc_up_mix_xmx" if model else "mv_xmx_bf16"
    return Native(
        name=(module + narrow + "_" + entry).replace("_", "-"),
        module=module + narrow,
        entry=entry,
        cl=f"kernels/models/{model}/layer.cl" if model else "kernels/common.cl",
        loop="  for (uint k = 0; k < Q_HC_LR; k += 16) {" if model else "  for (uint k = k0; k < k0 + kc; k += 16) {",
        prefix=guard + "\n",
        suffix="#endif\n",
        damage=damage,
        fixture=Path(__file__).with_name("decode.cpp"),
        shapes=shapes,
        objects=("core/tests/CMakeFiles/step_rows_test.dir/step_rows_test.cpp.o",),
        family=Path(__file__),
        estimate=_estimate,
        defines=f"#define FUSED_MIX {int(bool(model))}\n",
    )


ADAPTERS = [
    native(_decode(limit, model, experts))
    for limit in (8, 16)
    for model, experts in (("", 0), ("qwen4", 0), ("qwen4exp", 512), ("qwen4exp", 256))
]
