"""Qwen4 and Flash-Next indexing, image attention and Gated DeltaNet."""

from dataclasses import replace
from pathlib import Path

from profiler.kernels import work
from profiler.kernels.native import Native, native

_ROOT = "kernels/models/qwen4/"
_HERE = Path(__file__)
_TEST = "core/tests/CMakeFiles/{0}.dir/{0}.cpp.o"
_INDEX = Native(
    name="qwen4-index-score",
    module="qwen4_35b_attn",
    entry="p_idx_score_xmx",
    cl=_ROOT + "prompt_attn_common.h",
    loop="  for (uint s = 0; s < Q_IDX_D / 16; s++) {",
    damage=("scores[(ulong)t * nb_max + lb] = score;", "scores[(ulong)t * nb_max + lb] = -score;"),
    fixture=_HERE.with_name("index_score.cpp"),
    estimate=work.index,
    shapes=[{"rows": r, "position": p, "cards": c} for r, p, c in ((17, 2048, 1), (64, 8192, 2), (128, 16384, 1))],
    objects=("core/CMakeFiles/engine_core.dir/models/qwen4/prompt.cpp.o",),
    family=_HERE,
    prefix="#ifndef ENGINE_HPG\n",
    suffix="#endif\n",
)
_GDN = Native(
    name="qwen4-gdn-wy",
    module="qwen4_35b_gdn_chunk",
    entry="p_gdn_wy_prep",
    cl=_ROOT + "prompt_gdn_chunk.cl",
    loop="      for (uint kk = 0; kk <= t0; kk += 8) {",
    damage=("bval[lid] = gb[", "bval[lid] = -gb["),
    fixture=_HERE.with_name("gdn_wy.cpp"),
    estimate=work.gdn,
    shapes=[{"rows": t, "keys": k, "heads": h} for t, k, h in ((61, 1, 2), (128, 8, 16), (257, 8, 16))],
    objects=(_TEST.format("qwen4_gdn_chunk_test"),),
    family=_HERE,
)
_VISION = Native(
    name="qwen4-vision-attention",
    module="qwen4_35b_vision_attn",
    entry="v_attn",
    cl=_ROOT + "vision_attn.cl",
    loop="  for (uint key0 = 0; key0 < npos; key0 += 16) {",
    damage=("const float inv = 1.0f / lrow;", "const float inv = -1.0f / lrow;"),
    fixture=_HERE.with_name("vision.cpp"),
    factors=(0, 1, 2, 4, 5, 6, 7, 8, 9, 10, 12),
    estimate=work.vision,
    shapes=[{"queries": q, "positions": n} for q, n in ((20, 36), (64, 128), (128, 256))],
    objects=(_TEST.format("vision_test"),),
    family=_HERE,
)

_FLASH_INDEX = replace(
    _INDEX,
    name="flash-next-index-score",
    module="qwen4exp_attn",
    shapes=[*_INDEX.shapes, {"rows": 97, "position": 32000, "cards": 2}],
    cl="kernels/models/qwen4exp/prompt_attn_common.h",
    objects=("core/CMakeFiles/engine_core.dir/models/qwen4exp/prompt.cpp.o",),
    defines="#define FLASH_NEXT 1\n",
)
_FLASH_VISION = replace(
    _VISION,
    name="flash-next-vision-attention",
    module="qwen4exp_vision_attn",
    shapes=[*_VISION.shapes, {"queries": 196, "positions": 576}],
    cl="kernels/shared/vit.h",
    loop="  for (uint key0 = 0; key0 < npos; key0 += 16u) {",
    defines="#define FLASH_NEXT 1\n",
)

ADAPTERS = [native(spec) for spec in (_INDEX, _GDN, _VISION, _FLASH_INDEX, _FLASH_VISION)]

_FLASH_WY = replace(
    _GDN,
    name="flash-next-gdn-wy",
    module="qwen4exp_gdn_chunk",
    cl="kernels/models/qwen4exp/prompt_gdn_chunk.cl",
    loop="      for (uint kk = 0; kk <= t0; kk += 16) {",
    defines="#define FLASH_NEXT 1\n",
    objects=(_TEST.format("gdn_chunk_test"),),
    shapes=[{"rows": t, "keys": k, "heads": h} for t, k, h in ((63, 1, 3), (128, 8, 24), (193, 8, 24))],
    estimate=lambda s: work.gdn(s, True),
)


def _chunk(flash: bool, state: bool) -> Native:
    base = _FLASH_WY if flash else _GDN
    if state:
        loop = "    for (uint t0 = 0; t0 < n; t0 += 16) {"
        damage = ("const float bdec = g_in[", "const float bdec = -g_in[")
    else:
        loop = (
            "    for (uint dd = 0; dd < Q_GDN_D; dd += 16) {\n      const short8 aQ ="
            if flash
            else "  for (uint dd = 0; dd < Q_GDN_D; dd += 8) {\n    const float4 aQ ="
        )
        damage = ("const float scale = rsqrt((float)Q_GDN_D);", "const float scale = -rsqrt((float)Q_GDN_D);")
    return replace(
        base,
        name=base.name.removesuffix("wy") + ("state" if state else "intra"),
        entry="p_gdn_state_recur" if state else "p_gdn_intra_out",
        loop=loop,
        damage=damage,
        fixture=_HERE.with_name("gdn_chunk.cpp"),
        defines=base.defines + f"#define STATE_PASS {int(state)}\n#define LOCAL_SIZE {64 if flash else 128}\n",
        estimate=lambda s: work.chunk(s, flash, state),
        factors=(0, 1, 2, 3, 4) if state else base.factors,
    )


ADAPTERS.append(native(_FLASH_WY))
ADAPTERS.extend(native(_chunk(flash, state)) for flash in (False, True) for state in (False, True))
