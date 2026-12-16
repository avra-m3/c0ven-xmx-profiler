"""Xe2 prompt attention: subgroup count and unrolled K and dense V loads."""

from dataclasses import dataclass
from functools import partial
from pathlib import Path

from profiler.spec import Kernel, Schedule


@dataclass(frozen=True)
class Attention(Kernel):
    """A prompt attention kernel. model names its source directory under core/models and kernels/models."""

    model: str


_TILE = "kernels/shared/qwen-family/attn_xmx.h"


def _constraints(groups_per_row: int, p: Schedule) -> list[str]:
    reasons = []
    if p["sg"] % groups_per_row:
        reasons.append("a work-group must cover whole rows")
    if p["k"] % 2 or 16 % p["k"]:
        reasons.append("K batches must cover sixteen reads in pairs")
    if 8 % p["v"]:
        reasons.append("V batches must divide eight dense reads")
    return reasons


def _change(text: str, old: str, new: str, count: int = 1) -> str:
    if text.count(old) != count:
        raise ValueError(f"expected {count} occurrences of {old!r}")
    return text.replace(old, new)


def _apply(model: str, root: Path, p: Schedule) -> None:
    sg, k, v = p["sg"], p["k"], p["v"]
    layout = root / "core/models" / model / "layout.h"
    header = _change(layout.read_text(), "#define Q_ATT_XMX_SG 16 ", f"#define Q_ATT_XMX_SG {sg} ")
    if model == "qwen4":
        # The shared reference includes Flash-Next's layout and hard-codes the Qwen4 launch.
        test = root / "core/tests/attn_test.cpp"
        launch = "cs.heads == 16u ? 16u : Q_ATT_XMX_SG"
        test.write_text(_change(test.read_text(), launch, f"cs.heads == 16u ? {sg}u : Q_ATT_XMX_SG"))
    tile = root / _TILE
    body, sep, rest = tile.read_text().partition("if (whole[u]) {")
    dense, runs, tail = rest.partition("if (runs[u]) {")
    if not sep or not runs:
        raise ValueError("cannot isolate the dense V loop")
    if (k, v) != (4, 2):
        # The other model includes this tile too. Keep its load batches at production values.
        guard = model.upper() + "_LAYOUT_H"
        if f"#define {guard}" not in header:
            raise ValueError("unexpected model layout guard")
        defines = f"""#ifdef {guard}
#define ATT_K_BATCH {k}
#define ATT_V_BATCH {v}
#else
#define ATT_K_BATCH 4
#define ATT_V_BATCH 2
#endif
"""
        body = defines + body
        k, v = "ATT_K_BATCH", "ATT_V_BATCH"
    body = _change(body, "k += 4)", f"k += {k})")
    body = _change(body, "int8 b[4];", f"int8 b[{k}];")
    body = _change(body, "uint i = 0; i < 4;", f"uint i = 0; i < {k};", 2)
    dense = _change(dense, "m < 8; m += 2)", f"m < 8; m += {v})")
    dense = _change(dense, "uint w[2][16];", f"uint w[{v}][16];")
    dense = _change(dense, "uint i = 0; i < 2;", f"uint i = 0; i < {v};", 2)
    layout.write_text(header)
    tile.write_text(body + sep + dense + runs + tail)


def _screen(p: Schedule, info: dict) -> list[str]:
    reasons = []
    expected = {"required_work_group_size": [16 * p["sg"], 1, 1], "simd_size": 16, "slm_size": 4096 * p["sg"]}
    for key, value in expected.items():
        if info[key] != value:
            reasons.append(f"{key}: expected {value}, got {info[key]}")
    if not info["grf_count"]:
        reasons.append("missing or invalid GRF count")
    for key in ("private_size", "spill_size"):
        if info[key]:
            reasons.append(f"{key}: {info[key]} bytes")
    if not info["dpas_sites"]:
        reasons.append("no DPAS instructions")
    return reasons


def _spec(name: str, model: str, module: str, slots: int) -> Attention:
    # Two KV heads, eight query slots per subgroup.
    return Attention(
        name=name,
        model=model,
        module=module,
        entry="p_attn_xmx",
        objects=(
            f"core/CMakeFiles/engine_core.dir/models/{model}/prompt.cpp.o",
            "core/tests/CMakeFiles/attn_test.dir/attn_test.cpp.o",
        ),
        axes={"sg": tuple(range(slots // 4, 17, slots // 4)), "k": (2, 4, 8, 16), "v": (1, 2, 4, 8)},
        baseline={"sg": 16, "k": 4, "v": 2},
        constraints=partial(_constraints, 2 * slots // 8),
        apply=partial(_apply, model),
        screen=_screen,
        architecture="xe2",
    )


FLASH = _spec("flash-next-attention", "qwen4exp", "qwen4exp_attn", 16)
QWEN4 = _spec("qwen4-attention", "qwen4", "qwen4_35b_attn", 8)
KERNELS = {kernel.name: kernel for kernel in (FLASH, QWEN4)}
