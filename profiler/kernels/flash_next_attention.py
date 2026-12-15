"""Flash-Next prompt attention: subgroup count and unrolled K and dense V loads."""

from pathlib import Path

from profiler.spec import Kernel, Schedule

_LAYOUT = "core/models/qwen4exp/layout.h"
_TILE = "kernels/shared/qwen-family/attn_xmx.h"


def _constraints(p: Schedule) -> list[str]:
    reasons = []
    # Two KV heads with sixteen slots each, eight slots per subgroup.
    if p["sg"] % 4:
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


def _apply(root: Path, p: Schedule) -> None:
    sg, k, v = p["sg"], p["k"], p["v"]
    layout = root / _LAYOUT
    header = _change(layout.read_text(), "#define Q_ATT_XMX_SG 16 ", f"#define Q_ATT_XMX_SG {sg} ")
    tile = root / _TILE
    body, sep, rest = tile.read_text().partition("if (whole[u]) {")
    dense, runs, tail = rest.partition("if (runs[u]) {")
    if not sep or not runs:
        raise ValueError("cannot isolate the dense V loop")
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


SPEC = Kernel(
    name="flash-next-attention",
    module="qwen4exp_attn",
    entry="p_attn_xmx",
    objects=(
        "core/CMakeFiles/engine_core.dir/models/qwen4exp/prompt.cpp.o",
        "core/tests/CMakeFiles/attn_test.dir/attn_test.cpp.o",
    ),
    axes={"sg": (4, 8, 16), "k": (2, 4, 8), "v": (1, 2, 4)},
    baseline={"sg": 16, "k": 4, "v": 2},
    constraints=_constraints,
    apply=_apply,
    screen=_screen,
)
