"""Quantised expert products in cached and file layout."""

from pathlib import Path

from profiler.kernels import work
from profiler.kernels.native import Native, native

# Encoded bytes per 256 values. The fixture checks these against shared/quant.h.
_BYTES = {
    "q2_0": 72,
    "q4_0": 144,
    "q5_0": 176,
    "q5_1": 192,
    "q8_0": 272,
    "q2_k": 84,
    "q3_k": 110,
    "q4_k": 144,
    "q5_k": 176,
    "q6_k": 210,
    "iq1_s": 50,
    "iq1_m": 56,
    "iq2_xxs": 66,
    "iq2_xs": 74,
    "iq2_s": 82,
    "iq3_xxs": 98,
    "iq3_s": 110,
    "iq4_xs": 136,
    "iq4_nl": 144,
}


def _expert(kind: str, gate: bool, file: bool, wide: bool = False) -> Native:
    entry = "moe_gate_up_t" if gate else "moe_down_t"
    module = "qgemm_" + kind + ("_file" if file else "") + ("_wide" if wide else "")
    width = 160 if wide else 64
    quant = "QT_" + kind.upper()
    line = (
        "const uint s = u % UNITS_PER_BLOCK;"
        if gate
        else "const uint ub = b0 * UNITS_PER_BLOCK + u, s = ub % UNITS_PER_BLOCK;"
    )
    if kind not in ("q4_k", "q5_k", "q6_k"):
        line = "xmx_a_t a[2][MT];\n    XMX_QGEMM_LOAD_A(u, " + ("X," if gate else "Hin,")
    cases = (
        ((11, 128, 256), (64, 512, 2048), (75, 512, 2560), (83, 320, 2560))
        if gate
        else ((11, 256, 256), (64, 2048, 512), (75, 2560, 512), (83, 2560, 512))
    )
    damage = (
        ("SWIGLU(g[m], v[m])", "-SWIGLU(g[m], v[m])")
        if gate
        else ("xmx_qgemm_write_tile(acc[i],", "xmx_qgemm_write_tile(-acc[i],")
    )
    layout = "file" if file else "runs"
    return Native(
        name=f"moe-{'gate-up' if gate else 'down'}-{kind.replace('_', '-')}-{layout}" + ("-wide" if wide else ""),
        module=module,
        entry=entry,
        cl="kernels/quant/qgemm.cl",
        loop="  for (uint u = 0; u < units; u++) {\n    " + line,
        prefix=f"#if QTYPE == {quant} && QG_WIDTH == {width} && " + ("" if file else "!") + "defined(LAYOUT_FILE)\n",
        suffix="#endif\n",
        damage=damage,
        fixture=Path(__file__).with_name("expert.cpp"),
        shapes=[
            {"assignments": t, "rows": 320 if wide else n, "k": k, "experts": 3 if t == 83 else 1} for t, n, k in cases
        ],
        objects=("core/tests/CMakeFiles/qgemm_test.dir/qgemm_test.cpp.o",),
        extra_sources=("../load/runs.cpp", "../load/codebooks.cpp"),
        family=Path(__file__),
        estimate=lambda shape: work.expert(shape, gate, _BYTES[kind]),
        defines=(
            f"#define GATE {int(gate)}\n#define FILE_LAYOUT {int(file)}\n"
            f"#define WEIGHT_TYPE {quant}\n#define GROUP_WIDTH {width}u\n#define BLOCK_COST {_BYTES[kind]}u\n"
        ),
        factors=(0, 1, 2, 4, 6, 8, 10, 12, 16),
    )


ADAPTERS = [native(_expert(kind, gate, file)) for kind in _BYTES for gate in (True, False) for file in (False, True)]
ADAPTERS.extend(
    native(_expert(kind, True, file, True))
    for kind, file in (("iq2_s", False), ("iq2_s", True), ("iq3_s", False), ("iq3_xxs", False))
)
