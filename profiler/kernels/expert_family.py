"""Q4_K cached and streamed expert projections with partial and full assignment tiles."""

from pathlib import Path

from profiler.kernels import work
from profiler.kernels.native import Native, native


def _expert(gate: bool, file: bool) -> Native:
    entry = "moe_gate_up_t" if gate else "moe_down_t"
    module = "qgemm_q4_k" + ("_file" if file else "")
    line = (
        "const uint s = u % UNITS_PER_BLOCK;"
        if gate
        else "const uint ub = b0 * UNITS_PER_BLOCK + u, s = ub % UNITS_PER_BLOCK;"
    )
    cases = (
        ((11, 128, 256), (64, 512, 2048), (75, 512, 2560))
        if gate
        else ((11, 256, 256), (64, 2048, 512), (75, 2560, 512))
    )
    damage = (
        ("SWIGLU(g[m], v[m])", "-SWIGLU(g[m], v[m])")
        if gate
        else ("xmx_qgemm_write_tile(acc[i],", "xmx_qgemm_write_tile(-acc[i],")
    )
    return Native(
        name=f"moe-{'gate-up' if gate else 'down'}-q4-k-{'file' if file else 'runs'}",
        module=module,
        entry=entry,
        cl="kernels/quant/qgemm.cl",
        loop="  for (uint u = 0; u < units; u++) {\n    " + line,
        prefix="#if QTYPE == QT_Q4_K && " + ("" if file else "!") + "defined(LAYOUT_FILE)\n",
        suffix="#endif\n",
        damage=damage,
        fixture=Path(__file__).with_name("expert.cpp"),
        shapes=[{"assignments": t, "rows": n, "k": k} for t, n, k in cases],
        objects=("core/tests/CMakeFiles/qgemm_test.dir/qgemm_test.cpp.o",),
        extra_sources=("../load/runs.cpp",),
        family=Path(__file__),
        estimate=lambda shape: work.expert(shape, gate),
        defines=f"#define GATE {int(gate)}\n#define FILE_LAYOUT {int(file)}\n",
    )


ADAPTERS = [native(_expert(gate, file)) for gate in (True, False) for file in (False, True)]
