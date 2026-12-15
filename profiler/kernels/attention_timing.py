"""Flash-Next single-dispatch workloads and native timing adapter."""

from pathlib import Path

from profiler.kernels.flash_next_attention import SPEC, _change

# Position, active rows, recorded bucket, head partitions. One dispatch per case.
_CASES = (
    (0, 64, 64, 2),
    (0, 1024, 1024, 2),
    (0, 4096, 4096, 2),
    (26112, 4352, 4352, 2),
    (30464, 2304, 4096, 2),
    (32000, 127, 128, 2),
    (0, 512, 512, 1),
    (30720, 1023, 1024, 1),
)
KERNEL = SPEC
WORKLOADS = [
    {"position": pos, "rows": rows, "bucket": bucket, "cards": cards, "weight": 1}
    for pos, rows, bucket, cards in _CASES
]


def arguments(params: dict, rounds: int) -> list[str]:
    """Encode subgroup count, ABBA rounds and the fixed workload matrix for the harness."""
    return [str(params["sg"]), str(rounds), *(str(value) for case in _CASES for value in case)]


def source(root: Path) -> str:
    """Render the timing driver from the production input generator under root. Reject drift."""
    test = (root / "core/tests/attn_test.cpp").read_text()
    start = test.index("    const uint32_t pos0 = cs.pos0")
    stop = test.index("    // The reference.", start)
    template = Path(__file__).with_name("attention_bench.cpp").read_text()
    return _change(template, "    // INPUTS_FROM_REFERENCE", test[start:stop])
