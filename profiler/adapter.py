"""Contract for an XMX search, check and paired benchmark."""

from collections.abc import Callable, Iterable
from dataclasses import dataclass
from pathlib import Path

from profiler.offline import _digest
from profiler.regimes import RegimeAdapter
from profiler.spec import Kernel, Schedule, candidates


@dataclass(frozen=True)
class Work:
    """Estimated useful matrix FLOPs and logical bytes per launch at the named DPAS precision."""

    precision: str
    flops: int
    traffic: int


@dataclass(frozen=True)
class Adapter:
    """Bind a kernel to its private builds and measurements.

    modules lists all native dependencies of the check. configure edits a private
    source tree for the requested IP and control flag. verdict maps exit code and
    log to a check status. workloads lists shapes with a positive unit frequency.
    source renders the timing driver from pristine source; arguments encodes a
    schedule and ABBA round count. sources names files that invalidate saved
    proofs when changed. extra_sources are engine files relative to core/tests.
    check_arguments encodes any schedule-dependent launch arguments for the check.
    comparison_supported tests whether a schedule can launch from production host
    code in a staged comparison. None allows all schedules.
    regimes optionally provides hardware-relative timing suites and a driver.
    worker is an optional served comparison script. estimate models a workload in FLOPs
    and bytes for optional roofline analysis. Callbacks raise ValueError
    on incompatible input and propagate file errors.
    """

    kernel: Kernel
    modules: tuple[str, ...]
    configure: Callable[[Path, str, bool], None]
    verdict: Callable[[int, str], str]
    workloads: list[dict]
    source: Callable[[Path], str]
    arguments: Callable[[Schedule, int], list[str]]
    sources: tuple[Path, ...]
    extra_sources: tuple[str, ...] = ()
    worker: Path | None = None
    estimate: Callable[[dict], Work] | None = None
    check_arguments: Callable[[Schedule], list[str]] | None = None
    comparison_supported: Callable[[Schedule], bool] | None = None
    regimes: RegimeAdapter | None = None

    def fingerprint(self) -> str:
        """Hash this adapter's source inputs, including templates. Raise OSError if absent."""
        return _digest({str(i): p.read_bytes() for i, p in enumerate(self.sources)})


def register(adapters: Iterable[Adapter]) -> dict[str, Adapter]:
    """Index trusted adapters by name. Reject duplicates or incomplete contracts with ValueError."""
    result = {}
    for adapter in adapters:
        kernel = adapter.kernel
        if kernel.name in result:
            raise ValueError(f"duplicate kernel: {kernel.name}")
        if (
            kernel.module not in adapter.modules
            or not adapter.workloads
            or not adapter.sources
            or any(w.get("weight") != 1 for w in adapter.workloads)
            or next(candidates(kernel, []))["rejected"]
        ):
            raise ValueError(f"invalid adapter: {kernel.name}")
        result[kernel.name] = adapter
    return result
