"""Long prompt tails on one partition of a two-card launch."""

from dataclasses import replace
from functools import partial
from pathlib import Path

from profiler.adapter import Adapter
from profiler.kernels import attention_family, attention_test, attention_timing
from profiler.kernels.native import Native, native
from profiler.kernels.qwen4_family import _FLASH_INDEX, _INDEX
from profiler.kernels.tiles_family import _index

_ENDS = (255_000, 524_288, 1_000_000, 1_048_576)
_CASES = tuple((end - 256, 256, 256, 2) for end in _ENDS)


def _attention(base: Adapter) -> Adapter:
    spec = base.kernel
    return replace(
        base,
        kernel=replace(spec, name=spec.name + "-long"),
        configure=partial(attention_test.configure, spec=spec, long_context=True),
        verdict=partial(attention_test.verdict, spec=spec, long_context=True),
        workloads=[{"position": p, "rows": n, "bucket": b, "cards": c, "weight": 1} for p, n, b, c in _CASES],
        arguments=partial(attention_timing.arguments, cases=_CASES),
        sources=(*base.sources, Path(__file__)),
        worker=None,
    )


def _scores(spec: Native, tiles: bool) -> Adapter:
    make = _index if tiles else native
    # Check the last partial row at the largest stride without a full prompt's CPU dot products.
    check = make(replace(spec, shapes=[*spec.shapes, {"rows": 1, "position": _ENDS[-1] - 1, "cards": 2}]))
    timing = make(replace(spec, shapes=[{"rows": 64, "position": end - 64, "cards": 2} for end in _ENDS]))
    return replace(
        check,
        kernel=replace(check.kernel, name=check.kernel.name + "-long"),
        workloads=timing.workloads,
        source=timing.source,
        sources=(*check.sources, Path(__file__)),
    )


ADAPTERS = [
    *(_attention(base) for base in attention_family.ADAPTERS),
    *(_scores(spec, tiles) for spec in (_INDEX, _FLASH_INDEX) for tiles in (False, True)),
]
