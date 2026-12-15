"""Bind the attention schedules to their shared reference and paired timing driver."""

from functools import partial
from pathlib import Path

from profiler.adapter import Adapter
from profiler.kernels import attention, attention_test, attention_timing, work

_HERE = Path(__file__).parent
ADAPTERS = [
    Adapter(
        kernel=kernel,
        estimate=partial(work.attention, flash=kernel == attention.FLASH),
        modules=attention_test.MODULES,
        configure=partial(attention_test.configure, spec=kernel),
        verdict=partial(attention_test.verdict, spec=kernel),
        workloads=attention_timing.WORKLOADS,
        source=partial(attention_timing.source, kernel=kernel),
        arguments=attention_timing.arguments,
        sources=(
            *tuple(Path(m.__file__) for m in (attention, attention_test, attention_timing)),
            Path(__file__),
            _HERE / "attention_bench.cpp",
        ),
        worker=_HERE / "attention_model.py",
    )
    for kernel in attention.KERNELS.values()
]
