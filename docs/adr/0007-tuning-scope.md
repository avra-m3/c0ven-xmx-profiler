# ADR-0007: scope schedule reuse to the evidence

**Status:** accepted

An architecture limits the available kernels and schedule rules. Each kernel describes its own layout.
Qwen4 and Flash-Next share an Xe2 attention tile but use different query head layouts. A schedule
changes the selected model's dispatch, numerical test launch and tile only.

A chip is an offline compiler target. A trial can supply a shortlist of parameters for the same kernel
and chip. A new search includes production and repeats the build, numerical checks and timing. It
inherits no passes, rankings or winners.

A timing result belongs to the observed GPU device ID, IP and driver, the engine revision and the
kernel. The device ID identifies the GPU model, not a physical board. A shape includes starting
position, active rows, recorded bucket and head partition count. Frequency affects the aggregate only.

For each shape, repeat the fastest stable candidate that beats the paired baseline by more than
[the workload noise allowance](0004-kernel-timing.md). Include these candidates alongside the aggregate
shortlist. For that shape, report the fastest repeat candidate that clears the same test in both trials.
Without one, retain production. A local win cannot override the aggregate regression checks or authorize
a model comparison. The profiler does not install dispatch rules.
