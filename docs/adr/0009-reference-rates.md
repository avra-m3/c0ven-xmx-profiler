# ADR-0009: measure reference rates on the timing device

**Status:** accepted

GPU event times for independent DPAS chains give an empirical rate for each input precision.
A device copy gives a transfer rate. Both probes use the timing launcher's admission rules and the
[paired clock](0004-kernel-timing.md). A probe must produce the expected output. Reject a relative
median absolute deviation above 5% as unstable. Check the native compute entries for SIMD16,
DPAS and spills before measurement.

The kernel adapter estimates useful work and logical bytes for one workload. The larger of the two
estimated durations sets the roofline model's limit. The report keeps fractions above one visible:
cache reuse, estimated work and probe efficiency can all affect them. These estimates neither identify
a hardware stall nor change a schedule's rank.

A report requires the same build manifest, numerical proof, GPU device ID, IP, driver and timer
frequency as the trial. A model key does not identify an individual board. The launcher must select
the same physical device and operating conditions for both measurements.
