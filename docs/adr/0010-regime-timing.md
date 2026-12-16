# ADR-0010: rank schedules within execution regimes

**Status:** accepted

Fixed correctness fixtures exercise numerical boundaries. Their timings do not establish which
schedule is appropriate across a range of inputs. Use hardware-relative workload suites for
that question. A kernel adapter provides its legal shape space and builds the timing cases. The
tool records the hardware assumptions, shapes, buffer rotation, and cases it cannot represent.
The labels describe workload inputs. They do not assert device occupancy or cache behaviour.

Keep numerical checks, exploration and holdout distinct. Select candidates within each regime
and buffer policy. The holdout changes shape coordinates without changing the question that
the regime poses. Return conditional results, without a default across the whole space.

The optional regime mode extends [ADR-0004](0004-kernel-timing.md). Rotate through pre-recorded
command list pairs for the selected buffer policy, and warm each pair before recording. Keep the
same numerical admission, timestamp and interleaving rules. Instead of a weighted nomination,
use each case's paired block speedups. Admit a candidate only if all blocks exceed the
per-case noise allowance and maximum observed self-comparison drift. Confirm with the
same rule on the holdout shapes without reranking the local shortlists. Only schedules chosen
in a group can qualify for that group, even when they were also timed in another group.
Fixed-shape timing retains its weighted rule.
