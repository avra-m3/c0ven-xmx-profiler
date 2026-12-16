# ADR-0012: separate profiling advice from outside observations

**Status:** accepted

A portable advisory model records the timing scope and the per-regime choices
confirmed by disjoint workload suites. The model retains production outside
its measured support and does not extrapolate. An inside-range estimate is
advice, not measured evidence for that workload. A consuming application
validates any dispatch change independently.

An external trace never changes the search or the model. Evaluate coverage and
regret on trace workloads absent from both suites. The oracle is the best
schedule observed for that workload. Report missing comparisons separately
from successful predictions. Trace files cannot supply code.
