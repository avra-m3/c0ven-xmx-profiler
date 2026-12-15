# ADR-0008: register trusted kernel families

**Status:** accepted

A family exports adapters from a tracked `profiler/kernels/*_family.py` module. The registry rejects
duplicate names. A run can select an installed name but cannot supply code. The adapter owns the launch
contract, numerical oracle and negative control, timing driver, workload matrix and native dependencies.
It declares the sources that invalidate proofs. A served comparison needs an explicit worker.

The shared runners own compilation, artifact checks, device admission, repeated measurements and
ranking. A new family uses the same gates. A successful compilation alone never qualifies for ranking.
