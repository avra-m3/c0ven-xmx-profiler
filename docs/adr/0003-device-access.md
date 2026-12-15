# ADR-0003: separate compilation from device access

**Status:** accepted

A private build links the engine's numerical reference against the same schedule as the screened kernel.
The module must match the screen before a device can run it. A separate build deliberately changes the
kernel's arithmetic. It must fail the numerical comparison. The test inputs and tolerances stay unchanged.

The site supplies an executable that takes the shared device lock, checks admission and runs its arguments
under the lock. Kernel-only work can have a different memory budget from a model load. All work on the
same devices uses the same lock. The launcher owns the live resource guards.

A pass requires the expected device IP, native execution, a complete success report and a zero exit code.
A proof belongs to the tested artifacts. A skip, timeout or failure cannot supply a pass. A new attempt
invalidates prior success before launching the executable.
