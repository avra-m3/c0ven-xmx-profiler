# ADR-0002: screen isolated schedules against a production build

**Status:** accepted

The profiler reads a committed c0ven source tree. Each attempt has its own copy. The kernel description
applies a schedule there. The host and device compile against that same copy with the engine's build rules.

A separate normal build supplies the reference module. The baseline must leave the source bytes unchanged
and match the reference entry's instructions through the last end of thread, execution environment, target
and build options. Padding after the last end of thread can differ. A failed baseline stops the search.

A schedule ID names a kernel and parameter values. Two schedules with identical instructions can require
different launches. Each keeps its own result. A run manifest binds those results to specific build inputs.
A completed result becomes visible by atomic rename. An interrupted attempt cannot supply a cached build.

Each kernel sets its own rejection rules. Absent metadata stays unknown. A static screen cannot establish
numerical correctness or speed.
