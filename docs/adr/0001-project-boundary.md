# ADR-0001: keep the profiler separate from the engine

**Status:** accepted

[c0ven's working rules](https://github.com/avra-m3/c0ven/blob/main/docs/adr/0014-how-work-is-done.md)
exclude measurement-only code from the engine. This repository holds reusable development tools.
It has no role in engine startup or dispatch. One-off probes, generated source trees and run data stay private.

Work is planned in GitHub issues. Decisions are immutable. Check new records against all earlier ones and
mark conflicts with a link to the superseding record. The README covers use. Reference pages live in
`docs/` and decisions in `docs/adr/`.

The command lives in `tune.py`, reusable code in `profiler/`, kernel descriptions in `profiler/kernels/`
and tests in `tests/`. Only kernel descriptions know model layouts and schedule constraints.

`VERSION` holds MAJOR.MINOR.PATCH. While major is zero, changes to the command line, public API or result
format raise the minor number. Other changes raise the patch number. Each change set raises the version in
a separate commit. The version check compares pull requests with the tip of their base branch.
