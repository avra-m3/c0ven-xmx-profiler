# ADR-0006: run served comparisons under full model admission

**Status:** accepted

Preparing a comparison never starts an engine. Validation is a separate explicit command. Its launcher
owns admission for a complete model, the shared device lock and live memory guards. It runs one fresh
server at a time. The engine's ordinary memory planning cap excludes reserved pages. The worker rejects
a partial arena allocation or a streamed KV allocation that does not match the reserved budget.

The same deterministic prompts run on both arms. Request hashes, token counts and finish reasons must
match. Compare the server's prompt duration with the client's first-token latency and decode rate. The
report gives medians and ranges for complete ABBA blocks. An exploratory comparison stays exploratory.
A result never changes the production configuration.
