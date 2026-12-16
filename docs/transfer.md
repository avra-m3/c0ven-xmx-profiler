# Validate performance advice on an independent trace

A regime trial uses generated workloads. A trace describes an outside workload and
never changes the trial's search space, rankings or decisions. Use it to find the
shapes the profiler misses and to check whether measured preferences transfer.

## Freeze the advice

```sh
python3 transfer.py export /out/run/trials/search --out /out/model.json
python3 transfer.py recommend /out/model.json /out/trace.json --out /out/advice.json
python3 transfer.py validate /out/model.json /out/trace.json --out /out/validation.json
```

Export reads the completed regime decision, its ranks and the timing suite. Keep
these private artifacts intact. A trial with no confirmed schedule produces a
model that retains production and records any reserved, unmeasured holdout.
The reader checks schedule identities, digests and paired evidence for internal
consistency; an exported model is not signed. The resulting JSON contains no executable code.
Keep model files, traces and reports private.

The model applies only to its exact scope: architecture, chip, kernel, engine
revision and observed GPU identity and driver. Portability means the file needs
no engine, GPU, or run directory to query. It does not transfer performance
evidence to another device or software build. The receiving application owns
any dispatch decision and its validation.

## Trace format

Set `schema` to `1` and use the `scope` object from the model. Independently
verify that the trace really used that scope. Supply one entry per distinct
workload under `workloads`. Each entry has a `shape` object:

- Use the adapter's workload fields and units. Include the same execution
  controls, such as `residency` and `ring_slots`, as the sampled workloads.
  Unknown fields, missing fields and wrong types are rejected.
- Omit `regime` to let the model find a matching sampled regime. A supplied label
  limits matching to that regime. Changing the label does not change whether a
  workload is unseen.
- The fields `weight`, `working_set_bytes`, `reference_groups`, `weight_bytes`
  and `series` are annotations and do not identify a workload. The trace's frequency
  does not change any metric or recommendation.

For example, a dense trace request has this structure. Replace the scope with
the actual model scope.

```json
{
  "schema": 1,
  "scope": {
    "architecture": "xe2",
    "chip": "bmg-g21",
    "kernel": "gemm-f16",
    "revision": "revision-from-model",
    "gpu": {"device_id": 42, "ip": "20.1.0", "driver": "driver-from-model"}
  },
  "workloads": [
    {
      "shape": {
        "tokens": 96,
        "rows": 1024,
        "k": 2048,
        "band": 0,
        "mode": 0,
        "half": 0,
        "ring_slots": 1,
        "residency": "hot"
      }
    }
  ]
}
```

To score the recommendation, add an `observations` object to the workload. Its
keys are schedule IDs. Each observation has `gpu_ns`, an array of at least six
positive GPU durations in nanoseconds, and `instructions`, the lowercase SHA-256
of the native instruction stream through EOT using the profiler's ISA method.
Use separate, comparable samples under the same workload and execution conditions.
Include only numerically verified schedules, including production. Instruction
digests for schedules known to the model must match. A separately verified
schedule outside the search can be an oracle competitor; it cannot become a
recommendation. The importer checks format and consistency. It cannot attest
the device, numerical verification, or independence of external measurements.

## Read advice and validation

A `measured` result refers to an exact shape and execution context with a
confirmed regime winner. An `estimated` result refers to a workload whose
continuous dimensions are inside the observed ranges for one regime and context
with evidence in both suites. It suggests the confirmed candidate and cites the
ratio at the nearest sampled workload. Distance is the sum of axis distances
divided by the corresponding observed range (minimum denominator one).
Independent ranges are a coverage heuristic, not a prediction interval, and
the ratio does not establish a win on the queried shape.

Other results retain production. `no_confirmed_win` means the matching
evidence has no confirmed alternative. `outside_support` means no measured
point or sampled region applies. `ambiguous_support` means more than one
sampled region applies; the model does not break that tie.

Validation excludes workloads from either original suite, including reserved
holdout workloads, from its unseen statistics. The comparison set is the schedules observed in a trace workload,
not the complete search space. Score a row only when it includes production,
the recommended schedule and at least two distinct measured schedules. A hit
matches the smallest observed median. Regret is the selected median divided by
that minimum, minus one. Report coverage and score counts alongside median
regret, worst regret and hit rate. The policy stats count production fallbacks;
the estimate stats use only in-range predicted alternatives. Missing
measurements remain visible and yield null summaries when nothing is scored.
