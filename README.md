# c0ven XMX profiler

XMX schedule search for [c0ven](https://github.com/avra-m3/c0ven) on Intel Xe2.
The profiler builds the engine's kernels and matching host objects in private directories.
Enumeration and compilation need no GPU. The numerical checks need a GPU but no model files.

## Enumerate schedules

Use Python 3.12 or later. The profiler uses the standard library.

```sh
python3 tune.py qwen4-attention --plan
python3 tune.py flash-next-attention --plan
```

Each line is one JSON object. Qwen4-35B-A3B has 16 query heads and eight slots per KV head.
Flash-Next has 24 query heads and 16 slots per KV head. Qwen4 has 128 schedules and Flash-Next has 64 before filtering:

| Parameter | Values | Unit |
| --- | --- | --- |
| `sg` | 2 to 16 by 2 (Qwen4), 4 to 16 by 4 (Flash-Next) | SIMD16 subgroups per work-group |
| `k` | 2, 4, 8, 16 | 16-dimension K reads per batch |
| `v` | 1, 2, 4, 8 | 32-dimension V reads per dense batch |

The production schedule comes first, once. To select schedules, pass `--candidates cases.json` to either
mode. The file holds a JSON array, for example `[{"sg":8,"k":2,"v":4}]`. An empty array selects only
production. A row outside the supported values gets a rejection reason. Missing or extra keys and
non-integer values are input errors.

## Fixed-launch kernels

These kernels keep the production launch. `unroll` is 0 for the original source, 1 to request no compiler
unrolling, or 2, 4, 6 or 8 to expand successive iterations with a tail check. Expert products also accept 10, 12 and 16.
Vision adds 5, 7, 9, 10 and 12. Flash-Next adds a longer index case and a larger image case. The compiler may emit the
same instructions for different schedules. The screen requires SIMD16, a GRF allocation,
DPAS and no reported spills or private memory. The check and paired driver use the same seeded
inputs in device memory. Only the check reads results back for comparison. These families have no
served worker.

| Kernel name | Native module | Operation |
| --- | --- | --- |
| `moe-gate-up-TYPE-runs`, `moe-down-TYPE-runs` | `qgemm_TYPE` | Cached fused gate/up or down |
| `moe-gate-up-TYPE-file`, `moe-down-TYPE-file` | `qgemm_TYPE_file` | File-layout fused gate/up or down |
| `moe-gate-up-TYPE-{runs,file}-wide` | Append `_wide` | Gate/up with 160 work-items |
| `gemm-f16`, `gemm-bf16` | `gemm_f16`, `gemm_bf16` | Dense products |
| `gemm-bf16-t4n1`, `gemm-bf16-t4n2`, `gemm-bf16-t4n2s9`, `gemm-bf16-t4n2s11` | `gemm_bf16_t4n1`, `gemm_bf16_t4n2`, `gemm_bf16_t4n2s9`, `gemm_bf16_t4n2s11` | Short BF16 tiles |
| `flash-next-index-score` | `qwen4exp_attn` | Prompt block scores, `p_idx_score_xmx` |
| `flash-next-vision-attention` | `qwen4exp_vision_attn` | Image attention, `v_attn` |
| `qwen4-index-score` | `qwen4_35b_attn` | Prompt block scores, `p_idx_score_xmx` |
| `qwen4-gdn-{wy,state,intra}` | `qwen4_35b_gdn_chunk` | TF32 preparation, recurrence and intra-chunk output |
| `flash-next-gdn-{wy,state,intra}` | `qwen4exp_gdn_chunk` | FP16 preparation, recurrence and intra-chunk output |
| `qwen4-vision-attention` | `qwen4_35b_vision_attn` | Image attention, `v_attn` |

[Qwen4 and Flash-Next fixtures](profiler/kernels/qwen4_family.py) check scores against split high/low products,
including the causal boundary. The Gated DeltaNet reference solves each triangular system in double
precision and checks transposed keys and decay factors. State tests start with nonzero state, check deltas, inter-chunk outputs and final state, and restore
both mutable inputs before each timed dispatch. The recurrence loop has at most four iterations;
its explicit factors are 2, 3 and 4. Intra tests check the causal product, normalisation and gate.
Each stage uses independent synthetic inputs. Timing excludes input restoration. The vision
reference uses unpadded dimensions for softmax and the value product. Controls negate the score, beta, state decay or output.

[Decode shapes](profiler/kernels/decode_family.py) cover eight- and sixteen-row builds.
Use `common-mv-xmx-bf16` or `common-r8-mv-xmx-bf16` for split K, partial rows and post-activation
outputs. For fused stream mixing append `-hc-up-mix-xmx` to `qwen4-35b`, `qwen4exp` or
`qwen4exp-e256`, with optional `-r8` before the suffix. Replace hyphens in the prefix with
underscores for the native module. The check compares float outputs to double-precision products,
then checks BF16 rounding and the fused output's quantised values and scales.

### Verification windows

For engine trees with the shared `qwen-family/hc_decode.h` and the 64-element narrow BF16 loop,
append `-verify` to a narrow decode name. The [verification adapters](profiler/kernels/verification_family.py)
run each projection with one through eight live rows. One row is the anchor. Eight rows include seven predictions.

```sh
python3 tune.py common-r8-mv-xmx-bf16-verify --plan
python3 tune.py qwen4-35b-r8-hc-up-mix-xmx-verify --plan
python3 tune.py qwen4exp-r8-hc-up-mix-xmx-verify --plan
```

For `common_r8`, `split=0` keeps each shape's production K split. The alternatives use 1, 2, 4, 8 or 16
subgroups of 16 lanes. The checker changes both the split argument and the group size. Timing keeps
the production launch in the first arm. A nonzero split needs a matching engine launch and cannot
be staged by the comparison tool. Changing reduction order can affect rounding. Check model outputs
before using a kernel result. The fused mixer keeps its 128-lane launch and varies loop expansion only.

### Other fixed launches

[Dense shapes](profiler/kernels/dense_family.py) cover partial tiles, banded traversal,
float and half outputs, SiLU and sigmoid.
The reference takes a double-precision dot product of the rounded inputs. The change applies to the
K loop of the selected module. Each tile uses its own production launch and baseline. The control negates the result.

[Expert shapes](profiler/kernels/expert_family.py) use each of the 19 weight formats in both layouts.
Spell the type in lowercase, with hyphens for the CLI and underscores for the module. Wide gate/up
accepts iq2-s in either layout and iq3-s and iq3-xxs in runs layout. Wide down is outside dispatch.
The fixtures cover partial and full tiles and a skewed three-expert case with reversed slots.
Each expert has a separate error bound against ggml dequantisation and double-precision products
with SwiGLU for gate/up. The control negates the output. File layout uses synthetic blocks.
For example:

```sh
python3 tune.py moe-gate-up-q4-k-runs --plan
```

For each module, build `kernel_<module>` and pass `<module>.bin` as the independent baseline.

## Compare tiles

Append `-tiles` to a default GEMM, index, vision or non-wide expert name. For example:

```sh
python3 tune.py gemm-bf16-tiles --plan
```

These searches cross `unroll` with a categorical `tile` index starting at 0 for production.
Both arms see the same buffers. Checks launch the selected tile. Timing keeps the production
grid for arm 0 and uses the selected grid for arm 1. The launch is part of dispatch identity.
Tile numbers have no numeric search edges.

| Family | Tiles in index order |
| --- | --- |
| GEMM | Columns × tokens × work-items: 128×64×64, 64×32×64, 128×32×64, 288×32×144, 352×32×176. Short tiles use the compiler's default register mode. |
| Expert gate/up | 64, 32, 160 work-items at 320 rows |
| Expert down | 64, 32, 128 work-items at 2560 rows |
| Index | Rows 16 then 8, each with 2 then 1 block batches, each with 64, 32 then 128 work-items |
| Vision | 16, 32, 64, 128 work-items, one group of 16 queries per subgroup |

The native reference module is the same as for the name without `-tiles`. Each search compares
against its own production launch, not against a winner from another search. Multiple searches
of one module and entry count once for coverage.

Nonzero tiles change the launch in the kernel harness only. The engine comparison commands
reject these schedules because the engine still uses production launch dimensions.
Tile 0 can enter an engine comparison with an unroll change.

## Build and screen

Use a clean, trusted c0ven Git clone at the revision to compare. The example uses
[cdd110e](https://github.com/avra-m3/c0ven/tree/cdd110e18c443495d4c58dabd23c7290b00a68fa).
Build its `engine` image, not its serving image. Run from the profiler directory on Linux x86-64.
The output mount must be writable by the image user (UID 1000).

```sh
engine=$(cd ../c0ven && pwd)
out=$(mktemp -d)
docker build --target engine -t xmx-engine "$engine"
docker run --rm -it --network none \
  -v "$engine:/src:ro" -v "$PWD:/profiler:ro" -v "$out:/out" \
  -w /profiler xmx-engine bash
```

Inside the container, make the independent reference build and start the sweep:

```sh
cmake -GNinja -S /src -B /out/base -DENGINE_WERROR=ON -DCMAKE_BUILD_TYPE=Release \
  -DENGINE_CPU_LEVELS=x64 -DENGINE_AOT_DEVICES=bmg-g21
ninja -C /out/base kernel_qwen4_35b_attn
python3 tune.py qwen4-attention --offline --source /src --device bmg-g21 \
  --baseline /out/base/kernels/20.1.0/qwen4_35b_attn.bin --out /out/run
```

For Flash-Next, use `kernel_qwen4exp_attn`, `flash-next-attention` and `qwen4exp_attn.bin`.
For `bmg-g31`, change both device arguments and use `20.2.0` in the module path. The profiler reads
committed files at `HEAD` or `--revision REV`. It ignores local edits. Use the same revision for the image,
reference and sweep. The build checks the pinned compiler packages against the source Dockerfile.

Use a new output directory outside the engine checkout. To continue, repeat the profiler command with
`--resume`. Keep the inputs and mount paths fixed. Only one process should write a run. `--jobs N` allows
up to N candidate builds at once after the baseline passes.

## Read a run

`manifest.json` records the source commit, build inputs, target, reference hash and candidate list.
`candidates.jsonl` and standard output give the results in plan order. Each schedule's `<id>/result.json`
points to its attempt directory. Inspect `build.log` for commands and diagnostics, `isa/` for disassembly,
`src/` for the matched sources and `build/` for native modules and host objects. Keep run files private.

- `screened`: the static checks passed and the dispatch and numerical test translation units compiled.
  No test executable ran. This gives no evidence of accuracy or speed.
- `rejected`: see `rejected` for the constraint or ISA checks that failed.
- `error`: the attempt failed. Resume retries errors, unfinished builds and missing or changed artifacts.

The command exits nonzero on setup errors, a failed production baseline or a build error. An ordinary
schedule rejection does not fail the run. Memory sizes are bytes. A missing field is `null`.
Both attention kernels reject incorrect launch dimensions, SIMD or SLM, missing GRF allocation, reported private
memory or spills, and code without DPAS. DPAS counts are static. Instruction hashes include all paths
through the last end of thread.

## Check numerical correctness

Use a trusted, complete offline run. In the engine build image:

```sh
python3 hardware.py prepare /out/run
```

For attention this links c0ven's `attn_test.cpp` cases and both native attention modules in each schedule's own
build tree. The tool verifies the saved baseline source, compiler and entry ISA. The negative control
reverses the sign of the selected kernel’s output in a separate build. It leaves the reference untouched.

On the machine that manages exclusive device access:

```sh
python3 hardware.py check /out/run --launcher /path/to/launcher
```

Both commands accept `--baseline-only` for production and the control. Keep absolute paths the same
at build and execution. The launcher receives an argument vector starting with GNU `timeout`. It must
acquire the shared GPU lock, apply local resource guards, run the arguments without shell interpolation
in the engine environment and return the process status and output. Use a model-free admission policy
for this command. It needs no model files. The default `--timeout 300` counts seconds after admission.

Every schedule keeps its offline result. For the same instructions through the last end of thread,
execution environment and launch arguments, only the first screened schedule proceeds to checks
and timing. Production takes precedence. `prepare` writes the other IDs and their representative IDs
to `aliases.json`. These IDs have no numerical or timing result of their own.

Each prepared schedule has a `prepared.json` build record and a `correctness.json` result with the log location.
The control has its own directory, `negative-control/`. Intact builds are reusable. Checks stop on an unexpected result.
To continue after an interruption, repeat `check` with `--resume`. Production and the control
run again. A candidate pass is reusable only for the same build, device IP and ID, launcher bytes
and timeout, with its original log intact. Without this flag every check runs again.

For checks, timing and calibration, the launcher reserves exit 75 for denied admission and 76 for a
live guard stop. Return these only for resource stops. Other failures keep their process status.
The profiler never retries automatically.

| Result | Meaning |
| --- | --- |
| `PASS` | All reference cases passed on the requested native target |
| `NUMERICAL_FAILURE` | Tolerance or output guard failed. Expected only for the control |
| `BUILD_FAILURE` | Compilation, link or module verification failed |
| `ADMISSION_DENIED` | The launcher refused to start the test |
| `GUARD_STOP` | A live resource guard stopped the test |
| `DEVICE_FAILURE` | Wrong device, launcher error, incomplete test output or other execution error |
| `TIMEOUT` | The command timed out or was killed |
| `SKIPPED` | No completed check, including test exit 77 |

## Measure kernel time

After all checks pass, build the timing driver in the engine image. Run the second command with the same
exclusive, model-free launcher as the numerical tests. Each comparison takes the lock separately.

```sh
python3 benchmark.py build /out/run
python3 benchmark.py measure /out/run --launcher /path/to/launcher --trial search
```

The attention driver times one card's share of a launch. It reuses the numerical test's seeded input generator.
It records the launch for the chunk bucket, with the active row count in the engine's prompt plan.
The [workload matrix](profiler/kernels/attention_timing.py) covers dense, mixed and sparse rows, partial
groups and one- and two-card head partitions. The matrix uses the engine's chunk sizes and positions
for short prompts and prompts up to 32K tokens. It does not time communication between cards.

### Long prompts

Append `-long` to `qwen4-attention`, `flash-next-attention`, or either model's `index-score` or
`index-score-tiles` name at enumeration and offline build time. Use a fresh run directory and the
same independent baseline module as the original kernel. For example:

```sh
python3 tune.py qwen4-attention-long --plan
python3 tune.py flash-next-index-score-tiles-long --plan
```

The four timing cases end at 255,000, 524,288, 1,000,000 and 1,048,576 tokens, in that order.
Each times one card's share of a two-card prompt. Attention processes the last 256 queries against
the full-length KV buffers with the reference generator's sparse selections. Index scoring processes
the last 64 queries against the card's pooled keys. The reference checks add a final attention
chunk or one index row at the largest context. Allow room for the host and device buffers and
input generation in the launcher's timeout. These adapters have no served worker.

### Rank a trial

All workloads have equal weight by default. Pass `--weights` followed by one positive frequency per
case in matrix order if observed frequencies are available. `--rounds` sets the number of ABBA blocks
after warmup. `--confirm` caps the aggregate shortlist. The repeat also includes the fastest qualifying
candidate for each shape. If neither test finds a candidate, the fastest alternative gets a second
comparison for exploration only.

Each trial under `trials/` has `inputs.json`, one log and raw JSON file per schedule, and `ranking.json`.
The same ranks and workload medians are in `ranking.csv`. A blank resource field means unknown.
Samples use nanoseconds. Arm 0 is production. Arm 1 is the candidate. The production row compares the
baseline with itself. Per-workload ranks use speedup against the paired baseline. Aggregate ranks and
flags follow the [timing rules](docs/adr/0004-kernel-timing.md). The repeat trial has a `_repeat` suffix.
A null nominee in `decision.json` means retain production across the workload mix. A shape can still
have a winner. A shape winner beat production in both trials. The trials do not compare every
candidate directly with every other candidate. `search_edges` lists winning IDs at the low or high
end of a parameter varied in the first timed trial. `compiler_policies` identifies compiler-default and
disabled unrolling separately. Only explicit expansions count towards the numeric bounds for each tile. Check rejected schedules and their memory use
before extending that range. Nomination does not install a kernel.

The decision's `coverage` counts legal grid points and those not requested. Match `planned_not_timed`
IDs to `aliases.json` and the screen rejections. Zero `independent_alternatives` makes the trial
inconclusive. Compare the `instructions` hashes across trials to find shared instruction streams.
Identical code can have different launches or workloads. A full grid is not proof of optimality.

After interruption, repeat the command with `--resume` in the same environment. The profiler repeats
the production self-comparison and checks the device and driver before accepting saved pairs. A new
experiment needs a new trial name. Keep timing logs private.


### Measure across execution regimes

Dense FP16 and BF16 adapters, including their tile searches, have an opt-in regime suite. Run the
same offline and numerical checks, then build a different timing driver:

```sh
python3 benchmark.py build /out/run --regimes --l2-bytes 16777216 --parallel-groups 128
python3 benchmark.py measure /out/run --launcher /path/to/launcher --trial regimes
```

Supply the target's L2 capacity and an estimated independent work-group budget. The numbers above
are illustrative inputs. They size the workload grid and buffer sets; they are not measurements
of achieved occupancy or cache behaviour. Other adapters reject `--regimes` until they implement
a regime suite. Omit these build options for the legacy timing workload. The selected driver
and both case lists are recorded in `timing.json`.

The timing shapes are separate from the numerical checks and from any model's tensor sizes.
Small grids, many tiles, wide weight matrices and partial tiles exercise different reuse and
parallelism. For each shape the driver times repeated buffers, rotating input and output buffers,
and a shared weight operand with rotating activations and outputs. Rotating sets have more than
twice the declared L2 capacity in logical bytes. This does not guarantee a cache miss or residency.
`coverage_gaps` lists buffer sets outside the allocation budget and weight footprints clipped by
dimension limits. A wide-weights case is omitted if its weights fit within the declared L2.

`--confirm` limits survivors per regime and residency, not across the full suite. A survivor must
beat its paired baseline in every recorded ABBA block after the noise allowance, including the
observed baseline self-comparison drift. These ranges describe the measured blocks and are not
confidence intervals. The holdout driver uses disjoint shapes and writes `<trial>_holdout` if any
alternatives qualify. Holdout confirms or rejects each group's shortlist in exploration order.
Timing a schedule for one group does not make it eligible in another. A null local winner is inconclusive;
keep the baseline for that regime. Results have no global nominee and do not accept `--weights`.
`decision.json` lists local decisions and missing coverage. Measured wins are scoped to the
tested cases, device and build. They are not evidence of a served speedup.

See [ADR-0010](docs/adr/0010-regime-timing.md) for the distinction from fixed-shape timing.

### Limit exploration to a timing budget

`benchmark.py measure --budget N` takes a regime build and times at most N distinct alternatives.
Compile, screen and check the candidate pool before measuring. This option does not limit those steps or
the separate disjoint holdout. Production runs against itself in every batch. Start a fresh trial; budgeted
search does not resume.

The search first spreads candidates across the ordered schedule axes. Later batches alternate wider
coverage with neighbours of leaders from different regime and residency groups. A neighbour changes
one or more legal axis values. Both selection and the final shortlist can retain a schedule that wins
locally and loses elsewhere. The budget describes measured coverage, not optimality.

`adaptive.json` lists the measured batches, why each candidate entered, and which eligible candidates
remain untimed. Each batch has its own paired timing logs. The exploration ranking pools speedups
relative to each candidate's own paired production runs. Holdout remains independent of the search.

### Read performance diagnostics

`crossovers.json` brackets a switch between production and a candidate at adjacent sampled sizes on
one axis with the other conditions fixed. It requires an empirical win at one endpoint and a regression
at the other. It neither interpolates a dispatch threshold nor identifies a global optimum. Empty brackets
mean no such switch was observed. Exploration and holdout brackets are reported separately. In the dense token sweep, each sampled
scale has its own local shortlist. The crossover uses the series to compare neighbouring scales
without requiring the same candidate to win at every scale.

`diagnostics.json` separates timestamp measurements, static binary metadata and logical work estimates.
Bytes per second uses logical tensor bytes, not measured DRAM traffic. Cache hits, active work-groups
and stall reasons are unavailable. `--calibrated-diagnostics` requires matching recorded reference
rates and reports a compute or memory limit from the roofline model. The model is an estimate.

The dense producer-consumer context uses a device copy to write the weight operand before each
consumer launch. Both arms get the same data dependency. Consumer times exclude the producer.
The context probes recently written data; it does not measure a real application's full pipeline.

## Measure performance limits

Build from a screened run in the engine image. After the numerical checks, measure under the same
exclusive, model-free launcher as the timing trial. Keep the physical device and power settings fixed.
Analyze the first trial after its ranking is available.

```sh
python3 calibrate.py build /out/run
python3 calibrate.py measure /out/run --launcher /path/to/launcher
python3 calibrate.py analyze /out/run --trial search
```

The [probes](profiler/kernels/calibration.cpp) measure FP16, BF16 and TF32 matrix operations and a
streaming copy. The copy uses two 128 MiB device buffers and two 128 MiB host vectors. Count both
reads and writes. Allow for runtime overhead as well. The build needs no card. Measurement checks
the output and writes `calibration.json` with private log and build fingerprints. The default is nine
recorded ABBA blocks per probe. Use `--rounds` for 3 to 100 blocks or `--timeout` for seconds after
admission. Rebuilding or rerunning the checks invalidates the old calibration.

`trials/<trial>/roofline.json` gives the rate in FLOPs/ns or bytes/ns and the median GPU duration
for each schedule and shape. [Work estimates](profiler/kernels/work.py) count two FLOPs per useful
multiply-add and one transfer per logical tensor element. They omit cache effects, scalar operations,
metadata and extra work on padding. For sparse attention the estimated KV footprint uses the smaller
of the sequence length and the total selected positions.

Divide the estimated work by each measured rate. The larger time sets `model_limit`: `compute` or
`memory`. Each fraction divides one estimated time by the measured kernel duration. A fraction above
one gives `above_reference`. A kernel well below both rates may warrant inspection of the ISA or
a hardware trace. These are [empirical comparisons](docs/adr/0009-reference-rates.md), not hardware
counter readings or a proof of optimality.

## Reuse a search

The [tuning scope](docs/adr/0007-tuning-scope.md) separates three kinds of information:

| Level | Result | Use |
| --- | --- | --- |
| Architecture | Xe2 kernel rules | Enumerate legal schedules |
| Chip | `chip-hints.json` | Retest the shortlisted parameters on the same compiler target |
| GPU model and shape | `decision.json`, under `scope` and `shapes` | Read the confirmed schedule for that exact launch |

For example, to plan a shorter sweep on another GPU with the same chip:

```sh
python3 tune.py qwen4-attention --plan --device bmg-g21 --hints /out/run/trials/search/chip-hints.json
```

Use the same `--hints` option with `--offline` and a fresh output directory. It excludes `--candidates`.
A trial with no alternative has no hints file. Hints contain no timings or GPU model decisions.

The GPU model key is the Level Zero device ID. The scope also records the chip, IP, driver, kernel and
engine revision. Each shape names its starting position, active rows, recorded bucket and card count.
A null winner means keep production for that shape. Results cover the tested schedules and environment.
Start a new search for another model or driver. Older trials without a scope cannot supply comparisons.

## Check advice on another workload

Export a completed regime trial with `transfer.py export`. Query its scoped
advice with `recommend` or measure its coverage, hit rate and regret on
independent trace samples with `validate`. The trace does not train the model or
change engine dispatch. See [independent trace validation](docs/transfer.md).

## Prepare a model comparison

Use the same production Git clone and the completed trial. Preparation reads committed files and
recomputes the decision from both sets of samples. It stops if no candidate qualifies.

```sh
python3 compare.py prepare /out/run --source /src --trial search --out /out/comparison
python3 compare.py build /out/comparison --jobs 4
```

For an investigation only, `prepare --exploratory` allows a repeated alternative that did not win.
It leaves the nomination empty. The new directory contains production in `A/`, the variant in `B/`,
`candidate.patch` and `comparison.json`. The manifest records the two kernel results and the intended
ABBA order. Keep these files private.

Run `build` on fresh trees in the engine image. It builds both native engines and checks the selected
modules against their screens. It neither installs Python dependencies nor starts a server.
A verified build is not a model result. Model validation needs the engine's
[checking procedure](https://github.com/avra-m3/c0ven/blob/main/docs/TESTING.md#checking-a-change)
with full resource admission, never the model-free launcher.

## Validate a served comparison

This command loads the full model. It requires explicit permission to run. Install the locked runtime
dependencies in each prepared tree with `uv sync --locked --no-dev` in the engine image. Supply a separate
full-model launcher. It supplies an absolute first-shard path in `QWEN4_35B_GGUF` for Qwen4 or
`FLASH_MODEL` for Flash-Next. The worker checks the file family and requires every visible GPU to
match the timed device ID and IP. The launcher must check device memory,
host memory and reserved pages, hold the shared lock and supervise the complete process group for swap
and memory pressure. It receives an argument vector starting with GNU `timeout`. The profiler, comparison
trees and output directory must have the same absolute paths inside and outside the launcher.

```sh
python3 compare.py validate /out/comparison --model-launcher /path/to/model-launcher \
  --ram-max "$ORDINARY_RAM_GIB" --out /out/served
```

`--ram-max` limits the engine's plan for ordinary host RAM in GiB. It is not a process memory limit or a
substitute for the launcher's checks. The engine requests reserved pages for its expert arena and streamed
KV. The worker checks their actual backing. The n-gram table stays file-backed.

Each round starts fresh servers in ABBA order with one slot, a 40,960-token context, deterministic
execution and no checkpoints. After warmup, each server answers `doc-4k-qa` and `doc-32k` greedily.
The client checks output hashes, finish reasons and token counts against the first production run.
A failure stops the comparison. `--rounds` defaults to one. A single round is exploratory.

The private `summary.json` records the median and range across each arm for prefill tokens per second,
time to first token in seconds and decode tokens per second. Change is the candidate median divided by
production's, minus one. Each leg retains its own server log and memory diagnostics. This comparison
does not replace the engine's release checks.

## Documentation

- [Architecture decisions](docs/adr/README.md): project boundaries, layout and screening rules.
- [Working rules](AGENTS.md): changes, publication and writing.
- [Independent trace validation](docs/transfer.md): scoped advisory models, trace format and validation metrics.

Run the host tests with `python3 -m unittest discover -s tests -v`. CI also checks formatting and lint
with Ruff 0.17.0.

## Add a kernel family

Create a module named `profiler/kernels/<family>_family.py` with an iterable named `ADAPTERS`.
Each [adapter](profiler/adapter.py) pairs one [kernel](profiler/spec.py) with the native modules,
check and benchmark it needs. See [attention](profiler/kernels/attention_family.py) for an example.
Include all fixture and generator files in `sources`. Supply `estimate` for roofline reports. A family without a served worker stops at the
built comparison if the engine supports its launch. Supply `comparison_supported` to reject schedules
that need a host launch change the adapter does not apply. Only trusted in-tree modules load.
See [ADR-0008](docs/adr/0008-kernel-families.md). For regime timing, provide an optional
`RegimeAdapter` with shape axes, a generator, and a driver that handles the two timing phases.
Each phase uses its own shape coordinates, disjoint from the other phase and the numerical fixtures.

Declare the fields that must stay fixed for crossover brackets if the shape axes and residency
do not describe the whole case. Keep synthetic producer work outside consumer timestamps.

A regime family's `transfer_axes` lists numeric workload dimensions that can
vary within the measured bounds for the advisory model. Keep layout switches
and execution controls out of this list so advice matches them exactly.
