# c0ven XMX profiler

Offline schedule search for [c0ven](https://github.com/avra-m3/c0ven) on Intel Xe2.
The profiler builds the engine's kernels and matching host objects in private directories.
Enumeration and compilation need no GPU. The numerical checks need a GPU but no model files.

## Enumerate schedules

Use Python 3.12 or later. The profiler uses the standard library.

```sh
python3 tune.py flash-next-attention --plan
```

Each line is one JSON object. Flash-Next attention has 27 combinations before filtering:

| Parameter | Values | Unit |
| --- | --- | --- |
| `sg` | 4, 8, 16 | SIMD16 subgroups per work-group |
| `k` | 2, 4, 8 | 16-dimension K reads per batch |
| `v` | 1, 2, 4 | 32-dimension V reads per dense batch |

The production schedule comes first, once. To select schedules, pass `--candidates cases.json` to either
mode. The file holds a JSON array, for example `[{"sg":8,"k":2,"v":4}]`. An empty array selects only
production. A row outside the supported values gets a rejection reason. Missing or extra keys and
non-integer values are input errors.

## Build and screen

Use a clean, trusted c0ven Git clone at the revision to compare. The example uses
[6868bcc](https://github.com/avra-m3/c0ven/tree/6868bcc37dd8d7177ee460fc8dd99ed548d4f2ec).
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
ninja -C /out/base kernel_qwen4exp_attn
python3 tune.py flash-next-attention --offline --source /src --device bmg-g21 \
  --baseline /out/base/kernels/20.1.0/qwen4exp_attn.bin --out /out/run
```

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
Flash-Next rejects incorrect launch dimensions, SIMD or SLM, missing GRF allocation, reported private
memory or spills, and code without DPAS. DPAS counts are static. Instruction hashes include all paths
through the last end of thread.

## Check numerical correctness

Use a trusted, complete offline run. In the engine build image:

```sh
python3 hardware.py prepare /out/run
```

This links c0ven's `attn_test.cpp` cases and both native attention modules in each schedule's own
build tree. The tool verifies the saved baseline source, compiler and entry ISA. The negative control
reverses the sign of the Flash-Next output in a separate build. It leaves the reference untouched.

On the machine that manages exclusive device access:

```sh
python3 hardware.py check /out/run --launcher /path/to/launcher
```

Both commands accept `--baseline-only` for production and the control. Keep absolute paths the same
at build and execution. The launcher receives an argument vector starting with GNU `timeout`. It must
acquire the shared GPU lock, apply local resource guards, run the arguments without shell interpolation
in the engine environment and return the process status and output. Use a model-free admission policy
for this command. It needs no model files. The default `--timeout 300` counts seconds after admission.

Each schedule has a `prepared.json` build record and a `correctness.json` result with the log location.
The control has its own directory, `negative-control/`. Intact builds are reusable. Checks run anew and
stop on an unexpected result.

| Result | Meaning |
| --- | --- |
| `PASS` | All reference cases passed on the requested native target |
| `NUMERICAL_FAILURE` | Tolerance or output guard failed. Expected only for the control |
| `BUILD_FAILURE` | Compilation, link or module verification failed |
| `DEVICE_FAILURE` | Wrong device, launcher error, incomplete test output or other execution error |
| `TIMEOUT` | The command timed out or was killed |
| `SKIPPED` | No completed check, including test exit 77 |

## Documentation

- [Architecture decisions](docs/adr/README.md): project boundaries, layout and screening rules.
- [Working rules](AGENTS.md): changes, publication and writing.

Run the host tests with `python3 -m unittest discover -s tests -v`. CI also checks formatting and lint
with Ruff 0.17.0.
