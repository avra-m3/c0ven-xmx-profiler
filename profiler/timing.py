"""Build and run a native timing driver against previously checked modules."""

import json
import math
from dataclasses import asdict
from pathlib import Path
from tempfile import mkdtemp

from profiler import compiler
from profiler.correctness import _bundle, _hash, _identity, execute, resource_status, screened, verified
from profiler.offline import _digest, _write
from profiler.regimes import HardwareEnvelope, group
from profiler.registry import ADAPTERS


def _baseline(run: Path) -> tuple[dict, dict, Path]:
    manifest, row = next(screened(run))
    work, proof = verified(run, manifest, row)
    _, control = _bundle(run, manifest, row, True)
    negative = json.loads((run / "negative-control/correctness.json").read_text())
    if (
        negative["status"] != "NUMERICAL_FAILURE"
        or not negative["control"]
        or negative["bundle"] != _identity(control)
        or negative["device_id"] != proof["device_id"]
    ):
        raise ValueError("expected a numerical rejection of the matched control")
    return manifest, row, work


def _inputs(run: Path, manifest: dict, row: dict, suites: dict | None = None) -> dict[str, bytes]:
    src = run / row["id"] / row["directory"] / "src"
    files = {str(p.relative_to(src)): p.read_bytes() for p in src.rglob("*") if p.is_file()}
    if _digest(files) != manifest["source_sha256"]:
        raise ValueError("baseline source drift")
    adapter = ADAPTERS[manifest["kernel"]]
    source = adapter.regimes.source(suites) if suites is not None else adapter.source(src)
    files["core/tests/profile_bench.cpp"] = source.encode()
    files["core/tests/dispatch.h"] = Path(__file__).with_name("dispatch.h").read_bytes()
    files["core/tests/CMakeLists.txt"] += f"""
add_executable(profile_bench EXCLUDE_FROM_ALL profile_bench.cpp ../ze/ze.cpp {" ".join(adapter.extra_sources)})
target_include_directories(profile_bench PRIVATE ${{ENGINE_GGML_SRC_DIR}})
target_link_libraries(profile_bench PRIVATE engine_core_build engine_ggml engine_warnings)
""".encode()
    return files


def _suites(kernel: str, hardware: HardwareEnvelope) -> dict:
    adapter = ADAPTERS[kernel]
    backend = adapter.regimes
    if backend is None:
        raise ValueError(f"{kernel} has no regime timing adapter")
    suites = backend.generate(hardware)
    axes = backend.transfer_axes
    if not axes:
        raise ValueError("regime adapter has no shape axes")
    seen = {tuple(row[k] for k in axes) for row in adapter.workloads}
    for phase in ("exploration", "holdout"):
        cases = suites[phase]
        keys = {(tuple(row[k] for k in axes), group(row)) for row in cases}
        dims = {shape for shape, _ in keys}
        if not cases or len(keys) != len(cases) or dims & seen:
            raise ValueError(f"{phase} timing shapes repeat or overlap another suite")
        seen.update(dims)
    return suites


def build(run: Path, hardware: HardwareEnvelope | None = None) -> None:
    """Build a timing executable from run's verified baseline.

    Optional hardware selects hardware-relative timing suites instead of legacy
    fixtures. Invalid evidence or unsupported adapters raise ValueError. Build
    and file errors propagate.
    """
    manifest, row, _ = _baseline(run)
    suites = _suites(manifest["kernel"], hardware) if hardware is not None else None
    files = _inputs(run, manifest, row, suites)
    tools = compiler.toolchain(files["Dockerfile"])
    if tools["tools"] != manifest["toolchain"]["tools"]:
        raise ValueError("compiler mismatch")
    work = Path(mkdtemp(dir=run, prefix="timing-"))
    for name, data in files.items():
        file = work / "src" / name
        file.parent.mkdir(parents=True, exist_ok=True)
        file.write_bytes(data)
    tree = work / "build"
    compiler._run(
        work, "cmake", *compiler._OPTIONS, "-S", work / "src", "-B", tree, "-DENGINE_AOT_DEVICES=" + manifest["device"]
    )
    compiler._run(work, "ninja", "-C", tree, "-v", "-j3", "profile_bench")
    exe = tree / "core/tests/profile_bench"
    spec = {"exe": str(exe), "sha256": _hash(exe), "inputs": _digest(files), "tools": tools}
    if suites is not None:
        spec.update(hardware=asdict(hardware), suites=suites)
    _write(run / "timing.json", spec)


def _parse(text: str, proof: dict, count: int, rounds: int) -> tuple[dict, list[dict]]:
    devices = [line.split() for line in text.splitlines() if line.startswith("DEVICE ")]
    if len(devices) != 1:
        raise ValueError("expected one device report")
    _, ip, device, driver, hz = devices[0]
    if ip != proof["ip"] or int(device) != proof["device_id"] or int(hz) <= 0:
        raise ValueError("timing device differs from tested device")
    samples = []
    for line in text.splitlines():
        if not line.startswith("SAMPLE "):
            continue
        _, case, block, arm, gpu, host = line.split()
        index = len(samples)
        if (int(case), int(block), int(arm)) != (index // (4 * rounds), index // 4 % rounds, (0, 1, 1, 0)[index % 4]):
            raise ValueError("unexpected sample order")
        if not all(math.isfinite(float(x)) and float(x) > 0 for x in (gpu, host)):
            raise ValueError("invalid timestamp")
        samples.append(
            {"case": int(case), "round": int(block), "arm": int(arm), "gpu_ns": float(gpu), "submit_ns": float(host)}
        )
    if len(samples) != count * rounds * 4:
        raise ValueError("incomplete timing output")
    return {"ip": ip, "device_id": int(device), "driver": driver, "timer_hz": int(hz)}, samples


def workloads_for(kernel: str, weights: list[float] | None) -> list[dict]:
    """Bind weights to the named kernel. None uses unit weights. Reject invalid frequencies or unknown names."""
    workloads = ADAPTERS[kernel].workloads
    if weights is not None:
        if len(weights) != len(workloads) or any(not math.isfinite(w) or w <= 0 for w in weights):
            raise ValueError(f"expected {len(workloads)} positive finite weights")
        workloads = [{**case, "weight": w} for case, w in zip(workloads, weights, strict=True)]
    return workloads


def measure(
    run: Path,
    launcher: Path,
    timeout: int,
    rounds: int,
    trial: str,
    selected: set[str] | None = None,
    resume: bool = False,
    weights: list[float] | None = None,
    phase: str | None = None,
) -> list[dict]:
    """Measure verified schedules in run, optionally restricted to selected IDs plus production.

    trial names a fresh directory unless resume requests matching completed pairs.
    Run rounds ABBA blocks per case with timeout seconds under launcher.
    weights are the positive ranking frequencies in legacy workload order, default one
    per case. Phase must name exploration or holdout for a regime build; weights
    cannot be provided with a phase.
    Return raw reports. Invalid evidence or output raises
    ValueError. File and launcher errors propagate. A failed run retains its log.
    """
    manifest, base, base_work = _baseline(run)
    spec = json.loads((run / "timing.json").read_text())
    exe = Path(spec["exe"])
    suites = None
    if "hardware" in spec:
        if phase not in ("exploration", "holdout") or weights is not None:
            raise ValueError("regime timing requires a phase and does not accept weights")
        suites = _suites(manifest["kernel"], HardwareEnvelope(**spec["hardware"]))
        if suites != spec["suites"]:
            raise ValueError("timing suites changed; rebuild")
    elif phase is not None or "suites" in spec:
        raise ValueError("missing regime timing build")
    if spec["inputs"] != _digest(_inputs(run, manifest, base, suites)) or _hash(exe) != spec["sha256"]:
        raise ValueError("timing driver changed; rebuild")
    if not trial.isidentifier() or not 3 <= rounds <= 100:
        raise ValueError("use an identifier for the trial and 3 to 100 rounds")
    adapter = ADAPTERS[manifest["kernel"]]
    workloads = suites[phase] if suites is not None else workloads_for(manifest["kernel"], weights)
    folder = run / "trials" / trial
    folder.mkdir(parents=True, exist_ok=resume)
    _, base_proof = verified(run, manifest, base)
    context = {
        "trial": trial,
        "manifest": _identity(manifest),
        "timing": spec,
        "rounds": rounds,
        "workloads": workloads,
        "baseline": base_proof,
        "selection": sorted(selected) if selected is not None else None,
        "runner": _hash(Path(__file__)),
        "adapter": adapter.fingerprint(),
        "launcher": _hash(launcher),
    }
    if suites is not None:
        context["phase"] = phase
    inputs = folder / "inputs.json"
    if inputs.exists() and json.loads(inputs.read_text()) != context:
        raise ValueError("timing inputs changed; choose a new trial")
    _write(inputs, context)
    reports = []
    ready = [
        (row, *verified(run, manifest, row))
        for _, row in screened(run)
        if selected is None or row["baseline"] or row["id"] in selected
    ]
    for row, work, proof in ready:
        if proof["device_id"] != base_proof["device_id"]:
            raise ValueError("candidate was checked on a different device")
        args = [
            str(exe),
            str(base_work / "build/kernels"),
            str(work / "build/kernels"),
            *adapter.arguments(row["parameters"], rounds),
        ]
        if phase is not None:
            args.append(phase)
        log = folder / (row["id"] + ".log")
        checkpoint = folder / (row["id"] + ".json")
        # Recheck the device and production variability at the start of a resumed sweep.
        cached = None
        if resume and not row["baseline"] and checkpoint.exists() and log.exists():
            cached = json.loads(checkpoint.read_text())
        if cached and cached["proof"] == proof and cached["log_sha256"] == _hash(log):
            output = log.read_text(errors="replace")
        else:
            code, output = execute(launcher, args, timeout, log)
            if code:
                raise ValueError(f"benchmark exited {resource_status(code) or code}, see {log}")
        device, samples = _parse(output, proof, len(workloads), rounds)
        if reports and reports[0]["device"] != device:
            raise ValueError("device environment changed during trial")
        report = {
            "id": row["id"],
            "parameters": row["parameters"],
            "isa": row["isa"],
            "proof": proof,
            "device": device,
            "samples": samples,
            "log_sha256": _hash(log),
        }
        _write(checkpoint, report)
        reports.append(report)
        print(trial, row["id"], len(samples), flush=True)
    return reports
