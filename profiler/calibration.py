"""Device-measured reference rates and roofline estimates for a completed trial."""

import json
import math
from pathlib import Path
from statistics import median
from tempfile import mkdtemp

from profiler import compiler, isa, timing
from profiler.adapter import Work
from profiler.comparison import _trial
from profiler.correctness import _hash, _identity, execute, resource_status, screened, verified
from profiler.offline import _digest, _write
from profiler.registry import ADAPTERS

_ROOT = Path(__file__).parent
_PROBES = ("rate_f16", "rate_bf16", "rate_tf32", "stream_copy")


def _inputs(src: Path) -> dict:
    files = {str(p.relative_to(src)): p.read_bytes() for p in src.rglob("*") if p.is_file()}
    files["kernels/profile_rates.cl"] = (_ROOT / "kernels/calibration.cl").read_bytes()
    files["core/tests/profile_rates.cpp"] = (_ROOT / "kernels/calibration.cpp").read_bytes()
    files["core/tests/dispatch.h"] = (_ROOT / "dispatch.h").read_bytes()
    files["kernels/CMakeLists.txt"] += b"""
engine_add_kernel_module(profile_rates SOURCE kernels/profile_rates.cl OPTIONS -cl-intel-256-GRF-per-thread)
"""
    files["core/tests/CMakeLists.txt"] += b"""
add_executable(profile_rates EXCLUDE_FROM_ALL profile_rates.cpp ../ze/ze.cpp)
target_link_libraries(profile_rates PRIVATE engine_core_build engine_ggml engine_warnings)
add_dependencies(profile_rates kernel_profile_rates)
"""
    return files


def _artifacts(root: Path, ip: str) -> dict:
    return {p: _hash(root / p) for p in ("build/core/tests/profile_rates", f"build/kernels/{ip}/profile_rates.bin")}


def build(run: Path) -> None:
    """Compile calibration probes from run's screened baseline. Propagate build errors and reject input drift."""
    manifest, base = next(screened(run))
    src = run / base["id"] / base["directory"] / "src"
    if (
        _digest({str(p.relative_to(src)): p.read_bytes() for p in src.rglob("*") if p.is_file()})
        != manifest["source_sha256"]
    ):
        raise ValueError("baseline source changed")
    files = _inputs(src)
    if compiler.toolchain(files["Dockerfile"])["tools"] != manifest["toolchain"]["tools"]:
        raise ValueError("calibration compiler mismatch")
    root = Path(mkdtemp(dir=run, prefix="rates-"))
    device = manifest["device"]
    ip = compiler.DEVICES[device]
    for name, data in files.items():
        path = root / "src" / name
        path.parent.mkdir(parents=True, exist_ok=True)
        path.write_bytes(data)
    tree = root / "build"
    compiler._run(root, "cmake", *compiler._OPTIONS, "-S", root / "src", "-B", tree, "-DENGINE_AOT_DEVICES=" + device)
    compiler._run(root, "ninja", "-C", tree, "-j3", "profile_rates")
    binary = tree / "kernels" / ip / "profile_rates.bin"
    compiler.disassemble(root, binary, device, _PROBES[0])
    for name in _PROBES[:3]:
        info = isa.inspect(root / "isa", name, binary)
        if info["simd_size"] != 16 or info["dpas_sites"] < 8 or info["spill_size"] or info["private_size"]:
            raise ValueError(f"invalid compute probe: {name}")
    _write(
        run / "rates-build.json",
        {
            "root": str(root),
            "inputs": _digest(files),
            "manifest": _identity(manifest),
            "artifacts": _artifacts(root, ip),
        },
    )


def _rates(output: str, proof: dict, rounds: int) -> dict:
    if not output.rstrip().endswith("\nPASS"):
        raise ValueError("probe verification missing")
    device, samples = timing._parse(output, proof, len(_PROBES), rounds)
    work = [line.split() for line in output.splitlines() if line.startswith("WORK ")]
    if len(work) != len(_PROBES):
        raise ValueError("missing probe work")
    rates = {}
    for i, name in enumerate(("f16", "bf16", "tf32", "copy")):
        _, index, units = work[i]
        if int(index) != i or int(units) <= 0:
            raise ValueError("unexpected probe work")
        values = [s["gpu_ns"] for s in samples if s["case"] == i]
        center = median(values)
        spread = median(abs(v - center) for v in values) / center
        rate = int(units) / center
        if spread > 0.05 or not math.isfinite(rate) or rate <= 0:
            raise ValueError(f"unstable or invalid calibration: {name}")
        rates[name] = {"units": int(units), "median_ns": center, "relative_mad": spread, "per_ns": rate}
    return {"gpu": device, "rates": rates}


def measure(run: Path, launcher: Path, rounds: int, timeout: int) -> None:
    """Measure checksummed probes under launcher after numerical verification.

    Use rounds ABBA blocks and timeout seconds. Refuse changed inputs or an
    unstable or incomplete trace. File and launcher errors propagate.
    """
    if not 3 <= rounds <= 100:
        raise ValueError("expected 3 to 100 rounds")
    manifest, base, _ = timing._baseline(run)
    _, proof = verified(run, manifest, base)
    record = json.loads((run / "rates-build.json").read_text())
    src = run / base["id"] / base["directory"] / "src"
    root = Path(record["root"])
    if (
        record["manifest"] != _identity(manifest)
        or record["inputs"] != _digest(_inputs(src))
        or record["artifacts"] != _artifacts(root, proof["ip"])
    ):
        raise ValueError("calibration build changed")
    log = Path(mkdtemp(dir=root, prefix="trial-")) / "rates.log"
    checkpoint = run / "calibration.json"
    _write(checkpoint, {"status": "INCOMPLETE"})
    code, output = execute(
        launcher, [str(root / "build/core/tests/profile_rates"), str(rounds), proof["ip"]], timeout, log
    )
    if code:
        raise ValueError(f"calibration failed: {resource_status(code) or code}, see {log}")
    measured = _rates(output, proof, rounds)
    _write(
        checkpoint,
        {
            **measured,
            "status": "PASS",
            "log": str(log),
            "hash": _hash(log),
            "rounds": rounds,
            "build": _identity(record),
            "manifest": record["manifest"],
            "proof": proof,
        },
    )


def roofline(work: Work, ns: float, rates: dict) -> dict:
    """Estimate the compute and transfer times for work at measured units/ns.

    ns is observed GPU duration. Return a modelled limit and fractions of
    reference throughput. Reject nonpositive or nonfinite inputs and unknown precision.
    """
    compute = rates[work.precision]["per_ns"]
    bandwidth = rates["copy"]["per_ns"]
    if any(not math.isfinite(x) or x <= 0 for x in (work.flops, work.traffic, ns, compute, bandwidth)):
        raise ValueError("expected finite positive work, rates and time")
    c = work.flops / compute
    m = work.traffic / bandwidth
    return {
        "precision": work.precision,
        "estimated_flops": work.flops,
        "estimated_bytes": work.traffic,
        "flops_per_byte": work.flops / work.traffic,
        "gpu_ns": ns,
        "estimated_gflops": work.flops / ns,
        "estimated_gb_per_s": work.traffic / ns,
        "ridge_flops_per_byte": compute / bandwidth,
        "estimated_compute_ns": c,
        "estimated_transfer_ns": m,
        "compute_fraction": c / ns,
        "bandwidth_fraction": m / ns,
        "model_limit": "above_reference" if max(c, m) > ns else "compute" if c >= m else "memory",
    }


def verified_rates(run: Path, manifest: dict, proof: dict) -> tuple[dict, str]:
    """Return measured rates and log hash after verifying calibration provenance.

    manifest and proof describe the production timing run. Reject stale or
    incompatible references. Raise ValueError, KeyError or file errors.
    """
    data = json.loads((run / "calibration.json").read_text())
    build_record = json.loads((run / "rates-build.json").read_text())
    if (
        data.get("status") != "PASS"
        or data["manifest"] != _identity(manifest)
        or data["proof"] != proof
        or data["build"] != _identity(build_record)
        or _hash(Path(data["log"])) != data["hash"]
    ):
        raise ValueError("missing or stale calibration")
    return _rates(Path(data["log"]).read_text(), proof, data["rounds"]), data["hash"]


def analyze(run: Path, trial: str) -> None:
    """Recheck the trial and calibration, then write roofline.json for every ranked pair.

    Reject stale evidence or mismatched hardware. Invalid records raise ValueError
    or KeyError. File errors propagate. Does not change rankings or decisions.
    """
    if not trial.isidentifier():
        raise ValueError("invalid trial")
    folder = run / "trials" / trial
    manifest, base, _ = timing._baseline(run)
    _, proof = verified(run, manifest, base)
    measured, calibration_hash = verified_rates(run, manifest, proof)
    rows, context = _trial(run, folder, manifest, [r for _, r in screened(run)])
    estimate = ADAPTERS[manifest["kernel"]].estimate
    if estimate is None or context["scope"]["gpu"] != measured["gpu"]:
        raise ValueError("missing work model or different calibration GPU or driver")
    results = []
    for row in rows:
        for shape, case in zip(context["workloads"], row["cases"], strict=True):
            values = roofline(estimate(shape), case["candidate_ns"], measured["rates"])
            results.append(
                {"id": row["id"], "resources": row["resources"], "shape": shape, "unstable": case["unstable"], **values}
            )
    _write(
        folder / "roofline.json",
        {"scope": context["scope"], "calibration": calibration_hash, "rates": measured["rates"], "rows": results},
    )
