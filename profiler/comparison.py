"""Prepare a production and a candidate engine tree without starting either engine."""

import difflib
import json
import re
import subprocess
import tarfile
from io import BytesIO
from pathlib import Path

from profiler import compiler, isa, ranking
from profiler.correctness import _identity, screened
from profiler.offline import _digest, _write
from profiler.registry import ADAPTERS, KERNELS
from profiler.spec import Schedule
from profiler.targets import measured_scope


def _read(path: Path) -> dict:
    return json.loads(path.read_text())


def _check_launch(name: str, parameters: Schedule) -> None:
    supported = ADAPTERS[name].comparison_supported
    if supported is not None and not supported(parameters):
        raise ValueError("candidate requires a host launch change; only the kernel harness supports this schedule")


def _trial(run: Path, folder: Path, manifest: dict, rows: list[dict]) -> tuple[list[dict], dict]:
    context = _read(folder / "inputs.json")
    summary = _read(folder / "ranking.json")
    if context["manifest"] != _identity(manifest):
        raise ValueError("trial belongs to a different search")
    if context["workloads"] != summary["workloads"]:
        raise ValueError("ranking shapes differ from timed workloads")
    reports = []
    for row in rows:
        report = _read(folder / (row["id"] + ".json"))
        proof = _read(run / row["id"] / "correctness.json")
        if any(report[k] != row[k] for k in ("id", "parameters", "isa")) or report["proof"] != proof:
            raise ValueError("trial no longer matches its checked build")
        if any(report["device"][k] != proof[k] for k in ("ip", "device_id")):
            raise ValueError("timing GPU differs from numerical check")
        if len(report["samples"]) != context["rounds"] * 4 * len(summary["workloads"]):
            raise ValueError("incomplete trial")
        reports.append(report)
    result = ranking.rank(reports, summary["workloads"])
    scope = measured_scope(KERNELS[manifest["kernel"]], manifest, reports[0]["device"])
    if summary["scope"] != scope:
        raise ValueError("ranking scope differs from measured device")
    return result, {"scope": scope, "workloads": summary["workloads"], "timing": context["timing"]}


def _selection(run: Path, trial: str, exploratory: bool) -> tuple[dict, dict, dict, dict]:
    if not trial.isidentifier():
        raise ValueError("invalid trial name")
    rows = [row for _, row in screened(run)]
    manifest = _read(run / "manifest.json")
    folder = run / "trials" / trial
    decision = _read(folder / "decision.json")
    first, context = _trial(run, folder, manifest, rows)
    subset = [r for r in rows if r["baseline"] or r["id"] in decision["repeated"]]
    if len(subset) < 2 or len(subset) != 1 + len(decision["repeated"]):
        raise ValueError("no independent comparison")
    repeat, second = _trial(run, folder.with_name(trial + "_repeat"), manifest, subset)
    nominee = ranking.nominate(first, repeat)
    if (
        context != second
        or decision["scope"] != context["scope"]
        or decision["nominee"] != nominee
        or decision["production"] != rows[0]["id"]
    ):
        raise ValueError("inconsistent confirmation")
    if nominee is None and not exploratory:
        raise ValueError("retain production; use --exploratory only for a non-promotable comparison")
    choice = nominee or next(r["id"] for r in repeat if r["id"] != rows[0]["id"])
    candidate = next(r for r in subset if r["id"] == choice)
    evidence = {
        "trial": trial,
        "scope": context["scope"],
        "nominee": nominee,
        "exploratory": nominee is None,
        "workloads": context["workloads"],
        "comparisons": [next(r for r in trial_rows if r["id"] == choice) for trial_rows in (first, repeat)],
    }
    return manifest, rows[0], candidate, evidence


def _tree(root: Path) -> dict[str, bytes]:
    return {str(p.relative_to(root)): p.read_bytes() for p in root.rglob("*") if p.is_file()}


def prepare(run: Path, source: Path, out: Path, trial: str, exploratory: bool = False) -> None:
    """Stage A and B from the run's committed source in a new out directory.

    Recompute the trial and its repeat. exploratory permits a non-winning
    comparison. Invalid evidence raises ValueError. File and Git errors propagate.
    """
    out, source = out.resolve(), source.resolve()
    if out.is_relative_to(source):
        raise ValueError("comparison must be outside the source checkout")
    manifest, base, other, evidence = _selection(run, trial, exploratory)
    _check_launch(manifest["kernel"], other["parameters"])
    kernel = KERNELS[manifest["kernel"]]
    revision, files = compiler.snapshot(source, manifest["revision"])
    if _digest(files) != manifest["source_sha256"]:
        raise ValueError("source fingerprint mismatch")
    extras = (
        "engine",
        "frontend",
        "protocol.py",
        "pyproject.toml",
        "uv.lock",
        ".python-version",
        "docs/model",
        "tests",
        "reference",
        "LICENSE",
    )
    archive = subprocess.check_output(
        ["git", "-c", f"safe.directory={source}", "-C", source, "archive", revision, "--", *extras]
    )
    with tarfile.open(fileobj=BytesIO(archive)) as tar:
        for item in tar:
            if item.isdir():
                continue
            if not item.isfile() or Path(item.name).is_absolute() or ".." in Path(item.name).parts:
                raise ValueError(f"unexpected archive entry: {item.name}")
            files[item.name] = tar.extractfile(item).read()
    out.mkdir(parents=True)
    for arm in ("A", "B"):
        for name, data in files.items():
            path = out / arm / name
            path.parent.mkdir(parents=True, exist_ok=True)
            path.write_bytes(data)
    kernel.apply(out / "B", other["parameters"])
    changed = _tree(out / "B")
    patch = []
    for name, data in sorted(files.items()):
        if changed[name] != data:
            patch.extend(
                difflib.unified_diff(
                    data.decode().splitlines(True),
                    changed[name].decode().splitlines(True),
                    fromfile="a/" + name,
                    tofile="b/" + name,
                )
            )
    if not patch:
        raise ValueError("candidate has no source change")
    (out / "candidate.patch").write_text("".join(patch))
    _write(
        out / "comparison.json",
        {
            **evidence,
            "revision": revision,
            "kernel": kernel.name,
            "device": manifest["device"],
            "source": {"A": _digest(files), "B": _digest(changed)},
            "A": base,
            "B": other,
            "order": "ABBA",
            "model_validation": "NOT_RUN",
        },
    )


def build(out: Path, jobs: int) -> None:
    """Build both staged engines with at most jobs CPU workers each, in sequence.

    Verify each native module against the screen. Never start a model or test.
    Invalid source or modules raise ValueError. Build and file errors propagate.
    """
    spec = _read(out / "comparison.json")
    device = spec["device"]
    kernel = KERNELS[spec["kernel"]]
    _check_launch(kernel.name, spec["B"]["parameters"])
    if jobs < 1 or not re.fullmatch(r"[0-9a-f]{40}", spec["revision"]):
        raise ValueError("invalid job count or revision")
    for arm in ("A", "B"):
        tree = out / arm
        if _digest(_tree(tree)) != spec["source"][arm]:
            raise ValueError(f"{arm}: expected pristine source")
        compiler.toolchain((tree / "Dockerfile").read_bytes())
    for arm in ("A", "B"):
        tree = out / arm
        log = out / ("build-" + arm)
        log.mkdir()
        compiler._run(
            log,
            "cmake",
            "-GNinja",
            "-S",
            tree,
            "-B",
            tree / "build",
            "-DCMAKE_BUILD_TYPE=Release",
            "-DENGINE_AOT_DEVICES=" + device,
        )
        compiler._run(log, "ninja", "-C", tree / "build", f"-j{jobs}")
        binary = tree / "build/kernels" / compiler.DEVICES[device] / (kernel.module + ".bin")
        info = compiler.disassemble(log, binary, device, kernel.entry)
        if diff := isa.differences(info, spec[arm]["isa"]):
            raise ValueError(f"{arm}: {diff}")
        _write(log / "verified.json", info)
        print(arm, "native module verified", flush=True)
