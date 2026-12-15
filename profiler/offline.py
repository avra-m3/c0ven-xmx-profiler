"""Run a baseline-gated search. A completed result is the checkpoint for one schedule."""

import json
from concurrent.futures import ThreadPoolExecutor
from hashlib import sha256
from pathlib import Path
from subprocess import CalledProcessError
from tempfile import mkdtemp

from profiler import compiler, isa
from profiler.spec import Kernel
from profiler.targets import target


def _digest(files: dict[str, bytes]) -> str:
    key = sha256()
    for path, data in sorted(files.items()):
        key.update(path.encode() + b"\0" + sha256(data).digest())
    return key.hexdigest()


def _write(path: Path, data: dict) -> None:
    tmp = path.with_suffix(".tmp")
    tmp.write_text(json.dumps(data, sort_keys=True, indent=2) + "\n")
    tmp.replace(path)


def _cached(path: Path, row: dict) -> dict | None:
    if not path.is_file():
        return None
    result = json.loads(path.read_text())
    if result["id"] != row["id"] or result["status"] == "error":
        return None
    for name, checksum in result["artifacts"].items():
        file = path.parent / name
        if not file.is_file() or sha256(file.read_bytes()).hexdigest() != checksum:
            return None
    return result


def _compile(folder: Path, row: dict, kernel: Kernel, files: dict[str, bytes], device: str, reference: dict) -> dict:
    folder.mkdir(exist_ok=True)
    checkpoint = folder / "result.json"
    cached = _cached(checkpoint, row)
    if cached:
        return cached
    result = {**row, "artifacts": {}, "status": "rejected"}
    if not row["rejected"]:
        work = Path(mkdtemp(dir=folder, prefix="attempt-"))
        result["directory"] = work.name
        try:
            src = work / "src"
            for name, data in files.items():
                path = src / name
                path.parent.mkdir(parents=True, exist_ok=True)
                path.write_bytes(data)
            kernel.apply(src, row["parameters"])
            if (
                row["baseline"]
                and {str(p.relative_to(src)): p.read_bytes() for p in src.rglob("*") if p.is_file()} != files
            ):
                raise ValueError("baseline rewrite changed production source")
            info, paths = compiler.build(work, kernel, device)
            result["isa"] = info
            reasons = kernel.screen(row["parameters"], info)
            if row["baseline"]:
                reasons.extend(isa.differences(info, reference))
            result["rejected"] = reasons
            result["status"] = "rejected" if reasons else "screened"
            result["artifacts"] = {
                str(path.relative_to(folder)): sha256(path.read_bytes()).hexdigest()
                for path in [*paths, work / "build.log"]
            }
        except (OSError, ValueError, CalledProcessError) as exc:
            result.update(status="error", rejected=[str(exc)])
    _write(checkpoint, result)
    return result


def run(
    kernel: Kernel,
    plan: list[dict],
    source: Path,
    revision: str,
    device: str,
    baseline: Path,
    out: Path,
    resume: bool,
    jobs: int,
) -> bool:
    """Screen a baseline-first plan against an independent native module.

    Read committed inputs from source at revision. Build for one ocloc device in
    a fresh out directory, or resume the same manifest. jobs limits simultaneous
    builds after the baseline. Return False on failed baseline or build errors.
    Setup errors propagate; incompatible inputs raise ValueError.
    """
    source, out = source.resolve(), out.resolve()
    if out.is_relative_to(source):
        raise ValueError("output must be outside the source checkout")
    if not plan or not plan[0]["baseline"] or plan[0]["rejected"]:
        raise ValueError("first candidate must be a valid production baseline")
    scope = target(kernel, device)
    commit, files = compiler.snapshot(source, revision)
    package = Path(__file__).resolve().parent
    code = {str(p.relative_to(package)): p.read_bytes() for p in package.rglob("*.py")}
    code["../tune.py"] = (package.parent / "tune.py").read_bytes()
    native = baseline.read_bytes()
    manifest = {
        "revision": commit,
        "source_sha256": _digest(files),
        "profiler_sha256": _digest(code),
        "architecture": scope["architecture"],
        "kernel": kernel.name,
        "entry": kernel.entry,
        "module": kernel.module,
        "device": device,
        "toolchain": compiler.toolchain(files["Dockerfile"]),
        "plan": plan,
        "reference_sha256": sha256(native).hexdigest(),
    }
    manifest_path = out / "manifest.json"
    if resume:
        if json.loads(manifest_path.read_text()) != manifest:
            raise ValueError("run inputs changed; use a new output directory")
    else:
        out.mkdir(parents=True)
        _write(manifest_path, manifest)
    normal = Path(mkdtemp(dir=out, prefix="reference-"))
    binary = normal / "native.bin"
    binary.write_bytes(native)
    reference = compiler.disassemble(normal, binary, device, kernel.entry)
    _write(normal / "resources.json", reference)

    def screen(row: dict) -> dict:
        return _compile(out / row["id"], row, kernel, files, device, reference)

    with (out / "candidates.jsonl").open("w") as report:

        def record(result: dict) -> None:
            line = json.dumps(result, sort_keys=True)
            print(line, file=report, flush=True)
            print(line, flush=True)

        first = screen(plan[0])
        record(first)
        if first["status"] != "screened":
            return False
        success = True
        with ThreadPoolExecutor(max_workers=jobs) as pool:
            for result in pool.map(screen, plan[1:]):
                record(result)
                if result["status"] == "error":
                    success = False
        return success
