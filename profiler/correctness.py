"""Link and run numerical checks for an offline search. Only a confirmed pass may feed timing."""

import json
import re
import subprocess
from collections.abc import Iterator
from hashlib import sha256
from pathlib import Path
from tempfile import mkdtemp

from profiler import compiler, isa
from profiler.kernels import attention_test
from profiler.kernels.attention import KERNELS
from profiler.offline import _digest, _write
from profiler.spec import candidates
from profiler.targets import target

_CONTROL = "negative-control"


def _hash(path: Path) -> str:
    return sha256(path.read_bytes()).hexdigest()


def _identity(row: dict) -> str:
    return sha256(json.dumps(row, sort_keys=True).encode()).hexdigest()


def screened(run: Path) -> Iterator[tuple[dict, dict]]:
    """Yield manifest and each screened result in plan order. Reject incomplete or inconsistent searches."""
    manifest = json.loads((run / "manifest.json").read_text())
    kernel = KERNELS[manifest["kernel"]]
    scope = target(kernel, manifest["device"])
    if manifest.get("architecture", scope["architecture"]) != scope["architecture"] or (
        manifest["module"],
        manifest["entry"],
    ) != (kernel.module, kernel.entry):
        raise ValueError("inconsistent kernel target")
    plan = manifest["plan"]
    if not plan or list(candidates(kernel, [row["parameters"] for row in plan])) != plan:
        raise ValueError("invalid schedule plan")
    results = []
    for row in plan:
        result = json.loads((run / row["id"] / "result.json").read_text())
        if any(row[key] != result[key] for key in ("id", "parameters", "baseline")):
            raise ValueError("checkpoint does not match schedule")
        if result["status"] == "rejected" and result["rejected"] and not row["baseline"]:
            continue
        if result["status"] != "screened" or row["rejected"] or result["rejected"]:
            raise ValueError("incomplete offline screen")
        if kernel.screen(row["parameters"], result["isa"]):
            raise ValueError("invalid screen result")
        results.append(result)
    for result in results:
        yield manifest, result


def _input_key(manifest: dict, row: dict, control: bool) -> str:
    return _identity(
        {
            "manifest": manifest,
            "row": row,
            "control": control,
            "adapter": _hash(Path(attention_test.__file__)),
            "runner": _hash(Path(__file__)),
            "compiler": _hash(Path(compiler.__file__)),
        }
    )


def _artifacts(work: Path, manifest: dict) -> dict:
    ip = compiler.DEVICES[manifest["device"]]
    paths = ["build/core/tests/profile_check", *[f"build/kernels/{ip}/{name}.bin" for name in attention_test.MODULES]]
    return {name: _hash(work / name) for name in paths}


def _bundle(run: Path, manifest: dict, row: dict, control: bool) -> tuple[Path, dict]:
    folder = run / (_CONTROL if control else row["id"])
    record = json.loads((folder / "prepared.json").read_text())
    work = folder / record["directory"]
    if record["status"] != "BUILT" or record["key"] != _input_key(manifest, row, control):
        raise ValueError("check inputs changed; prepare again")
    if str(work) != record["root"] or _artifacts(work, manifest) != record["artifacts"]:
        raise ValueError("check build moved or changed; prepare again")
    return work, record


def _prepare(run: Path, manifest: dict, row: dict, files: dict, control: bool) -> bool:
    kernel = KERNELS[manifest["kernel"]]
    folder = run / (_CONTROL if control else row["id"])
    folder.mkdir(exist_ok=True)
    try:
        _bundle(run, manifest, row, control)
        return True
    except (OSError, ValueError):
        pass
    work = Path(mkdtemp(dir=folder, prefix="check-"))
    record = {"key": _input_key(manifest, row, control), "directory": work.name, "root": str(work)}
    src = work / "src"
    tree = work / "build"
    device = manifest["device"]
    ip = compiler.DEVICES[device]
    try:
        for name, data in files.items():
            path = src / name
            path.parent.mkdir(parents=True, exist_ok=True)
            path.write_bytes(data)
        if not row["baseline"]:
            kernel.apply(src, row["parameters"])
        attention_test.configure(src, ip, control, kernel)
        compiler._run(work, "cmake", *compiler._OPTIONS, "-S", src, "-B", tree, "-DENGINE_AOT_DEVICES=" + device)
        compiler._run(work, "ninja", "-C", tree, "-v", "-j3", "profile_check")
        binary = tree / "kernels" / ip / (kernel.module + ".bin")
        info = compiler.disassemble(work, binary, device, kernel.entry)
        if control:
            if info["through_eot_sha256"] == row["isa"]["through_eot_sha256"]:
                raise ValueError("negative control has unchanged instructions")
        elif differences := isa.differences(info, row["isa"]):
            raise ValueError(", ".join(differences))
        record.update(status="BUILT", artifacts=_artifacts(work, manifest), isa=info)
    except (OSError, ValueError, subprocess.CalledProcessError) as exc:
        record.update(status="BUILD_FAILURE", reason=str(exc))
    _write(folder / "prepared.json", record)
    print(folder.name, record["status"], record.get("reason", ""), flush=True)
    return record["status"] == "BUILT"


def prepare(run: Path, baseline_only: bool = False) -> bool:
    """Build matched tests in an absolute run directory, optionally only baseline and control.

    Verify the saved source and compiler first. Reuse intact builds. Return False
    on build failure. Propagate file errors or ValueError for invalid inputs.
    """
    rows = list(screened(run))
    manifest, baseline = rows[0]
    src = run / baseline["id"] / baseline["directory"] / "src"
    files = {str(p.relative_to(src)): p.read_bytes() for p in src.rglob("*") if p.is_file()}
    if _digest(files) != manifest["source_sha256"]:
        raise ValueError("offline baseline source changed")
    actual = compiler.toolchain(files["Dockerfile"])
    if any(actual[k] != manifest["toolchain"][k] for k in ("versions", "ggml", "tools", "options")):
        raise ValueError("offline compiler mismatch")
    for _, row in rows:
        if not _prepare(run, manifest, row, files, False):
            return False
        if row["baseline"]:
            if not _prepare(run, manifest, row, files, True):
                return False
            if baseline_only:
                break
    return True


def execute(launcher: Path, args: list[str], timeout: int, log: Path) -> tuple[int, str]:
    """Run args through the site's locking launcher with a positive timeout in seconds.

    The launcher must preserve argv, output and status. The timeout starts once
    admitted. Save combined output to log and return exit code and text. I/O errors propagate.
    """
    if timeout < 1:
        raise ValueError("timeout must be positive")
    command = [str(launcher), "timeout", "--foreground", "-k", "5", str(timeout), *args]
    with log.open("wb") as stream:
        proc = subprocess.run(command, stdout=stream, stderr=subprocess.STDOUT, check=False)
    return proc.returncode, log.read_text(errors="replace")


def _check(run: Path, manifest: dict, row: dict, control: bool, launcher: Path, timeout: int) -> str:
    folder = run / (_CONTROL if control else row["id"])
    work, bundle = _bundle(run, manifest, row, control)
    log = Path(mkdtemp(dir=work, prefix="test-")) / "correctness.log"
    result = {
        "bundle": _identity(bundle),
        "control": control,
        "log": str(log.relative_to(folder)),
        "timeout_s": timeout,
    }
    checkpoint = folder / "correctness.json"
    _write(checkpoint, {**result, "status": "SKIPPED"})
    try:
        code, output = execute(launcher, [str(work / "build/core/tests/profile_check")], timeout, log)
        result["exit_code"] = code
        ip = compiler.DEVICES[manifest["device"]]
        native = re.findall(r"^NATIVE (\S+) (\d+)$", output, re.MULTILINE)
        if code in (124, 137):
            status = "TIMEOUT"
        elif code == 77:
            status = "SKIPPED"
        elif len(native) != 1 or native[0][0] != ip:
            status = "DEVICE_FAILURE"
        else:
            result.update(ip=ip, device_id=int(native[0][1]))
            status = attention_test.verdict(code, output, KERNELS[manifest["kernel"]])
    except OSError as exc:
        result["reason"] = str(exc)
        status = "DEVICE_FAILURE"
    _write(checkpoint, {**result, "status": status})
    print(folder.name, status, flush=True)
    return status


def verified(run: Path, manifest: dict, row: dict) -> tuple[Path, dict]:
    """Return the matched work directory and numerical proof for a screened row.

    Reject skipped, failed, missing or stale evidence with ValueError or a file error.
    """
    work, bundle = _bundle(run, manifest, row, False)
    proof = json.loads((run / row["id"] / "correctness.json").read_text())
    if proof["control"] or proof["status"] != "PASS" or proof["bundle"] != _identity(bundle):
        raise ValueError("no matching numerical pass")
    return work, proof


def check(run: Path, launcher: Path, timeout: int, baseline_only: bool = False) -> bool:
    """Run the baseline, negative control and optionally all screened candidates.

    launcher owns exclusive access. timeout is seconds per executable. Stop on
    unexpected outcomes. Missing or stale builds raise file errors or ValueError.
    """
    for manifest, row in screened(run):
        if _check(run, manifest, row, False, launcher, timeout) != "PASS":
            return False
        if row["baseline"]:
            if _check(run, manifest, row, True, launcher, timeout) != "NUMERICAL_FAILURE":
                return False
            if baseline_only:
                break
    return True
