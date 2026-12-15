"""Build matched host objects and device modules with c0ven's CMake rules."""

import shlex
import subprocess
import tarfile
from hashlib import sha256
from io import BytesIO
from pathlib import Path

from profiler.isa import inspect
from profiler.spec import Kernel
from profiler.targets import TARGETS

DEVICES = {chip: ip for chip, (_, ip) in TARGETS.items()}
_INPUTS = ("Dockerfile", "VERSION", "CMakeLists.txt", "cmake", "core", "include", "shared", "tools", "kernels")
_ENV = {"PATH": "/usr/bin:/bin", "LC_ALL": "C"}
_OPTIONS = ("-GNinja", "-DENGINE_WERROR=ON", "-DCMAKE_BUILD_TYPE=Release", "-DENGINE_CPU_LEVELS=x64")
_PINS = {
    "intel-ocloc": "26.40.40196.8-0",
    "intel-igc-core-2": "2.42.6",
    "intel-igc-opencl-2": "2.42.6",
    "gcc-15": "15.2.0-16ubuntu1",
    "g++-15": "15.2.0-16ubuntu1",
    "cmake": "4.2.3-2ubuntu2",
    "ninja-build": "1.13.2-1",
}


def snapshot(source: Path, revision: str) -> tuple[str, dict[str, bytes]]:
    """Return a resolved commit and regular build files from a trusted Git checkout.

    Ignore working edits. Git errors propagate. Links and special files raise ValueError.
    """
    git = ["git", "-c", f"safe.directory={source}", "-C", str(source)]
    commit = subprocess.check_output(
        [*git, "rev-parse", "--verify", "--end-of-options", revision + "^{commit}"], text=True
    ).strip()
    data = subprocess.check_output([*git, "archive", commit, "--", *_INPUTS])
    files = {}
    with tarfile.open(fileobj=BytesIO(data)) as archive:
        for member in archive:
            if member.isdir():
                continue
            if not member.isfile() or Path(member.name).is_absolute() or ".." in Path(member.name).parts:
                raise ValueError(f"unexpected archive entry: {member.name}")
            files[member.name] = archive.extractfile(member).read()
    return commit, files


def toolchain(dockerfile: bytes) -> dict:
    """Check the engine image's installed packages against the supported pins.

    Return build options and fingerprints for resume. Unsupported versions raise
    ValueError. Missing system commands or files propagate their errors.
    """
    packages = subprocess.check_output(["dpkg-query", "-W"], env=_ENV)
    installed = dict(line.split("\t", 1) for line in packages.decode().splitlines())
    for package, version in _PINS.items():
        if installed.get(package) != version or not any(
            f"{package}{sep}{version}".encode() in dockerfile for sep in ("_", "=")
        ):
            raise ValueError(f"expected {package} {version} in both the image and Dockerfile")
    ggml = subprocess.check_output(["git", "-C", "/opt/llama.cpp", "rev-parse", "HEAD"], env=_ENV).strip()
    if ggml not in dockerfile:
        raise ValueError("ggml revision differs from Dockerfile")
    return {
        "versions": _PINS,
        "ggml": ggml.decode(),
        "packages_sha256": sha256(packages).hexdigest(),
        "options": list(_OPTIONS),
        "tools": {
            name: sha256((Path("/usr/bin") / name).read_bytes()).hexdigest()
            for name in ("ocloc", "cc", "c++", "cmake", "ninja")
        },
    }


def _run(root: Path, *argv: str | Path, cwd: Path | None = None, capture: bool = False) -> str:
    command = list(map(str, argv))
    with (root / "build.log").open("a") as log:
        print("$", shlex.join(command), file=log, flush=True)
        result = subprocess.run(
            command,
            cwd=cwd or root,
            env=_ENV,
            text=True,
            check=True,
            stdout=subprocess.PIPE if capture else log,
            stderr=log,
        )
        return result.stdout or ""


def disassemble(root: Path, binary: Path, device: str, entry: str) -> dict:
    """Dump binary to a fresh directory under root. Return one entry's ISA report.

    device is an ocloc target. Command, file and ISA errors propagate.
    """
    dump = root / "isa"
    dump.mkdir()
    _run(root, "ocloc", "disasm", "-file", binary, "-device", device, "-dump", dump)
    return inspect(dump, entry, binary)


def build(root: Path, kernel: Kernel, device: str) -> tuple[dict, list[Path]]:
    """Compile root/src for device. Return the ISA report and paths to built artifacts.

    Command and file errors propagate. Unexpected host command lines or invalid
    disassembly raise ValueError. All outputs belong to the caller's private root.
    """
    tree = root / "build"
    _run(root, "cmake", *_OPTIONS, "-S", root / "src", "-B", tree, "-DENGINE_AOT_DEVICES=" + device)
    _run(root, "ninja", "-C", tree, "-v", "kernel_" + kernel.module)
    binary = tree / "kernels" / DEVICES[device] / (kernel.module + ".bin")
    info = disassemble(root, binary, device, kernel.entry)
    artifacts = [binary, root / "isa/.ze_info", root / f"isa/.text.{kernel.entry}.asm"]
    for obj in kernel.objects:
        # Building the test target directly would also build unrelated modules.
        commands = _run(root, "ninja", "-C", tree, "-t", "commands", obj, capture=True)
        cmd = shlex.split(commands.strip().split("\n")[-1])
        if "-c" not in cmd or "-o" not in cmd or cmd[cmd.index("-o") + 1 :][:1] != [obj]:
            raise ValueError(f"unexpected compiler command for {obj}")
        _run(root, *cmd, cwd=tree)
        artifacts.append(tree / obj)
    return info, artifacts
