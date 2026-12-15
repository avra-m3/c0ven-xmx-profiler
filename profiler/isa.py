"""Read the execution environment and instruction stream from an ocloc dump."""

import re
from hashlib import sha256
from pathlib import Path

_FIELDS = ("simd_size", "grf_count", "slm_size", "private_size", "spill_size", "barrier_count")


def inspect(dump: Path, entry: str, binary: Path) -> dict:
    """Read one entry in dump and hash its native binary. Sizes are bytes.

    Missing fields are None. Malformed or ambiguous entries and missing EOT
    raise ValueError. File errors propagate. DPAS counts are static.
    """
    meta = (dump / ".ze_info").read_text().split("kernels_misc_info:")[0]
    entries = re.split(r"(?m)^  - name: +", meta)[1:]
    matches = [item for item in entries if item.splitlines()[0].strip() == entry]
    if len(matches) != 1:
        raise ValueError(f"expected one entry for {entry}")
    env = re.search(r"(?m)^    execution_env: *\n((?:      .*\n?)+)", matches[0])
    if not env:
        raise ValueError(f"missing execution_env for {entry}")
    fields = {}
    for line in env[1].splitlines():
        key, _, value = line.strip().partition(":")
        if key in fields:
            raise ValueError(f"duplicate metadata: {key}")
        fields[key] = value.strip()
    info = {key: int(fields[key]) if key in fields else None for key in _FIELDS}
    group = fields.get("required_work_group_size")
    info["required_work_group_size"] = None if group is None else [int(n) for n in group.strip("[]").split(",")]

    asm = (dump / f".text.{entry}.asm").read_bytes()
    lines = asm.splitlines()
    ends = [i for i, line in enumerate(lines) if b"end of thread" in line]
    if not ends:
        raise ValueError(f"missing end of thread for {entry}")
    # Trailing padding can vary between equivalent builds.
    code = b"\n".join(lines[: ends[-1] + 1])
    info.update(
        dpas_sites=len(re.findall(rb"(?m)^[ \t]*(?:\([^)]+\)\s+)?dpas\w*\.", code)),
        through_eot_sha256=sha256(code).hexdigest(),
        asm_sha256=sha256(asm).hexdigest(),
        binary_sha256=sha256(binary.read_bytes()).hexdigest(),
        execution_env=fields,
        target_sha256=sha256((dump / ".note.intelgt.compat").read_bytes()).hexdigest(),
        options_sha256=sha256((dump / ".misc.buildOptions").read_bytes()).hexdigest(),
    )
    return info


def differences(actual: dict, reference: dict) -> list[str]:
    """Return baseline mismatches by field, excluding full hashes that include padding."""
    return [
        f"baseline mismatch: {key}"
        for key in reference
        if key not in ("asm_sha256", "binary_sha256") and actual.get(key) != reference[key]
    ]
