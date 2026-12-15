"""Architecture compatibility and chip-scoped search inputs. Timing evidence stays with its trial."""

from profiler.spec import Kernel, Schedule, candidates

# ocloc target -> (architecture, Level Zero IP)
TARGETS = {"bmg-g21": ("xe2", "20.1.0"), "bmg-g31": ("xe2", "20.2.0")}


def target(kernel: Kernel, chip: str) -> dict:
    """Return the search scope for kernel and ocloc chip. Reject unsupported architectures or chips."""
    if chip not in TARGETS or TARGETS[chip][0] != kernel.architecture:
        raise ValueError(f"{kernel.name} does not support {chip}")
    return {"architecture": kernel.architecture, "chip": chip, "kernel": kernel.name}


def shortlist(kernel: Kernel, chip: str, hints: dict) -> list[Schedule]:
    """Read schedule parameters for the same kernel and chip. Reject foreign, empty or invalid lists."""
    scope = target(kernel, chip)
    if (
        not isinstance(hints, dict)
        or hints.keys() != scope.keys() | {"candidates"}
        or any(hints[k] != v for k, v in scope.items())
    ):
        raise ValueError("expected chip hints for this architecture, chip and kernel")
    rows = hints["candidates"]
    if not isinstance(rows, list) or not rows or any(r["rejected"] for r in candidates(kernel, rows)):
        raise ValueError("expected a nonempty list of valid chip candidates")
    return rows


def measured_scope(kernel: Kernel, manifest: dict, gpu: dict) -> dict:
    """Bind a measurement to its build revision, chip and observed GPU model and driver.

    Reject an inconsistent kernel, IP or missing device identity with ValueError or KeyError.
    """
    chip = manifest["device"]
    scope = target(kernel, chip)
    if manifest["kernel"] != kernel.name or gpu["ip"] != TARGETS[chip][1] or not gpu["device_id"] or not gpu["driver"]:
        raise ValueError("measurement does not match the selected target")
    return {**scope, "revision": manifest["revision"], "gpu": gpu}
