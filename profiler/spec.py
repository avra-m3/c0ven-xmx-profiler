"""Schedule enumeration and the contract between a kernel and the offline runner."""

import json
from collections.abc import Callable, Iterator
from dataclasses import dataclass
from hashlib import sha256
from itertools import product
from pathlib import Path

Schedule = dict[str, int]


@dataclass(frozen=True)
class Kernel:
    """One native module stem and entry, with host object targets relative to the build.

    architecture limits the kernel to a GPU family. Each axis lists legal integers.
    The baseline must reproduce the original bytes.
    constraints returns reasons to reject a schedule. apply edits only the private
    tree and raises ValueError on source drift. screen checks the ISA report and
    returns rejection reasons. Neither check changes its inputs.
    """

    architecture: str
    name: str
    module: str
    entry: str
    objects: tuple[str, ...]
    axes: dict[str, tuple[int, ...]]
    baseline: Schedule
    constraints: Callable[[Schedule], list[str]]
    apply: Callable[[Path, Schedule], None]
    screen: Callable[[Schedule, dict], list[str]]


def schedule_id(kernel_name: str, parameters: Schedule) -> str:
    """Return the stable ID of integer parameters for a named kernel.

    This is an identity, not a legality check. Parameters must be JSON-serializable.
    """
    key = json.dumps([kernel_name, parameters], sort_keys=True, separators=(",", ":"))
    return sha256(key.encode()).hexdigest()[:24]


def candidates(kernel: Kernel, explicit: list[Schedule] | None = None) -> Iterator[dict]:
    """Yield distinct schedules with stable IDs, baseline first, including invalid rows.

    None requests the Cartesian product. Explicit rows must name every axis exactly
    once and use integers; a malformed row raises ValueError.
    """
    axes = kernel.axes
    cases = (
        explicit
        if explicit is not None
        else [dict(zip(axes, values, strict=True)) for values in product(*axes.values())]
    )
    seen = set()
    for params in [kernel.baseline, *cases]:
        if (
            not isinstance(params, dict)
            or params.keys() != axes.keys()
            or any(type(v) is not int for v in params.values())
        ):
            raise ValueError(f"expected integer fields: {', '.join(axes)}")
        key = tuple(sorted(params.items()))
        if key in seen:
            continue
        seen.add(key)
        reasons = [f"{k}={v} outside {axes[k]}" for k, v in params.items() if v not in axes[k]]
        yield {
            "id": schedule_id(kernel.name, params),
            "parameters": params,
            "baseline": params == kernel.baseline,
            "rejected": reasons or kernel.constraints(params),
        }
