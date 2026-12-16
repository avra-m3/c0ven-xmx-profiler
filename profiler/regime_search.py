"""Budgeted timing and evidence for a workload suite."""

from collections.abc import Callable, Iterable
from itertools import pairwise
from math import isfinite

from profiler.adapter import Work
from profiler.calibration import roofline


def _lead(row: dict, indexes: list[int]) -> float:
    cases = [row["cases"][i] for i in indexes]
    if any(c["unstable"] for c in cases):
        return 0.0
    return min(min(c["speedup"], c["paired_range"][0]) - c["noise"] for c in cases)


def explore(
    plan: list[dict],
    production: str,
    workloads: list[dict],
    budget: int,
    measure: Callable[[int, set[str]], list[dict]],
    batch_size: int = 4,
    group: Callable[[dict], tuple[str, ...]] = lambda w: (w["regime"],),
) -> tuple[list[dict], dict]:
    """Time up to budget distinct alternatives, with a production control per batch.

    plan lists distinct verified IDs and integer schedule parameters. workloads
    gives the ordered case index and regime labels. measure takes a zero-based
    batch number and the selected alternative IDs; it returns rank rows for those
    IDs and production using fresh interleaved samples. batch_size caps alternatives
    per batch. group supplies the local ranking key, defaulting to the regime
    label alone. Return pooled rank rows (production first) and a selection log.
    Raise ValueError for an invalid contract or incomplete batch.
    """
    ids = {row["id"]: row["parameters"] for row in plan}
    if (
        budget < 1
        or batch_size < 1
        or len(ids) != len(plan)
        or production not in ids
        or not workloads
        or any(ids[production].keys() != params.keys() for params in ids.values())
        or any(type(v) is not int for params in ids.values() for v in params.values())
    ):
        raise ValueError("invalid adaptive search inputs")
    axes = {k: sorted({p[k] for p in ids.values()}) for k in ids[production]}
    coordinates = {i: tuple(values.index(p[k]) for k, values in axes.items()) for i, p in ids.items()}

    def distance(a: str, b: str) -> int:
        return sum(abs(x - y) for x, y in zip(coordinates[a], coordinates[b], strict=True))

    regimes = {}
    for index, workload in enumerate(workloads):
        regimes.setdefault(group(workload), []).append(index)
    pending = set(ids) - {production}
    rows, batches = {}, []
    used = {production}
    exploit = 0
    turn = 0
    count = min(budget, len(pending))
    while count > 0 or not batches:
        batch = {}
        # Give each explored axis extreme a chance through maximin seed spacing.
        # Subsequent batches alternate coverage and neighbours of regime leaders.
        width = batch_size if batches else min(batch_size, max(1, budget // 3))
        for _ in range(min(width, count)):
            if batches and (turn - len(batches[0]["selected"])) % 2 == 0:
                leaders = [
                    (regime, leader)
                    for regime, indexes in regimes.items()
                    if _lead(leader := max(rows.values(), key=lambda row: (_lead(row, indexes), row["id"])), indexes)
                    > 1
                    and leader["id"] != production
                ]
                if leaders:
                    regime, row = leaders[exploit % len(leaders)]
                    exploit += 1
                    leader = row["id"]
                    key = min(pending, key=lambda i: (distance(i, leader), i))
                    reason = {"strategy": "neighbour", "group": list(regime), "leader": leader}
                else:
                    key = None
            else:
                key = None
            if key is None:
                key = min(pending, key=lambda i: (-min(distance(i, j) for j in used), i))
                reason = {"strategy": "coverage"}
            turn += 1
            used.add(key)
            batch[key] = reason
            pending.remove(key)
            count -= 1
        result = measure(len(batches), set(batch))
        expected = {production, *batch}
        if len(result) != len(expected) or {r["id"] for r in result} != expected:
            raise ValueError("incomplete adaptive timing batch")
        for row in result:
            if row["parameters"] != ids[row["id"]] or len(row["cases"]) != len(workloads):
                raise ValueError("adaptive timing inputs drifted")
            if row["id"] == production:
                rows.setdefault(production, row)
            else:
                rows[row["id"]] = row
        batches.append({"selected": batch})
    # Per-case rank fields from the original batches referred to different candidate sets.
    ranked = list(rows.values())
    for i in range(len(workloads)):
        for position, row in enumerate(sorted(ranked, key=lambda r: (-r["cases"][i]["speedup"], r["id"])), 1):
            row["cases"][i]["rank"] = position
    return [rows[production], *(r for r in ranked if r["id"] != production)], {
        "budget": budget,
        "batch_size": batch_size,
        "batches": batches,
        "untimed": sorted(pending),
        "exhaustive": not pending,
    }


def crossovers(
    rows: list[dict], workloads: list[dict], production: str, axes: tuple[str, ...], fixed_fields: Iterable[str] = ()
) -> list[dict]:
    """Bracket reliable preference changes against production along single-axis slices.

    rows contains ranks and cases; workload fields in axes are numeric shape
    dimensions. Hold all other axes, residency and fixed_fields constant. Return adjacent measured
    bounds, no interpolated threshold. Ignore unstable or ambiguous endpoints.
    Raise ValueError if workload axes are not distinct or bounds are duplicated.
    """
    fixed_fields = tuple(fixed_fields)
    if len(set((*axes, *fixed_fields))) != len(axes) + len(fixed_fields):
        raise ValueError("duplicate crossover axes or fixed fields")
    brackets = []
    for axis in axes:
        slices = {}
        for i, w in enumerate(workloads):
            key = (w["residency"], tuple((k, w[k]) for k in (*axes, *fixed_fields) if k != axis))
            slices.setdefault(key, []).append((w[axis], i))
        for (residency, fixed), points in slices.items():
            points.sort()
            if len({x for x, _ in points}) != len(points):
                raise ValueError("duplicate crossover point")
            for (low, i), (high, j) in pairwise(points):
                for row in rows:
                    if row["id"] == production:
                        continue
                    a, b = (row["cases"][p] for p in (i, j))
                    if a["unstable"] or b["unstable"]:
                        continue
                    wins = tuple(min(c["speedup"], c["paired_range"][0]) > 1 + c["noise"] for c in (a, b))
                    losses = tuple(max(c["speedup"], c["paired_range"][1]) < 1 - max(0.03, c["noise"]) for c in (a, b))
                    if (wins[0] and losses[1]) or (losses[0] and wins[1]):
                        brackets.append(
                            {
                                "axis": axis,
                                "fixed": dict(fixed),
                                "residency": residency,
                                "candidate": row["id"],
                                "bounds": [low, high],
                                "speedup": [a["speedup"], b["speedup"]],
                                "paired_ranges": [a["paired_range"], b["paired_range"]],
                                "preferred": [row["id"] if win else production for win in wins],
                            }
                        )
    return brackets


def diagnostics(
    rows: list[dict], workloads: list[dict], estimate: Callable[[dict], Work], rates: dict | None = None
) -> list[dict]:
    """Summarise paired medians, native metadata and estimated work for every row.

    estimate supplies precision and logical FLOPs/bytes per launch via Work. rates
    optionally holds GPU-matched calibration values in units/ns. Results
    tag the provenance of each field. Neither logical traffic nor the absence of
    hardware counters is evidence that a workload is compute or memory bound.
    Raise ValueError for invalid time/work; propagate adapter errors.
    """
    output = []
    for row in rows:
        for workload, case in zip(workloads, row["cases"], strict=True):
            work = estimate(workload)
            ns = case["candidate_ns"]
            if any(not isfinite(v) or v <= 0 for v in (ns, work.flops, work.traffic)):
                raise ValueError("invalid work or GPU time")
            values = {
                "id": row["id"],
                "workload": workload,
                "measured": {"gpu_ns": ns, "submit_ns": case["submit_ns"][1], "relative_mad": case["relative_mad"][1]},
                "static": {name: value for name, value in row["resources"].items() if value is not None},
                "estimated": {
                    "useful_matrix_flops": work.flops,
                    "logical_bytes": work.traffic,
                    "useful_gflops": work.flops / ns,
                    "logical_gb_s": work.traffic / ns,
                    "flops_per_logical_byte": work.flops / work.traffic,
                    "precision": work.precision,
                },
                "unavailable": ["dram_bytes", "cache_hits", "active_workgroups", "stall_reasons"],
            }
            if rates is not None:
                model = roofline(work, ns, rates)
                values["estimated"]["roofline"] = {
                    k: model[k] for k in ("estimated_compute_ns", "estimated_transfer_ns", "model_limit")
                }
            else:
                values["unavailable"].append("matched_reference_rates")
            output.append(values)
    return output
