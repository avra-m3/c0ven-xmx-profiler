"""Hardware-relative workload suites and local decisions from paired measurements."""

from collections.abc import Callable
from dataclasses import dataclass
from statistics import median


@dataclass(frozen=True)
class HardwareEnvelope:
    """Caller-supplied L2 capacity in bytes and estimated independent group capacity.

    The group count sizes a workload grid. It does not assert measured occupancy.
    """

    l2_bytes: int
    parallel_groups: int

    def __post_init__(self) -> None:
        if (
            type(self.l2_bytes) is not int
            or type(self.parallel_groups) is not int
            or not (1 << 20) <= self.l2_bytes <= (64 << 20)
            or not 8 <= self.parallel_groups <= 512
        ):
            raise ValueError("regime generation needs 1-64 MiB L2 and 8-512 parallel groups")


@dataclass(frozen=True)
class RegimeAdapter:
    """Generate suites from hardware and render their paired timing driver.

    generate returns exploration and holdout rows plus coverage_gaps. source
    renders both sets in one driver that accepts the phase as its last argument.
    transfer_axes names continuous workload dimensions; other fields are categorical.
    crossover_fields are additional fixed conditions for single-axis brackets.
    Invalid inputs raise ValueError.
    """

    generate: Callable[[HardwareEnvelope], dict]
    source: Callable[[dict], str]
    transfer_axes: tuple[str, ...] = ()
    crossover_fields: tuple[str, ...] = ()


def group(row: dict) -> tuple[str, str]:
    """Return the regime and residency labels of a workload. Missing labels raise KeyError."""
    return row["regime"], row["residency"]


def paired_evidence(rows: list[dict], reports: list[dict], production: str) -> None:
    """Attach empirical ranges of ABBA block speedups to ranked case rows, in place.

    Input reports must have complete, ordered ABBA samples as validated by timing.
    production identifies the baseline self-pair, whose maximum observed drift
    enlarges the decision margin. Ranges are not statistical confidence intervals.
    """
    for ranked in rows:
        samples = next(report["samples"] for report in reports if report["id"] == ranked["id"])
        for i, case in enumerate(ranked["cases"]):
            ns = [s["gpu_ns"] for s in samples if s["case"] == i]
            ratios = [
                median((a, d)) / median((b, c))
                for a, b, c, d in zip(ns[::4], ns[1::4], ns[2::4], ns[3::4], strict=True)
            ]
            case["paired_range"] = [min(ratios), max(ratios)]
    reference = next(r["cases"] for r in rows if r["id"] == production)
    for row in rows:
        for item, control in zip(row["cases"], reference, strict=True):
            item["noise"] = max(item["noise"], *(abs(r - 1) for r in control["paired_range"]))
            item["regression"] = item["speedup"] < 1 - max(0.03, item["noise"])


def _status(case: dict) -> str:
    low, high = case["paired_range"]
    noise = case["noise"]
    if case["unstable"]:
        return "noisy"
    if case["speedup"] > 1 + noise and low > 1 + noise:
        return "win"
    if case["regression"] or high < 1 - max(0.03, noise):
        return "regression"
    return "uncertain"


def _group_scores(rows: list[dict], workloads: list[dict], production: str) -> dict:
    scores = {}
    for key in dict.fromkeys(map(group, workloads)):
        slots = [i for i, w in enumerate(workloads) if group(w) == key]
        local = []
        for row in rows:
            if row["id"] == production:
                continue
            cases = [row["cases"][i] for i in slots]
            statuses = [_status(c) for c in cases]
            status = next(s for s in ("regression", "noisy", "uncertain", "win") if s in statuses)
            local.append(
                {
                    "id": row["id"],
                    "parameters": row["parameters"],
                    "status": status,
                    "worst_speedup": min(c["speedup"] for c in cases),
                }
            )
        scores[key] = sorted(local, key=lambda r: (-r["worst_speedup"], r["id"]))
    return scores


def retain(ranked: list[dict], production: str, workloads: list[dict], limit: int) -> list[str]:
    """Select up to limit qualifying candidates per regime and residency, without global pruning.

    A candidate qualifies only if every case in the group shows a stable paired win.
    Returns unique schedule IDs for disjoint holdout; an empty list requests no alternative.
    """
    scores = _group_scores(ranked, workloads, production)
    return list(
        dict.fromkeys(
            r["id"] for group_rows in scores.values() for r in [s for s in group_rows if s["status"] == "win"][:limit]
        )
    )


def decide(
    first: list[dict], holdout: list[dict], production: str, exploration: list[dict], unseen: list[dict]
) -> list[dict]:
    """Join local ranks with their disjoint holdout ranks. Return no cross-regime winner.

    Both ranks require paired evidence. Candidate scores include observed worst
    median speedup per group. Only candidates that win in both phases can lead.
    """
    initial = _group_scores(first, exploration, production)
    repeat = _group_scores(holdout, unseen, production)
    results = []
    for (regime, residency), rows in initial.items():
        qualified = {r["id"] for r in rows if r["status"] == "win"}
        checks = repeat.get((regime, residency), [])
        leader = next((r for r in checks if r["status"] == "win" and r["id"] in qualified), None)
        results.append(
            {
                "regime": regime,
                "residency": residency,
                "exploration": rows,
                "holdout": checks,
                "winner": leader["id"] if leader else None,
                "parameters": leader["parameters"] if leader else None,
                "status": "confirmed" if leader else "inconclusive",
            }
        )
    return results
