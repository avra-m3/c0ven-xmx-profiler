"""Run one adaptive exploration over verified native schedules."""

from collections.abc import Callable
from pathlib import Path

from profiler import regime_search
from profiler.correctness import screened, verified
from profiler.regimes import group


def measure(
    run: Path,
    trial: str,
    workloads: list[dict],
    production: str,
    budget: int,
    measure_batch: Callable[[str, set[str]], tuple[list[dict], list[dict]]],
) -> tuple[list[dict], list[dict], dict]:
    """Time a bounded cohort with a production control for each batch.

    run holds the verified schedule plan. workloads gives the exploration case
    order. measure_batch takes a fresh trial identifier prefixed with trial and
    selected alternatives; it returns raw paired reports and scoped rankings.
    Return raw reports (one per ID), pooled ranks and the selection log. Reject
    inconsistent timing scope or missing proofs. File and subprocess errors propagate.
    """
    plan = []
    for manifest, row in screened(run):
        verified(run, manifest, row)
        plan.append(row)

    all_reports = {}

    def batch(index: int, selected: set[str]) -> list[dict]:
        reports, ranks = measure_batch(f"{trial}_batch_{index}", selected)
        if not reports or reports[0]["id"] != production:
            raise ValueError("adaptive batch missing production")
        if all_reports and all_reports[production]["device"] != reports[0]["device"]:
            raise ValueError("device environment changed between adaptive batches")
        for report in reports:
            all_reports.setdefault(report["id"], report)
        return ranks

    ranks, selection = regime_search.explore(plan, production, workloads, budget, batch, group=group)
    for index, item in enumerate(selection["batches"]):
        item["trial"] = f"{trial}_batch_{index}"
    return list(all_reports.values()), ranks, selection
