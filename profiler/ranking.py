"""Rank interleaved samples; require independent evidence before nominating a schedule."""

import math
from statistics import median


def _spread(values: list[float]) -> float:
    center = median(values)
    return median(abs(x - center) for x in values) / center


def _summary(samples: list[dict], case: int) -> dict:
    arms = [[s for s in samples if s["case"] == case and s["arm"] == arm] for arm in (0, 1)]
    a, b = [[s["gpu_ns"] for s in arm] for arm in arms]
    if len(a) != len(b) or len(a) < 6 or any(not math.isfinite(x) or x <= 0 for x in a + b):
        raise ValueError("incomplete or invalid sample pair")
    return {
        "baseline_ns": median(a),
        "candidate_ns": median(b),
        "speedup": median(a) / median(b),
        "samples_per_arm": len(a),
        "relative_mad": [_spread(a), _spread(b)],
        "submit_ns": [median(s["submit_ns"] for s in arm) for arm in arms],
    }


def rank(reports: list[dict], workloads: list[dict]) -> list[dict]:
    """Rank complete verified reports, production self-comparison first on input.

    Each workload has positive frequency weight. Return descending aggregate speedup
    with median times in ns, relative median absolute deviations and decision flags.
    Raise ValueError for invalid proof, device, weights or samples.
    """
    weights = [w["weight"] for w in workloads]
    if not reports or not weights or any(w <= 0 or not math.isfinite(w) for w in weights):
        raise ValueError("expected reports and positive weights")
    rows = []
    for report in reports:
        proof = report["proof"]
        if proof["status"] != "PASS" or proof["control"] or report["device"] != reports[0]["device"]:
            raise ValueError("ineligible numerical result or device")
        cases = [_summary(report["samples"], i) for i in range(len(weights))]
        totals = [
            sum(w * c[key] for w, c in zip(weights, cases, strict=True)) for key in ("baseline_ns", "candidate_ns")
        ]
        rows.append(
            {
                "id": report["id"],
                "parameters": report["parameters"],
                "cases": cases,
                "speedup": totals[0] / totals[1],
                "resources": {
                    k: report["isa"][k]
                    for k in (
                        "grf_count",
                        "slm_size",
                        "private_size",
                        "spill_size",
                        "dpas_sites",
                        "required_work_group_size",
                    )
                },
            }
        )
    base = rows[0]
    for i, reference in enumerate(base["cases"]):
        for position, row in enumerate(sorted(rows, key=lambda item: -item["cases"][i]["speedup"]), start=1):
            item = row["cases"][i]
            noise = max(0.01, abs(reference["speedup"] - 1), 3 * max(reference["relative_mad"] + item["relative_mad"]))
            item.update(
                rank=position,
                noise=noise,
                regression=item["speedup"] < 1 - max(0.03, noise),
                unstable=max(reference["relative_mad"] + item["relative_mad"]) > 0.05,
            )
    for row in rows:
        cases = row["cases"]
        weighted_noise = sum(w * c["baseline_ns"] * c["noise"] for w, c in zip(weights, cases, strict=True))
        total = sum(w * c["baseline_ns"] for w, c in zip(weights, cases, strict=True))
        row["noise"] = max(weighted_noise / total, abs(1 - base["speedup"]))
        row["flagged"] = any(c["regression"] or c["unstable"] for c in cases)
        row["promising"] = row is not base and not row["flagged"] and row["speedup"] > 1 + row["noise"]
    return sorted(rows, key=lambda row: -row["speedup"])


def nominate(first: list[dict], repeat: list[dict]) -> str | None:
    """Return the fastest independently confirmed unflagged ID or None to retain production."""
    initial = {r["id"] for r in first if r["promising"]}
    return next((r["id"] for r in repeat if r["id"] in initial and r["promising"]), None)


def _leaders(rows: list[dict], production: str, index: int) -> list[dict]:
    def qualifies(case: dict) -> bool:
        return not case["unstable"] and case["speedup"] > 1 + case["noise"]

    return sorted(
        (r for r in rows if r["id"] != production and qualifies(r["cases"][index])),
        key=lambda r: r["cases"][index]["rank"],
    )


def confirmations(rows: list[dict], production: str, limit: int) -> list[str]:
    """Select up to limit aggregate contenders, plus the best qualifying alternative per shape.

    rows are first-trial ranks. Return unique IDs. If none qualifies, repeat one alternative for exploration.
    """
    ids = [r["id"] for r in rows if r["promising"]][:limit]
    for index in range(len(rows[0]["cases"])):
        leaders = _leaders(rows, production, index)
        if leaders and leaders[0]["id"] not in ids:
            ids.append(leaders[0]["id"])
    return ids or [r["id"] for r in rows if r["id"] != production][:1]


def by_shape(first: list[dict], repeat: list[dict], production: str, workloads: list[dict]) -> list[dict]:
    """Return exact shapes with confirmed IDs and parameters or null for production.

    Both ranks must come from the same GPU model, driver, kernel and ordered workloads.
    A regression on a different shape does not disqualify a local result.
    """
    results = []
    for i, workload in enumerate(workloads):
        eligible = {r["id"] for r in _leaders(first, production, i)}
        winner = next((r for r in _leaders(repeat, production, i) if r["id"] in eligible), None)
        results.append(
            {
                "shape": {k: v for k, v in workload.items() if k != "weight"},
                "winner": winner["id"] if winner else None,
                "parameters": winner["parameters"] if winner else None,
            }
        )
    return results


def search_edges(rows: list[dict], winners: set[str]) -> dict[str, dict[str, str]]:
    """Label winning IDs at the low or high end of each varied parameter in timed rows.

    Compute bounds per tile, excluding compiler policies 0 and 1.
    Rows must contain IDs and a common set of integer parameters. Ignore unknown IDs
    and omit winners with no boundary values. Empty input returns an empty mapping.
    """
    if not rows:
        return {}
    if "tile" in rows[0]["parameters"]:
        groups = {}
        for row in rows:
            params = dict(row["parameters"])
            groups.setdefault(params.pop("tile"), []).append({"id": row["id"], "parameters": params})
        return {key: value for group in groups.values() for key, value in search_edges(group, winners).items()}
    bounds = {}
    for name in rows[0]["parameters"]:
        values = {row["parameters"][name] for row in rows}
        if name == "unroll":
            values -= {0, 1}
        if len(values) > 1:
            bounds[name] = {min(values): "low", max(values): "high"}
    result = {}
    for row in rows:
        if row["id"] not in winners:
            continue
        edges = {k: ends[v] for k, ends in bounds.items() if (v := row["parameters"][k]) in ends}
        if edges:
            result[row["id"]] = edges
    return result
