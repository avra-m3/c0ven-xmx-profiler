"""Generate legal dense GEMMs from the baseline tile and a hardware envelope."""

from math import isqrt

from profiler.regimes import HardwareEnvelope

_CAP = 256 << 20
_RING_LIMIT = 63
_POLICIES = ("hot", "streaming", "shared-operand", "producer-consumer")


def _align(n: int, step: int, ceiling: int) -> int:
    return max(step, min(ceiling, n // step * step))


def _geometries(hw: HardwareEnvelope, mstep: int, nstep: int, holdout: bool) -> dict:
    p = hw.parallel_groups
    root = isqrt(p)
    scales = {
        "small-grid": (mstep // (3 if holdout else 4), nstep * max(1, root // 2), hw.l2_bytes // 8),
        "many-tiles": (mstep * root * 2, nstep * root, hw.l2_bytes // 2),
        "wide-weights": (mstep * 2 + mstep // 4, nstep * p // 2, hw.l2_bytes * 2),
        "partial-tiles": (mstep * root + mstep // 2, nstep * root + nstep // 2, hw.l2_bytes),
    }
    result = {}
    for name, (m, n, target_weight) in scales.items():
        if holdout:
            m += mstep // 8
            n += 16
            target_weight = target_weight * 5 // 4
        n = min(n, 8192)
        m = min(m, 8192)
        k = _align(target_weight // (2 * n), 32, 8192)
        result[name] = {
            "tokens": m,
            "rows": n,
            "k": k,
            "band": 4 if name == "wide-weights" else 0,
            "mode": 0,
            "half": 0,
            "target_weight_bytes": target_weight,
        }
    return result


def dense_suites(hw: HardwareEnvelope, mstep: int, nstep: int) -> dict:
    """Return disjoint dense timing cases relative to L2 bytes and reference grid size.

    mstep and nstep are baseline tokens and output columns per group (positive
    multiples of 8 and 16). Excluded workloads expose a coverage gap.
    """
    if mstep < 8 or nstep < 16 or mstep % 8 or nstep % 16:
        raise ValueError("invalid reference tile")
    gaps = []
    suites = {"coverage_gaps": gaps}
    for phase in ("exploration", "holdout"):
        cases = _geometries(hw, mstep, nstep, phase == "holdout")
        rows = []
        geometries = [(regime, regime, shape, _POLICIES) for regime, shape in cases.items()]
        # Change only M within the series, but shortlist each scale independently.
        sweep = {**cases["many-tiles"], "rows": cases["many-tiles"]["rows"] + 16}
        sweep["target_weight_bytes"] = 2 * sweep["rows"] * sweep["k"]
        scale = isqrt(hw.parallel_groups)
        shift = mstep // 4 if phase == "holdout" else 0
        for name, level in zip(("small", "medium", "large"), (1, scale, 2 * scale), strict=True):
            m = min(8192, mstep * level + shift)
            geometries.append((f"token-sweep-{name}", "token-sweep", {**sweep, "tokens": m}, ("hot",)))
        for regime, series, requested, policies in geometries:
            shape = {k: v for k, v in requested.items() if k != "target_weight_bytes"}
            target = requested["target_weight_bytes"]
            m, n, k = (shape[x] for x in ("tokens", "rows", "k"))
            w, x, y = 2 * n * k, 2 * m * k, 4 * m * n
            if abs(w - target) >= 2 * n * 32:
                gaps.append(
                    {
                        "phase": phase,
                        "regime": regime,
                        "residency": "all",
                        "reason": "weight footprint clipped by dimension bounds",
                        "target_weight_bytes": target,
                        "actual_weight_bytes": w,
                    }
                )
                if regime == "wide-weights" and w <= hw.l2_bytes:
                    continue
            for policy in policies:
                rotate = (w + x + y) if policy == "streaming" else (x + y)
                # Keep the per-arm traversal independent of the repeating ABBA order.
                crossing = 2 * hw.l2_bytes // rotate + 1
                slots = 1 if policy in ("hot", "producer-consumer") else max(3, crossing | 1)
                size = (
                    w + x + y
                    if policy == "hot"
                    else 2 * w + x + y
                    if policy == "producer-consumer"
                    else (w if policy == "shared-operand" else 0) + slots * rotate
                )
                allocated = size + 128 * slots + 4
                if slots > _RING_LIMIT or allocated > _CAP:
                    gaps.append(
                        {
                            "phase": phase,
                            "regime": regime,
                            "residency": policy,
                            "reason": "buffers exceed fixture budget",
                            "minimum_slots": slots,
                            "bytes": allocated,
                        }
                    )
                    continue
                rows.append(
                    {
                        **shape,
                        "series": series,
                        "weight": 1,
                        "regime": regime,
                        "residency": policy,
                        "ring_slots": slots,
                        "working_set_bytes": size,
                        "reference_groups": ((m + mstep - 1) // mstep) * ((n + nstep - 1) // nstep),
                        "weight_bytes": w,
                    }
                )
        suites[phase] = rows
    return suites
