"""A scoped lookup model and independent validation for paired regime measurements."""

from collections import Counter
from statistics import median

from profiler.spec import schedule_id

_SCHEMA = 1
_DERIVED = {"weight", "working_set_bytes", "reference_groups", "weight_bytes", "series"}
_PHASES = {"exploration", "holdout", "reserved_holdout"}


def _record(value: object, label: str) -> dict:
    if type(value) is not dict:
        raise ValueError(f"{label} must be an object")
    return value


def _list(value: object, label: str) -> list:
    if type(value) is not list:
        raise ValueError(f"{label} must be an array")
    return value


def _label(value: object) -> str:
    if type(value) is not str or not value:
        raise ValueError("expected a nonempty string")
    return value


def _positive(value: object) -> float:
    if type(value) not in (float, int) or not 0 < value <= 1e15:
        raise ValueError("invalid positive duration or speedup")
    return value


def _digest(value: object) -> str:
    digest = _label(value)
    if len(digest) != 64 or any(c not in "0123456789abcdef" for c in digest):
        raise ValueError("expected a lowercase SHA-256 digest")
    return digest


def _workload(row: dict, *, training: bool = True) -> dict:
    row = _record(row, "workload")
    result = {k: v for k, v in row.items() if k not in _DERIVED}
    for key, value in result.items():
        _label(key)
        if type(value) is str:
            _label(value)
        elif type(value) is not int or not 0 <= value <= (1 << 53) - 1:
            raise ValueError("workload values must be labels or nonnegative integers")
    _label(result["residency"])
    if training or "regime" in result:
        _label(result["regime"])
    return result


def _region(workload: dict) -> tuple[str, str]:
    return _label(workload["regime"]), _label(workload["residency"])


def _key(workload: dict) -> tuple:
    # A regime label cannot make the same launch an unseen workload.
    return tuple(sorted((k, v) for k, v in workload.items() if k != "regime"))


def _measurement(case: dict) -> dict:
    median_a = _positive(case["baseline_ns"])
    median_b = _positive(case["candidate_ns"])
    low, high = map(_positive, _list(case["paired_range"], "paired range"))
    noise = case["noise"]
    if (
        type(noise) not in (float, int)
        or not 0 <= noise <= 1e15
        or type(case["samples_per_arm"]) is not int
        or case["samples_per_arm"] < 6
        or low > high
        or case["unstable"] is not False
        or case["regression"] is not False
        or min(median_a / median_b, low) <= 1 + noise
    ):
        raise ValueError("regime winner lacks a stable paired win")
    return {
        "baseline_ns": median_a,
        "candidate_ns": median_b,
        "paired_range": [low, high],
        "noise": noise,
        "samples_per_arm": case["samples_per_arm"],
        "unstable": False,
        "regression": False,
    }


def _scope(scope: dict) -> dict:
    scope = _record(scope, "scope")
    for key in ("architecture", "chip", "kernel", "revision"):
        _label(scope[key])
    gpu = _record(scope["gpu"], "scope GPU")
    for key in ("ip", "driver"):
        _label(gpu[key])
    if type(gpu["device_id"]) is not int or not 0 < gpu["device_id"] <= 0xFFFFFFFF:
        raise ValueError("scope requires a numeric GPU device ID")
    return scope


def _schema(workload: dict) -> dict[str, type]:
    return {k: type(v) for k, v in workload.items() if k != "regime"}


def _check_model(model: dict) -> dict[str, type]:
    _scope(model["scope"])
    if type(model["schema"]) is not int or model["schema"] != _SCHEMA:
        raise ValueError("unsupported transfer model schema")
    prod = _label(model["production"])
    schedules = _record(model["schedules"], "schedules")
    instructions = _record(model["instructions"], "instructions")
    if prod not in schedules or schedules.keys() != instructions.keys():
        raise ValueError("model needs a baseline and a digest for every schedule")
    baseline_params = _record(schedules[prod], "baseline schedule parameters")
    for sid, params in schedules.items():
        params = _record(params, "schedule parameters")
        if (
            params.keys() != baseline_params.keys()
            or any(not k or type(v) is not int for k, v in params.items())
            or sid != schedule_id(model["scope"]["kernel"], params)
        ):
            raise ValueError("schedule ID does not match its parameters")
        _digest(instructions[sid])

    axes = [_label(a) for a in _list(model["axes"], "axes")]
    if len(set(axes)) != len(axes):
        raise ValueError("expected distinct workload axes")
    seen = set()
    groups = {}
    schema = None
    present = set()
    for point in _list(model["workloads"], "model workloads"):
        _record(point, "model workload")
        w = _workload(point["shape"])
        fields = _schema(w)
        if w != point["shape"] or (schema is not None and fields != schema):
            raise ValueError("model workload fields and types must match")
        schema = fields
        if any(schema.get(axis) is not int for axis in axes):
            raise ValueError("workload axes must be integer dimensions")
        key = _key(w)
        phase, sid = point["phase"], point["schedule"]
        if phase not in _PHASES or key in seen:
            raise ValueError("invalid phase or duplicate workload")
        present.add(phase)
        seen.add(key)
        groups.setdefault(_region(w), []).append((phase, sid))
        if sid is None:
            if point["measurement"] is not None:
                raise ValueError("unconfirmed workload has winner measurements")
            continue
        if sid == prod or sid not in schedules or phase == "reserved_holdout":
            raise ValueError("invalid workload schedule")
        evidence = _record(point["measurement"], "paired measurement")
        if _measurement(evidence) != evidence:
            raise ValueError("unexpected paired measurement fields")

    for rows in groups.values():
        phases = {p for p, _ in rows}
        ids = {sid for _, sid in rows}
        if ids != {None} and (len(ids) != 1 or phases != {"exploration", "holdout"}):
            raise ValueError("regime winner needs consistent evidence in both phases")
    if "exploration" not in present or len(present) != 2:
        raise ValueError("model needs exploration and one holdout phase")
    return schema


def build_model(
    scope: dict,
    production: str,
    axes: tuple[str, ...],
    phases: dict[str, dict],
    decisions: list[dict],
    instructions: dict[str, str],
) -> dict:
    """Export data-only recommendations from verified regime ranks and decisions.

    Scope is the measured target, GPU and build identity. Production is its baseline
    schedule ID. Axes lists workload fields eligible for bounded interpolation.
    Phases maps exploration and holdout to rank artifacts with matching scopes,
    workloads and rows; decisions are the corresponding regime decisions. An
    unmeasured holdout supplies its reserved workloads and no rank rows.
    Instructions maps all ranked IDs to their compared ISA SHA-256 digests.

    Return a JSON-compatible model. Unconfirmed regions have no alternative.
    Reject inconsistent evidence with ValueError or KeyError.
    """
    scope = _scope(scope)
    axes = sorted({_label(a) for a in axes})
    if {"regime", "residency", *_DERIVED}.intersection(axes):
        raise ValueError("axes must be workload dimensions")
    chosen = {_region(entry): entry for entry in decisions}
    if len(chosen) != len(decisions):
        raise ValueError("duplicate regime decision")
    model = {
        "schema": _SCHEMA,
        "scope": scope,
        "production": _label(production),
        "axes": axes,
        "schedules": {},
        "workloads": [],
        "instructions": {},
    }
    seen = {}
    for phase in ("exploration", "holdout"):
        rank = phases[phase]
        if rank["scope"] != scope:
            raise ValueError("regime evidence scope changed")
        cases = rank["workloads"]
        rows = {r["id"]: r for r in rank["rows"]}
        if len(rows) != len(rank["rows"]) or any(sid not in instructions for sid in rows):
            raise ValueError("ranked IDs are duplicated or missing instruction digests")
        reserved = phase == "holdout" and not rows
        if not reserved and production not in rows:
            raise ValueError("expected distinct ranked IDs and a baseline")
        for sid, row in rows.items():
            params = row["parameters"]
            model["instructions"][sid] = _digest(instructions[sid])
            if model["schedules"].setdefault(sid, params) != params:
                raise ValueError("schedule parameters changed across phases")
            if len(row["cases"]) != len(cases):
                raise ValueError("incomplete rank evidence")
        for i, raw in enumerate(cases):
            w = _workload(raw)
            region = _region(w)
            if phase == "exploration" and region not in chosen:
                raise ValueError("expected a decision for each exploration workload")
            if _key(w) in seen:
                raise ValueError("duplicate workload or overlap between exploration and holdout")
            seen[_key(w)] = phase
            choice = chosen.get(region)
            sid = choice["winner"] if choice is not None else None
            if sid is not None and (
                sid == production
                or sid not in rows
                or choice["status"] != "confirmed"
                or choice["parameters"] != rows[sid]["parameters"]
            ):
                raise ValueError("inconsistent regime winner")
            model["workloads"].append(
                {
                    "shape": w,
                    "phase": "reserved_holdout" if reserved else phase,
                    "schedule": sid,
                    "measurement": _measurement(rows[sid]["cases"][i]) if sid is not None else None,
                }
            )
    _check_model(model)
    return model


def _predict(model: dict, w: dict) -> dict:
    axes = model["axes"]
    context = {k: v for k, v in w.items() if k not in {*axes, "regime"}}
    groups = {}
    fallback = {"schedule": model["production"], "kind": "outside_support"}
    for point in model["workloads"]:
        p = point["shape"]
        if p.keys() - {"regime"} != w.keys() - {"regime"} or any(p[k] != v for k, v in context.items()):
            continue
        if "regime" in w and p["regime"] != w["regime"]:
            continue
        if _key(p) == _key(w):
            if point["schedule"] is None:
                return {**fallback, "kind": "no_confirmed_win"}
            return {"schedule": point["schedule"], "kind": "measured", **point["measurement"]}
        groups.setdefault(p["regime"], []).append(point)
    supported = []
    for points in groups.values():
        if not axes or {p["phase"] for p in points} != {"exploration", "holdout"}:
            continue
        limits = {k: (min(p["shape"][k] for p in points), max(p["shape"][k] for p in points)) for k in axes}
        if all(low <= w[k] <= high for k, (low, high) in limits.items()):
            supported.append((points, limits))
    if not supported:
        return fallback
    if len(supported) != 1:
        return {**fallback, "kind": "ambiguous_support"}
    points, limits = supported[0]
    ids = {p["schedule"] for p in points}
    if len(ids) != 1 or None in ids:
        return {**fallback, "kind": "no_confirmed_win"}

    def distance(point: dict) -> float:
        return sum(abs(point["shape"][k] - w[k]) / max(1, high - low) for k, (low, high) in limits.items())

    point = min(points, key=distance)
    nearest = point["measurement"]
    return {
        "schedule": point["schedule"],
        "kind": "estimated",
        "nearest_shape": point["shape"],
        "estimated_speedup": nearest["baseline_ns"] / nearest["candidate_ns"],
    }


def _read(model: dict, trace: dict) -> list[dict]:
    if (
        type(model["schema"]) is not int
        or model["schema"] != _SCHEMA
        or type(trace["schema"]) is not int
        or trace["schema"] != _SCHEMA
        or _scope(model["scope"]) != _scope(trace["scope"])
    ):
        raise ValueError("trace and model must have the same supported schema and scope")
    schema = _check_model(model)
    out = []
    seen = set()
    for row in _list(trace["workloads"], "trace workloads"):
        w = _workload(row["shape"], training=False)
        k = _key(w)
        if _schema(w) != schema:
            raise ValueError("trace workload fields and types must match the model")
        if k in seen:
            raise ValueError("expected unique trace workloads")
        seen.add(k)
        out.append({**row, "shape": w})
    if not out:
        raise ValueError("trace contains no workloads")
    return out


def recommend(model: dict, trace: dict) -> dict:
    """Apply a frozen model to trace workloads without reading observations.

    Model is the data-only export. Trace supplies matching schema and scope,
    and workloads with shape objects. Return per-workload schedule IDs and
    support labels. Unsupported workloads keep production. Invalid inputs raise
    ValueError or KeyError. Recommendations do not modify the model.
    """
    return {
        "schema": _SCHEMA,
        "scope": model["scope"],
        "workloads": [{"shape": row["shape"], **_predict(model, row["shape"])} for row in _read(model, trace)],
    }


def _observe(values: dict, instructions: dict) -> dict:
    values = _record(values, "observations")
    observed = {}
    for sid, evidence in values.items():
        digest = _digest(evidence["instructions"])
        if sid in instructions and digest != instructions[sid]:
            raise ValueError("observed schedule instruction digest does not match the model")
        ns = list(map(_positive, _list(evidence["gpu_ns"], "schedule durations")))
        if len(ns) < 6:
            raise ValueError("an observed schedule needs at least six durations")
        observed[_label(sid)] = median(ns)
    return observed


def validate(model: dict, trace: dict) -> dict:
    """Score frozen predictions on unseen workloads against observed GPU durations.

    Trace has the recommendation request format plus observations maps from
    schedule IDs to independent gpu_ns samples and instruction digests. Cases with fewer than two
    schedules, or missing production or recommendation timing, are not scored.
    Exact training or holdout matches do not count as unseen. Return rows and
    coverage, hit rate and regret summaries; never learn from the trace.
    Invalid inputs raise ValueError or KeyError.
    """
    report = recommend(model, trace)
    trained = {_key(row["shape"]): row["phase"] for row in model["workloads"]}
    counts = Counter()
    policy = []
    alternatives = []
    for row, query in zip(report["workloads"], trace["workloads"], strict=True):
        shape = row["shape"]
        counts[row["kind"]] += 1
        observed = _observe(query.get("observations", {}), model["instructions"])
        if _key(shape) in trained:
            row["score"] = "reserved_holdout" if trained[_key(shape)] == "reserved_holdout" else "used_by_model"
            continue
        counts["unseen"] += 1
        if row["kind"] not in ("outside_support", "ambiguous_support"):
            counts["covered_unseen"] += 1
        if row["kind"] == "estimated":
            counts["estimated_unseen"] += 1
        sid = row["schedule"]
        if len(observed) < 2 or model["production"] not in observed or sid not in observed:
            row["score"] = "missing_observations"
            continue
        oracle = min(observed.values())
        regret = (observed[sid] - oracle) / oracle
        row.update(score="scored", regret=regret, hit=regret == 0, observed_median_ns=observed)
        policy.append(regret)
        if row["kind"] == "estimated":
            alternatives.append(regret)

    def metrics(regret: list[float]) -> dict:
        return {
            "scored": len(regret),
            "hit_rate": sum(r == 0 for r in regret) / len(regret) if regret else None,
            "median_regret": median(regret) if regret else None,
            "worst_regret": max(regret) if regret else None,
        }

    report["summary"] = {
        "workloads": len(report["workloads"]),
        **{
            key: counts[key]
            for key in (
                "unseen",
                "covered_unseen",
                "estimated_unseen",
                "measured",
                "estimated",
                "no_confirmed_win",
                "outside_support",
                "ambiguous_support",
            )
        },
        "unseen_policy": metrics(policy),
        "unseen_estimates": metrics(alternatives),
    }
    return report
