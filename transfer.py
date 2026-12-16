"""Export a scoped regime model or compare its advice with independent workload data."""

import argparse
import json
from pathlib import Path

from profiler import transfer


def _pairs(pairs: list[tuple[str, object]]) -> dict:
    value = dict(pairs)
    if len(value) != len(pairs):
        raise ValueError("duplicate JSON key")
    return value


def _nonfinite(token: str) -> None:
    raise ValueError(f"invalid JSON number: {token}")


def _json(path: Path) -> dict:
    data = json.loads(path.read_text(), object_pairs_hook=_pairs, parse_constant=_nonfinite)
    if type(data) is not dict:
        raise ValueError("expected a JSON object")
    return data


def _export(folder: Path) -> dict:
    from profiler import regimes
    from profiler.registry import ADAPTERS

    run = folder.parent.parent
    decision = _json(folder / "decision.json")
    built = _json(run / "timing.json")
    scope = decision["scope"]
    adapter = ADAPTERS[scope["kernel"]].regimes
    if adapter is None or decision["suite"] != "regimes" or decision["hardware"] != built["hardware"]:
        raise ValueError("expected a completed regime trial from this timing build")
    suites = built["suites"]
    a = _json(folder / "ranking.json")
    b = (
        _json(folder.with_name(folder.name + "_holdout") / "ranking.json")
        if decision["repeated"]
        else {"phase": "holdout", "scope": scope, "rows": [], "workloads": suites["holdout"]}
    )
    if (
        a["phase"] != "exploration"
        or a["workloads"] != suites["exploration"]
        or b["phase"] != "holdout"
        or b["workloads"] != suites["holdout"]
    ):
        raise ValueError("the rank does not match the timing suite")
    production = decision["production"]
    shortlists = regimes.shortlists(a["rows"], production, a["workloads"], decision["confirm_limit"])
    repeated = list(dict.fromkeys(sid for ids in shortlists.values() for sid in ids))
    if decision["repeated"] != repeated or (repeated and {row["id"] for row in b["rows"]} != {production, *repeated}):
        raise ValueError("the holdout ranks do not match the exploration shortlist")
    groups = regimes.decide(a["rows"], b["rows"], production, a["workloads"], b["workloads"], shortlisted=shortlists)
    if groups != decision["regimes"]:
        raise ValueError("the regime decision does not match its ranks")
    return transfer.build_model(
        scope,
        decision["production"],
        adapter.transfer_axes,
        {"exploration": a, "holdout": b},
        groups,
        decision["coverage"]["instructions"],
    )


def _main() -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    sub = parser.add_subparsers(dest="action", required=True)
    export = sub.add_parser("export", help="freeze a completed paired regime trial")
    export.add_argument("trial", type=Path)
    export.add_argument("--out", type=Path, required=True)
    for name, help_text in (
        ("recommend", "query scoped advisory schedules"),
        ("validate", "score advice on an independent trace"),
    ):
        cmd = sub.add_parser(name, help=help_text)
        cmd.add_argument("model", type=Path)
        cmd.add_argument("trace", type=Path)
        cmd.add_argument("--out", type=Path, required=True)
    args = parser.parse_args()
    try:
        if args.action == "export":
            result = _export(args.trial)
        else:
            action = transfer.recommend if args.action == "recommend" else transfer.validate
            result = action(_json(args.model), _json(args.trace))
        data = json.dumps(result, indent=2, sort_keys=True, allow_nan=False) + "\n"
        with args.out.open("x") as out:
            out.write(data)
    except (KeyError, OSError, TypeError, ValueError) as exc:
        parser.error(str(exc))
    return 0


if __name__ == "__main__":
    raise SystemExit(_main())
