"""Build a kernel timing driver or run a paired search followed by an independent confirmation."""

import argparse
import json
from pathlib import Path
from subprocess import CalledProcessError

from profiler import adaptive, calibration, ranking, regime_search, regimes, report, timing
from profiler.correctness import verified
from profiler.offline import _write
from profiler.registry import ADAPTERS, KERNELS
from profiler.spec import candidates
from profiler.targets import measured_scope, target


def _coverage(manifest: dict, first: list[dict]) -> dict:
    kernel = KERNELS[manifest["kernel"]]
    grid = {r["id"] for r in candidates(kernel) if not r["rejected"]}
    planned = {r["id"] for r in manifest["plan"] if not r["rejected"]}
    timed = {r["id"] for r in first}
    return {
        "grid": len(grid),
        "not_requested": len(grid - planned),
        "planned_not_timed": sorted(planned - timed),
        "independent_alternatives": len(timed) - 1,
        "instructions": {r["id"]: r["isa"]["through_eot_sha256"] for r in first},
    }


def _regime_trial(args: argparse.Namespace, run: Path, manifest: dict, baseline: dict, spec: dict) -> None:
    if not args.trial.isidentifier():
        raise ValueError("use an identifier for the trial")
    completed = {}
    reference = None
    calibration_hash = None
    if args.calibrated_diagnostics:
        _, proof = verified(run, manifest, baseline)
        reference, calibration_hash = calibration.verified_rates(run, manifest, proof)

    def measure(phase: str, trial: str, selected: set[str] | None = None) -> tuple[list[dict], list[dict]]:
        workloads = spec["suites"][phase]
        raw = timing.measure(
            run, args.launcher.resolve(), args.timeout, args.rounds, trial, selected, args.resume, phase=phase
        )
        scope = measured_scope(KERNELS[manifest["kernel"]], manifest, raw[0]["device"])
        if completed and completed["scope"] != scope:
            raise ValueError("timing environment changed between batches or phases")
        if reference is not None and reference["gpu"] != scope["gpu"]:
            raise ValueError("diagnostic calibration environment differs from timing")
        completed["scope"] = scope
        ranked = ranking.rank(raw, workloads)
        regimes.paired_evidence(ranked, raw, baseline["id"])
        for row in ranked:
            for k in ("speedup", "noise", "flagged", "promising"):
                del row[k]
        ranked.sort(key=lambda r: r["id"])
        folder = run / "trials" / trial
        _write(folder / "ranking.json", {"phase": phase, "scope": scope, "rows": ranked, "workloads": workloads})
        report.export(folder)
        return raw, ranked

    explore, unseen = (spec["suites"][phase] for phase in ("exploration", "holdout"))
    folder = run / "trials" / args.trial
    if args.budget is None:
        raw, first = measure("exploration", args.trial)
    else:
        folder.mkdir(parents=True)
        raw, first, selection = adaptive.measure(
            run,
            args.trial,
            explore,
            baseline["id"],
            args.budget,
            lambda name, selected: measure("exploration", name, selected),
        )
        first.sort(key=lambda r: r["id"])
        _write(folder / "adaptive.json", {"scope": completed["scope"], **selection})
        _write(
            folder / "ranking.json",
            {"phase": "exploration", "scope": completed["scope"], "rows": first, "workloads": explore},
        )
        report.export(folder)
    shortlisted = regimes.shortlists(first, baseline["id"], explore, args.confirm)
    repeated = list(dict.fromkeys(i for ids in shortlisted.values() for i in ids))
    holdout = []
    if repeated:
        _, holdout = measure("holdout", args.trial + "_holdout", set(repeated))
    decisions = regimes.decide(first, holdout, baseline["id"], explore, unseen, shortlisted=shortlisted)
    winners = {d["winner"] for d in decisions if d["winner"]}
    decision = {
        "scope": completed["scope"],
        "production": baseline["id"],
        "suite": "regimes",
        "hardware": spec["hardware"],
        "confirm_limit": args.confirm,
        "repeated": repeated,
        "coverage_gaps": spec["suites"]["coverage_gaps"],
        "coverage": _coverage(manifest, raw),
        "regimes": decisions,
        "search_edges": ranking.search_edges(first, winners),
    }
    adapter = ADAPTERS[manifest["kernel"]]
    rates = reference["rates"] if reference is not None else None
    phases = [("exploration", first, explore), ("holdout", holdout, unseen)]
    axes = adapter.regimes.transfer_axes
    _write(
        folder / "crossovers.json",
        {
            "scope": completed["scope"],
            "interpretation": "within-phase measured brackets, not dispatch thresholds",
            "phases": {
                phase: regime_search.crossovers(rows, workloads, baseline["id"], axes, adapter.regimes.crossover_fields)
                for phase, rows, workloads in phases
                if rows
            },
        },
    )
    _write(
        folder / "diagnostics.json",
        {
            "scope": completed["scope"],
            "calibration": calibration_hash,
            "phases": {
                phase: regime_search.diagnostics(rows, workloads, adapter.estimate, rates)
                for phase, rows, workloads in phases
                if rows
            }
            if adapter.estimate
            else {},
            "unsupported": None if adapter.estimate else "adapter has no work model",
        },
    )
    _write(folder / "decision.json", decision)
    print(f"{len(winners)} candidate schedules confirmed locally; no cross-regime nominee")


def _main() -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("action", choices=("build", "measure"))
    parser.add_argument("run", type=Path)
    parser.add_argument("--launcher", type=Path)
    parser.add_argument("--trial", default="search", help="fresh identifier under trials/")
    parser.add_argument("--rounds", default=9, type=int, help="recorded ABBA rounds per workload")
    parser.add_argument(
        "--confirm", default=3, type=int, help="aggregate contenders to repeat in addition to shape leaders"
    )
    parser.add_argument("--timeout", default=180, type=int, help="seconds per admitted process")
    parser.add_argument("--resume", action="store_true", help="reuse matching completed pairs after interruption")
    parser.add_argument("--weights", type=float, nargs="+", help="one positive frequency per workload in adapter order")
    parser.add_argument("--regimes", action="store_true", help="build with disjoint hardware-relative timing suites")
    parser.add_argument("--l2-bytes", type=int, help="target L2 capacity in bytes for a regime build")
    parser.add_argument("--parallel-groups", type=int, help="estimated independent work-groups for a regime build")
    parser.add_argument("--budget", type=int, help="maximum distinct alternatives to time in regime exploration")
    parser.add_argument(
        "--calibrated-diagnostics", action="store_true", help="use matched calibration for optional regime diagnostics"
    )
    args = parser.parse_args()
    run = args.run.resolve()
    try:
        hardware = None
        if args.regimes or args.l2_bytes is not None or args.parallel_groups is not None:
            if args.action != "build" or not args.regimes or args.l2_bytes is None or args.parallel_groups is None:
                parser.error("use --regimes --l2-bytes and --parallel-groups together with build")
            hardware = regimes.HardwareEnvelope(args.l2_bytes, args.parallel_groups)
        if args.budget is not None and (args.budget < 1 or args.resume):
            parser.error("--budget must be positive and does not support --resume")
        if args.action == "build":
            if args.budget is not None or args.calibrated_diagnostics:
                parser.error("--budget and --calibrated-diagnostics require regime timing")
            timing.build(run, hardware)
            return 0
        if not args.launcher or args.confirm < 1 or args.timeout < 1:
            parser.error("measure requires --launcher, positive --timeout and positive --confirm")
        manifest, baseline, _ = timing._baseline(run)
        launcher = args.launcher.resolve()
        folder = run / "trials" / args.trial
        if (folder / "decision.json").exists():
            parser.error("trial complete; choose another --trial")
        spec = json.loads((run / "timing.json").read_text())
        if "hardware" in spec:
            if args.weights is not None:
                parser.error("regime timing does not accept --weights")
            _regime_trial(args, run, manifest, baseline, spec)
            return 0
        if args.budget is not None or args.calibrated_diagnostics:
            parser.error("--budget and --calibrated-diagnostics require regime timing")
        first = timing.measure(
            run, launcher, args.timeout, args.rounds, args.trial, resume=args.resume, weights=args.weights
        )
        workloads = timing.workloads_for(manifest["kernel"], args.weights)
        chip = target(KERNELS[manifest["kernel"]], manifest["device"])
        gpu = first[0]["device"]
        scope = measured_scope(KERNELS[manifest["kernel"]], manifest, gpu)
        ranked = ranking.rank(first, workloads)
        _write(folder / "ranking.json", {"scope": scope, "rows": ranked, "workloads": workloads})
        report.export(folder)
        top = ranking.confirmations(ranked, baseline["id"], args.confirm)
        repeat = []
        if top:
            again = timing.measure(
                run, launcher, args.timeout, args.rounds, args.trial + "_repeat", set(top), args.resume, args.weights
            )
            if again[0]["device"] != first[0]["device"]:
                raise ValueError("confirmation environment changed")
            repeat = ranking.rank(again, workloads)
            _write(
                folder.with_name(args.trial + "_repeat") / "ranking.json",
                {"scope": scope, "rows": repeat, "workloads": workloads},
            )
            report.export(folder.with_name(args.trial + "_repeat"))
        winner = ranking.nominate(ranked, repeat)
        shapes = ranking.by_shape(ranked, repeat, baseline["id"], workloads)
        winners = {s["winner"] for s in shapes if s["winner"]}
        if winner:
            winners.add(winner)
        decision = {
            "scope": scope,
            "production": baseline["id"],
            "repeated": top,
            "nominee": winner,
            "shapes": shapes,
            "coverage": _coverage(manifest, first),
            "compiler_policies": {
                r["id"]: ("compiler-default" if r["parameters"]["unroll"] == 0 else "disable-unroll")
                for r in ranked
                if r["parameters"].get("unroll") in (0, 1)
            },
            "search_edges": ranking.search_edges(ranked, winners),
        }
        if top:
            params = {r["id"]: r["parameters"] for r in ranked}
            _write(folder / "chip-hints.json", {**chip, "candidates": [params[key] for key in top]})
        _write(folder / "decision.json", decision)
        coverage = decision["coverage"]
        if not coverage["independent_alternatives"]:
            print("Inconclusive: no independent alternative timed")
        else:
            print(
                "Validate " + winner if winner else "Retain production: no confirmed improvement among timed schedules"
            )
        if coverage["not_requested"] or coverage["planned_not_timed"]:
            print("Partial grid: see coverage in decision.json and check aliases and screen rejections")
        if decision["search_edges"]:
            print("Boundary winner: check search_edges before extending the grid")
        return 0
    except (ValueError, KeyError, OSError, CalledProcessError) as exc:
        parser.error(str(exc))


if __name__ == "__main__":
    raise SystemExit(_main())
