"""Build a kernel timing driver or run a paired search followed by an independent confirmation."""

import argparse
import math
from pathlib import Path
from subprocess import CalledProcessError

from profiler import ranking, report, timing
from profiler.offline import _write


def _main() -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("action", choices=("build", "measure"))
    parser.add_argument("run", type=Path)
    parser.add_argument("--launcher", type=Path)
    parser.add_argument("--trial", default="search", help="fresh identifier under trials/")
    parser.add_argument("--rounds", default=9, type=int, help="recorded ABBA rounds per workload")
    parser.add_argument("--confirm", default=3, type=int, help="maximum promising schedules to repeat")
    parser.add_argument("--timeout", default=180, type=int, help="seconds per admitted process")
    parser.add_argument("--resume", action="store_true", help="reuse matching completed pairs after interruption")
    parser.add_argument("--weights", type=float, nargs="+", help="one positive frequency per workload in adapter order")
    args = parser.parse_args()
    run = args.run.resolve()
    try:
        if args.action == "build":
            timing.build(run)
            return 0
        if not args.launcher or args.confirm < 1 or args.timeout < 1:
            parser.error("measure requires --launcher, positive --timeout and positive --confirm")
        manifest, baseline, _ = timing._baseline(run)
        workloads = timing._ADAPTERS[manifest["kernel"]].WORKLOADS
        if args.weights:
            if len(args.weights) != len(workloads) or any(not math.isfinite(w) or w <= 0 for w in args.weights):
                parser.error(f"expected {len(workloads)} positive finite weights")
            workloads = [{**case, "weight": w} for case, w in zip(workloads, args.weights, strict=True)]
        launcher = args.launcher.resolve()
        folder = run / "trials" / args.trial
        if (folder / "decision.json").exists():
            parser.error("trial complete; choose another --trial")
        first = timing.measure(run, launcher, args.timeout, args.rounds, args.trial, resume=args.resume)
        ranked = ranking.rank(first, workloads)
        _write(folder / "ranking.json", {"rows": ranked, "workloads": workloads})
        report.export(folder)
        top = [row["id"] for row in ranked if row["promising"]][: args.confirm]
        if not top:
            top = [row["id"] for row in ranked if row["id"] != baseline["id"]][:1]
        repeat = []
        if top:
            again = timing.measure(
                run, launcher, args.timeout, args.rounds, args.trial + "_repeat", set(top), args.resume
            )
            if again[0]["device"] != first[0]["device"]:
                raise ValueError("confirmation environment changed")
            repeat = ranking.rank(again, workloads)
            _write(folder.with_name(args.trial + "_repeat") / "ranking.json", {"rows": repeat, "workloads": workloads})
            report.export(folder.with_name(args.trial + "_repeat"))
        winner = ranking.nominate(ranked, repeat)
        decision = {"production": baseline["id"], "repeated": top, "nominee": winner}
        _write(folder / "decision.json", decision)
        print("Validate " + winner if winner else "Retain production: no confirmed improvement")
        return 0
    except (ValueError, KeyError, OSError, CalledProcessError) as exc:
        parser.error(str(exc))


if __name__ == "__main__":
    raise SystemExit(_main())
