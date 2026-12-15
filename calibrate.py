"""Build empirical reference probes, measure on an admitted GPU or analyze a completed trial."""

import argparse
from pathlib import Path
from subprocess import CalledProcessError

from profiler import calibration


def _main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    commands = parser.add_subparsers(dest="action", required=True)
    build = commands.add_parser("build")
    measure = commands.add_parser("measure")
    analyze = commands.add_parser("analyze")
    for command in (build, measure, analyze):
        command.add_argument("run", type=Path)
    measure.add_argument("--launcher", type=Path, required=True)
    measure.add_argument("--rounds", type=int, default=9)
    measure.add_argument("--timeout", type=int, default=180)
    analyze.add_argument("--trial", default="search")
    args = parser.parse_args()
    run = args.run.resolve()
    try:
        if args.action == "build":
            calibration.build(run)
        elif args.action == "measure":
            calibration.measure(run, args.launcher.resolve(), args.rounds, args.timeout)
        else:
            calibration.analyze(run, args.trial)
    except (OSError, ValueError, KeyError, CalledProcessError) as exc:
        parser.error(str(exc))


if __name__ == "__main__":
    _main()
