"""Prepare and build two engines, or explicitly validate them under full model admission."""

import argparse
from pathlib import Path
from subprocess import CalledProcessError

from profiler import comparison, validation


def _main() -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    subs = parser.add_subparsers(dest="action", required=True)
    prepare = subs.add_parser("prepare")
    prepare.add_argument("run", type=Path)
    prepare.add_argument("--source", required=True, type=Path)
    prepare.add_argument("--trial", default="search")
    prepare.add_argument("--out", required=True, type=Path)
    prepare.add_argument("--exploratory", action="store_true", help="allow a non-promotable comparison")
    build = subs.add_parser("build")
    build.add_argument("out", type=Path)
    build.add_argument("--jobs", type=int, default=4)
    validate = subs.add_parser("validate", help="load models under the full-model launcher")
    validate.add_argument("comparison", type=Path)
    validate.add_argument("--model-launcher", type=Path, required=True)
    validate.add_argument("--out", type=Path, required=True)
    validate.add_argument("--ram-max", type=float, required=True, help="planned ordinary host memory in GiB")
    validate.add_argument("--rounds", type=int, default=1)
    args = parser.parse_args()
    try:
        if args.action == "prepare":
            comparison.prepare(args.run, args.source, args.out, args.trial, args.exploratory)
        elif args.action == "build":
            comparison.build(args.out.resolve(), args.jobs)
        else:
            validation.validate(
                args.comparison.resolve(), args.model_launcher.resolve(), args.out.resolve(), args.ram_max, args.rounds
            )
    except (ValueError, KeyError, OSError, CalledProcessError) as exc:
        parser.error(str(exc))
    return 0


if __name__ == "__main__":
    raise SystemExit(_main())
