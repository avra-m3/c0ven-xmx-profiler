"""Prepare two engine trees for human review. No device access or model execution."""

import argparse
from pathlib import Path
from subprocess import CalledProcessError

from profiler import comparison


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
    args = parser.parse_args()
    try:
        if args.action == "prepare":
            comparison.prepare(args.run, args.source, args.out, args.trial, args.exploratory)
        else:
            comparison.build(args.out.resolve(), args.jobs)
    except (ValueError, KeyError, OSError, CalledProcessError) as exc:
        parser.error(str(exc))
    return 0


if __name__ == "__main__":
    raise SystemExit(_main())
