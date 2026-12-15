"""Build or run isolated correctness checks from a trusted offline run."""

import argparse
from pathlib import Path
from subprocess import CalledProcessError

from profiler import correctness


def _main() -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("action", choices=("prepare", "check"))
    parser.add_argument("run", type=Path)
    parser.add_argument("--baseline-only", action="store_true", help="baseline and negative control only")
    parser.add_argument("--launcher", type=Path, help="executable that acquires the site lock and runs its arguments")
    parser.add_argument("--timeout", type=int, default=300, help="seconds per admitted test")
    args = parser.parse_args()
    run = args.run.resolve()
    try:
        if args.action == "prepare":
            return int(not correctness.prepare(run, args.baseline_only))
        if not args.launcher or args.timeout < 1:
            parser.error("check requires --launcher and a positive timeout")
        return int(not correctness.check(run, args.launcher.resolve(), args.timeout, args.baseline_only))
    except (OSError, ValueError, KeyError, CalledProcessError) as exc:
        parser.error(str(exc))


if __name__ == "__main__":
    raise SystemExit(_main())
