"""Enumerate or compile XMX kernel schedules without GPU access."""

import argparse
import json
from pathlib import Path
from subprocess import CalledProcessError

from profiler.compiler import DEVICES
from profiler.kernels.attention import KERNELS
from profiler.offline import run
from profiler.spec import candidates
from profiler.targets import shortlist, target


def _main() -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("kernel", choices=KERNELS)
    mode = parser.add_mutually_exclusive_group(required=True)
    mode.add_argument("--plan", action="store_true", help="print JSON lines without building")
    mode.add_argument("--offline", action="store_true", help="compile and screen in the engine image")
    schedules = parser.add_mutually_exclusive_group()
    schedules.add_argument("--hints", type=Path, help="retest a prior trial's chip-hints.json on this chip")
    schedules.add_argument("--candidates", type=Path, help="JSON array of explicit schedules instead of the grid")
    parser.add_argument("--source", type=Path, help="trusted c0ven Git checkout")
    parser.add_argument("--revision", default="HEAD", help="committed c0ven revision (default HEAD)")
    parser.add_argument("--baseline", type=Path, help="independent native module for this revision and target")
    parser.add_argument("--device", choices=DEVICES, default="bmg-g21")
    parser.add_argument("--out", type=Path, help="new directory outside the source tree")
    parser.add_argument("--resume", action="store_true", help="reuse completed builds in --out with matching inputs")
    parser.add_argument("--jobs", type=int, default=1, help="maximum concurrent candidates")
    args = parser.parse_args()
    kernel = KERNELS[args.kernel]
    try:
        target(kernel, args.device)
        explicit = None
        if args.hints:
            explicit = shortlist(kernel, args.device, json.loads(args.hints.read_text()))
        if args.candidates:
            explicit = json.loads(args.candidates.read_text())
            if not isinstance(explicit, list):
                parser.error("--candidates must contain a JSON array")
        plan = list(candidates(kernel, explicit))
        if args.plan:
            if args.resume:
                parser.error("--resume requires --offline")
            for row in plan:
                print(json.dumps(row, sort_keys=True))
            return 0
        if not args.source or not args.out or not args.baseline or args.jobs < 1:
            parser.error("--offline requires --source, --out, --baseline and a positive job count")
        return int(
            not run(
                kernel, plan, args.source, args.revision, args.device, args.baseline, args.out, args.resume, args.jobs
            )
        )
    except (OSError, ValueError, CalledProcessError) as exc:
        parser.error(str(exc))


if __name__ == "__main__":
    raise SystemExit(_main())
