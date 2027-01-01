"""Xe2 fixed-launch searches with the same deterministic fixture for checks and timestamps."""

import re
from collections.abc import Callable
from dataclasses import dataclass
from functools import partial
from pathlib import Path

from profiler.adapter import Adapter, Work
from profiler.regimes import HardwareEnvelope, RegimeAdapter
from profiler.spec import Kernel, Schedule

_HERE = Path(__file__).parent
_DRIVER = _HERE / "dispatch_fixture.cpp"
_DISPATCH = _HERE.parent / "dispatch.h"


@dataclass(frozen=True)
class Native:
    """Describe one Xe2 entry with an unchanged launch and an adjustable loop expansion.

    name is the CLI key, module and entry identify the binary and symbol, cl is
    relative to the engine. loop and damage are exact source anchors for the
    schedule and control. fixture supplies a C++ run_case function. shapes are
    ordered integer arguments. objects lists host targets, family the provider
    file and extra_sources the additional C++ paths relative to core/tests.
    factors lists permitted loop policies and expansions.
    estimate supplies logical work per shape. regimes generates optional timing suites.
    regime_sources invalidate saved proofs when changed; transfer_axes names continuous dimensions.
    crossover_fields identifies additional conditions held fixed for brackets.
    prefix and suffix guard the change in shared device source. defines supplies fixture-only macros.
    """

    name: str
    module: str
    entry: str
    cl: str
    loop: str
    damage: tuple[str, str]
    fixture: Path
    shapes: list[dict]
    objects: tuple[str, ...]
    family: Path
    estimate: Callable[[dict], Work]
    extra_sources: tuple[str, ...] = ()
    prefix: str = ""
    suffix: str = ""
    defines: str = ""
    regimes: Callable[[HardwareEnvelope], dict] | None = None
    regime_sources: tuple[Path, ...] = ()
    transfer_axes: tuple[str, ...] = ()
    crossover_fields: tuple[str, ...] = ()
    factors: tuple[int, ...] = (0, 1, 2, 4, 6, 8)


def _rewrite(path: Path, old: str, new: str) -> None:
    text = path.read_text()
    if text.count(old) != 1:
        raise ValueError(f"{path.name}: expected one occurrence of {old!r}")
    path.write_text(text.replace(old, new))


def _apply(spec: Native, root: Path, params: Schedule) -> None:
    factor = params["unroll"]
    path = root / spec.cl
    text = path.read_text()
    if text.count(spec.loop) != 1:
        raise ValueError("expected one target loop")
    if not factor:
        return
    start = text.index(spec.loop)
    header = text[start : text.index("{", start)]
    match = re.fullmatch(r"\s*for \(uint (\w+) = (?:0|k0); (\w+ <=? [\w /+]+); (\w+(?:\+\+| \+= \d+u?))\) ", header)
    if header.strip() == "for (; k + 64u <= kend; k += 64u)":
        condition, step = "k + 64u <= kend", "k += 64u"
    elif match:
        _, condition, step = match.groups()
    else:
        raise ValueError("unsupported loop header")
    # Only expand simple counted loops with no jumps or conditional braces.
    depth = 0
    for i in range(start + len(header), len(text)):
        depth += (text[i] == "{") - (text[i] == "}")
        if not depth:
            break
    body = text[start + len(header) : i + 1]
    if depth or re.search(r"\b(break|continue|goto|return)\b|//.*[{}]|/\*", body):
        raise ValueError("unsupported loop body")
    original = header + body
    if factor == 1:
        expanded = "__attribute__((opencl_unroll_hint(1)))\n" + original
    else:
        separator = f"\n    {step};\n    if (!({condition})) break;\n    "
        expanded = header + "{\n    " + separator.join([body] * factor) + "\n  }"
    if spec.prefix:
        expanded = spec.prefix + expanded + "\n#else\n" + original + "\n" + spec.suffix
    path.write_text(text[:start] + expanded + text[i + 1 :])


def _screen(params: Schedule, info: dict) -> list[str]:
    reasons = []
    if info["simd_size"] != 16 or not info["grf_count"] or not info["dpas_sites"]:
        reasons.append("expected SIMD16, allocated GRFs and DPAS")
    if info["private_size"] or info["spill_size"]:
        reasons.append("private memory or spills")
    return reasons


def _render(spec: Native, ip: str = "") -> str:
    shapes = ", ".join("{" + ",".join(map(str, shape.values())) + "}" for shape in spec.shapes)
    return (
        (spec.defines + _DRIVER.read_text())
        .replace("@MODULE@", spec.module)
        .replace("@ENTRY@", spec.entry)
        .replace("@IP@", ip)
        .replace("@CASES@", shapes)
        .replace("@FIXTURE@", spec.fixture.read_text())
    )


def _render_regimes(spec: Native, suites: dict) -> str:
    def cases(phase: str) -> str:
        fields = (*spec.shapes[0], "ring_slots", "residency")
        policy = {"hot": 0, "streaming": 1, "shared-operand": 2, "producer-consumer": 3}
        return ", ".join(
            "{" + ",".join(str(policy[case[k]] if k == "residency" else case[k]) for k in fields) + "}"
            for case in suites[phase]
        )

    return (
        "#define PROFILE_REGIMES\n"
        f"#define EXPLORE_CASES {cases('exploration')}\n"
        f"#define HOLDOUT_CASES {cases('holdout')}\n" + _render(spec)
    )


def _configure(spec: Native, src: Path, ip: str, control: bool) -> None:
    if control:
        _rewrite(src / spec.cl, *spec.damage)
    tests = src / "core/tests"
    (tests / "profile_check.cpp").write_text(_render(spec, ip))
    (tests / "dispatch.h").write_bytes(_DISPATCH.read_bytes())
    with (tests / "CMakeLists.txt").open("a") as f:
        f.write(f"""
add_executable(profile_check EXCLUDE_FROM_ALL profile_check.cpp ../ze/ze.cpp {" ".join(spec.extra_sources)})
target_include_directories(profile_check PRIVATE ${{ENGINE_GGML_SRC_DIR}})
target_link_libraries(profile_check PRIVATE engine_core_build engine_ggml engine_warnings)
add_dependencies(profile_check kernel_{spec.module})
""")


def _verdict(count: int, code: int, output: str) -> str:
    lines = output.splitlines()
    cases = [line for line in lines if line.startswith("CASE ")]
    if cases == [f"CASE {i} PASS" for i in range(count)] and code == 0 and lines[-1] == "PASS":
        return "PASS"
    if (
        code == 1
        and 0 < len(cases) <= count
        and cases[:-1] == [f"CASE {i} PASS" for i in range(len(cases) - 1)]
        and cases[-1] == f"CASE {len(cases) - 1} FAIL"
    ):
        return "NUMERICAL_FAILURE"
    return "DEVICE_FAILURE"


def native(spec: Native) -> Adapter:
    """Build a fixed-launch adapter for spec. Reject missing or inconsistent shape dimensions."""
    if not spec.shapes or any(
        list(shape) != list(spec.shapes[0]) or not shape or any(type(v) is not int or v < 0 for v in shape.values())
        for shape in spec.shapes
    ):
        raise ValueError("expected ordered integer shape fields")
    kernel = Kernel(
        architecture="xe2",
        name=spec.name,
        module=spec.module,
        entry=spec.entry,
        objects=spec.objects,
        axes={"unroll": spec.factors},
        baseline={"unroll": 0},
        constraints=lambda _: [],
        apply=partial(_apply, spec),
        screen=_screen,
    )
    return Adapter(
        kernel=kernel,
        estimate=spec.estimate,
        modules=(spec.module,),
        configure=partial(_configure, spec),
        verdict=partial(_verdict, len(spec.shapes)),
        workloads=[{**shape, "weight": 1} for shape in spec.shapes],
        source=lambda _: _render(spec),
        arguments=lambda _, rounds: [str(rounds)],
        sources=(Path(__file__), spec.family, _DRIVER, _DISPATCH, spec.fixture, *spec.regime_sources),
        regimes=RegimeAdapter(spec.regimes, partial(_render_regimes, spec), spec.transfer_axes, spec.crossover_fields)
        if spec.regimes
        else None,
        extra_sources=spec.extra_sources,
    )
