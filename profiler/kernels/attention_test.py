"""Bind the production attention reference to a native module and an isolated negative control."""

from pathlib import Path

from profiler.kernels.attention import FLASH, QWEN4, Attention, _change

MODULES = (FLASH.module, QWEN4.module)
CASES = 12


def configure(src: Path, ip: str, control: bool, spec: Attention, *, long_context: bool = False) -> None:
    """Add a private check target in src for native IP ip. Fail on source drift.

    control negates the selected output. long_context adds a two-card case ending at 1,048,576 tokens.
    """
    if control:
        kernel = src / "kernels/models" / spec.model / "prompt_attn.cl"
        kernel.write_text(_change(kernel.read_text(), "convert_half(ov[m] /", "convert_half(-ov[m] /"))
    tests = src / "core/tests"
    original = (tests / "attn_test.cpp").read_text()
    if long_context:
        heads = 16 if spec == QWEN4 else 24
        last = "Case{1000, true, 2, 16u}"
        original = _change(original, last, last + f", Case{{1048576u - n, false, 2, {heads}u}}")
    guard = f"""
  ze::Library lib(rt);
  if (rt.cards()[0].ip() != "{ip}" || lib.spirv(0)) {{
    std::fprintf(stderr, "wrong target or non-native module\\n");
    return 2;
  }}
  std::printf("NATIVE %s %u\\n", rt.cards()[0].ip().c_str(), rt.cards()[0].device_id);
  std::fflush(stdout);"""
    (tests / "profile_check.cpp").write_text(_change(original, "  ze::Library lib(rt);", guard))
    with (tests / "CMakeLists.txt").open("a") as f:
        f.write("""
add_executable(profile_check EXCLUDE_FROM_ALL profile_check.cpp ../ze/ze.cpp)
target_link_libraries(profile_check PRIVATE engine_core_build engine_ggml engine_warnings)
add_dependencies(profile_check kernel_qwen4exp_attn kernel_qwen4_35b_attn)
""")


def verdict(code: int, output: str, spec: Attention = FLASH, *, long_context: bool = False) -> str:
    """Classify a native test exit and log for spec. Require the extra final row when long_context is set."""
    lines = output.splitlines()
    cases = [s for s in lines if s.startswith("p_attn_xmx, ") and ": max error " in s]
    if long_context:
        heads = 8 if spec == QWEN4 else 12
        if not any(s.startswith(f"p_attn_xmx, {heads} query heads,") and "-1048575:" in s for s in cases):
            return "DEVICE_FAILURE"
    if spec == QWEN4:
        selected = [s for s in cases if s.startswith(("p_attn_xmx, 8 query heads,", "p_attn_xmx, 16 query heads,"))]
        if len(selected) != 3 + int(long_context) or sum(s.startswith("p_attn_xmx, 16 ") for s in selected) != 1:
            return "DEVICE_FAILURE"
        if code == 1 and not any(s.endswith(" FAIL") for s in selected):
            return "DEVICE_FAILURE"
    if code == 1 and (
        "wrote past attention output" in output
        or ("case(s) over tolerance" in output and any(s.endswith(" FAIL") for s in cases))
    ):
        return "NUMERICAL_FAILURE"
    if (
        code == 0
        and "PASS" in lines
        and len(cases) == CASES + int(long_context)
        and all(s.endswith(" ok") for s in cases)
    ):
        return "PASS"
    return "DEVICE_FAILURE"
