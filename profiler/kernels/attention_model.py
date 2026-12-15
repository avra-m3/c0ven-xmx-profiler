"""One protected, fresh server run for a matched attention comparison."""

import argparse
import hashlib
import importlib
import json
import os
import re
import signal
import socket
import subprocess
import sys
import time
from pathlib import Path

_MODELS = {
    "flash-next-attention": ("qwen4exp", "qwen4exp_attn", "FLASH_MODEL"),
    "qwen4-attention": ("qwen4", "qwen4_35b_attn", "QWEN4_35B_GGUF"),
}


def _request(row: dict) -> dict:
    prompts = re.findall(r"<\|im_start\|>user\n(.*?)<\|im_end\|>", row["text"], re.DOTALL)
    if len(prompts) != 1:
        raise ValueError("expected one user turn")
    return {
        "messages": [{"role": "user", "content": prompts[0]}],
        "max_tokens": 64,
        "chat_template_kwargs": {"enable_thinking": row["thinking"]},
    }


def _backing(log: str) -> tuple[int, float]:
    pieces = re.findall(r"the arena: (\d+) of (\d+) pieces in reserved huge pages", log)
    if not pieces or any(a != b or not int(a) for a, b in pieces):
        raise ValueError("arena is not fully backed by reserved pages")
    if "no reserved huge pages" in log or "fell back from reserved huge pages" in log:
        raise ValueError("unexpected ordinary-memory fallback")
    lines = [s for s in log.splitlines() if "reserved huge pages" in s and "kv_" in s]
    kv = re.findall(r"kv_([0-9.]+)GiB", lines[-1]) if lines else []
    if len(kv) != 2 or float(kv[0]) <= 0 or kv[0] != kv[1]:
        raise ValueError("streamed KV did not match its reserved page budget")
    return int(pieces[-1][0]), float(kv[1])


def _main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("comparison", type=Path)
    parser.add_argument("arm", choices=("A", "B"))
    parser.add_argument("out", type=Path)
    parser.add_argument("--ram-max", type=float, required=True)
    args = parser.parse_args()
    if not 0 < args.ram_max < float("inf"):
        parser.error("expected positive ordinary RAM limit in GiB")
    root = args.comparison.resolve()
    tree = root / args.arm
    out = args.out.resolve()
    out.mkdir()
    spec = json.loads((root / "comparison.json").read_text())
    info = json.loads((root / ("build-" + args.arm) / "verified.json").read_text())
    family, module, variable = _MODELS[spec["kernel"]]
    if os.getenv("ENGINE_KERNEL_TARGET") == "spirv":
        raise ValueError("expected native attention")
    binaries = list((tree / "build/kernels").glob(f"*/{module}.bin"))
    if len(binaries) != 1 or hashlib.sha256(binaries[0].read_bytes()).hexdigest() != info["binary_sha256"]:
        raise ValueError("native module missing or changed")
    if info["through_eot_sha256"] != spec[args.arm]["isa"]["through_eot_sha256"]:
        raise ValueError("module does not match the compared entry")
    model = Path(os.environ[variable])
    if not model.is_absolute() or not model.is_file():
        raise ValueError(f"launcher must provide an absolute {variable} file")
    sys.path.insert(0, str(tree))
    os.environ["ENGINE_LIBRARY"] = str(tree / "build/core/libengine.so")
    if importlib.import_module("engine.models.select").file_family(model) != family:
        raise ValueError("model family differs from the timed kernel")
    gpu = spec["scope"]["gpu"]
    cards = importlib.import_module("engine.api.native").cards()
    if not cards or any(card.ip != gpu["ip"] or card.device_id != gpu["device_id"] for card in cards):
        raise ValueError("served GPU differs from the timed model")
    check = importlib.import_module("tools.check")
    names = ("doc-4k-qa", "doc-32k")
    rows = {r["id"]: r for r in map(json.loads, (tree / "reference/prompts.jsonl").read_text().splitlines())}
    with socket.socket() as sock:
        sock.bind(("127.0.0.1", 0))
        port = sock.getsockname()[1]
    flags = [
        "--slots",
        "1",
        "--context",
        "40960",
        "--engine-arg=--hugepages",
        "--engine-arg=--checkpoints=0",
        "--engine-arg=--ngram-ram=off",
        "--engine-arg=--deterministic",
        f"--engine-arg=--ram-max={args.ram_max}",
    ]
    cmd = [
        tree / ".venv/bin/python",
        "-m",
        "frontend",
        "--model",
        str(model),
        "--host",
        "127.0.0.1",
        "--port",
        str(port),
        *flags,
    ]
    log = out / "server.log"
    env = os.environ | {"ENGINE_CACHE_DIR": str(out / "cache")}
    (out / "cache").mkdir()
    run = check.Run(1, args.arm, "paired", names)
    client = check.Client(port, run, lambda _: None)
    result = {
        "arm": args.arm,
        "cards": len(cards),
        "model": hashlib.sha256(f"{model}:{model.stat().st_size}:{model.stat().st_mtime_ns}".encode()).hexdigest(),
        "revision": spec["revision"],
        "flags": flags,
        "binary": info["binary_sha256"],
        "available_before_gib": check.meminfo_gib(),
        "requests": [],
    }
    swap = check.swapped_out()
    start = time.monotonic()
    with log.open("wb") as stream:
        proc = subprocess.Popen(cmd, stdout=stream, stderr=subprocess.STDOUT, cwd=tree, env=env)
    signal.signal(signal.SIGTERM, signal.default_int_handler)
    try:
        while not check.client_ready(client, proc):
            if proc.poll() is not None or time.monotonic() - start > 300:
                raise RuntimeError("server did not become ready; see server.log")
            time.sleep(0.5)
        result["load_s"] = time.monotonic() - start
        result["arena_pieces"], result["kv_reserved_gib"] = _backing(log.read_text(errors="replace"))
        print(args.arm, "ready", round(result["load_s"], 1), "s, reserved pieces", result["arena_pieces"], flush=True)
        warm = client.send(
            "warm-up",
            "alone",
            "warm-up",
            {
                "messages": [{"role": "user", "content": "What is the capital of France?"}],
                "max_tokens": 16,
                "chat_template_kwargs": {"enable_thinking": False},
            },
        )
        if warm["bad"]:
            raise RuntimeError("warm-up failed")
        for name in names:
            outcome = client.send(name, "alone", name, _request(rows[name]))
            if outcome["bad"] or not outcome["decode_tps"] or not outcome["ttft"]:
                raise RuntimeError(f"request failed: {name}")
            status, body = client.get("/metrics")
            metric = body["recent"][-1]
            tokens = outcome["prompt_tokens"]
            if (
                status != 200
                or tokens != rows[name]["n_tokens"]
                or tokens != metric["prompt_tokens"]
                or metric["cached_tokens"]
                or metric["prompt_ms"] <= 0
            ):
                raise RuntimeError(f"invalid or cached metrics: {name}")
            outcome["prefill_tps"] = 1000 * tokens / metric["prompt_ms"]
            outcome["prompt_ms"] = metric["prompt_ms"]
            result["requests"].append(outcome)
            print(name, round(outcome["prefill_tps"], 2), "prefill tokens/s", flush=True)
        _backing(log.read_text(errors="replace"))
    finally:
        check.stop_tree(proc)
        result["available_after_gib"] = check.meminfo_gib()
        result["swapout_pages"] = check.swapped_out() - swap
        (out / "diagnostics.json").write_text(json.dumps(result, indent=2))
    if check.ERROR.search(log.read_text(errors="replace")):
        raise RuntimeError("server reported errors; see server.log")
    (out / "result.json").write_text(json.dumps(result, indent=2))


if __name__ == "__main__":
    _main()
