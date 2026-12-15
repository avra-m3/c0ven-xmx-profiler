"""Run fresh production and candidate servers through a full-model launcher."""

import json
import math
import subprocess
import time
from pathlib import Path
from statistics import median

from profiler.kernels.attention import KERNELS
from profiler.offline import _write

_WORKERS = dict.fromkeys(KERNELS, "attention_model.py")
_METRICS = ("prefill_tps", "ttft", "decode_tps")


def _check(base: dict, row: dict) -> None:
    if any(row[key] != base[key] for key in ("revision", "cards", "flags", "arena_pieces", "kv_reserved_gib", "model")):
        raise ValueError("inconsistent model or server configuration")
    if row["arena_pieces"] <= 0 or row["kv_reserved_gib"] <= 0 or len(row["requests"]) != 2:
        raise ValueError("incomplete model run")
    if row["available_before_gib"] - row["available_after_gib"] > 2:
        raise ValueError("host memory did not recover")
    if row["arm"] == base["arm"] and row["binary"] != base["binary"]:
        raise ValueError("native module changed between runs")
    for reference, item in zip(base["requests"], row["requests"], strict=True):
        if item["bad"] or any(item[k] != reference[k] for k in ("id", "prompt_tokens", "tokens", "finish", "sha")):
            raise ValueError("failed request or output mismatch")
        if any(not math.isfinite(item[k]) or item[k] <= 0 for k in _METRICS):
            raise ValueError("invalid request timing")


def summarize(rows: list[dict]) -> list[dict]:
    """Compare fresh server runs in complete ABBA blocks. Reject unmatched outputs or invalid times.

    Return per-prompt medians and ranges in tokens per second and seconds, plus
    relative candidate changes. Invalid records raise ValueError or KeyError.
    """
    if not rows or "".join(row["arm"] for row in rows) != "ABBA" * (len(rows) // 4):
        raise ValueError("expected complete ABBA blocks")
    for row in rows:
        _check(rows[0], row)
        if row["arm"] == "B" and row["binary"] != rows[1]["binary"]:
            raise ValueError("candidate module changed between runs")
    summary = []
    for i, request in enumerate(rows[0]["requests"]):
        stats = {}
        for key in _METRICS:
            measure = {}
            for arm in "AB":
                values = [r["requests"][i][key] for r in rows if r["arm"] == arm]
                measure[arm] = {"median": median(values), "min": min(values), "max": max(values)}
            measure["change"] = measure["B"]["median"] / measure["A"]["median"] - 1
            stats[key] = measure
        summary.append({"id": request["id"], "prompt_tokens": request["prompt_tokens"], "metrics": stats})
    return summary


def validate(root: Path, launcher: Path, out: Path, ram_max: float, rounds: int) -> None:
    """Run rounds ABBA blocks for a prepared comparison at root. Write a fresh out directory.

    launcher must admit full model loads, provide the selected model and supervise
    each worker until cleanup. ram_max caps planned ordinary RAM in GiB.
    Fail closed on any invalid result. File and process errors propagate.
    """
    if not 0 < ram_max < math.inf or rounds < 1:
        raise ValueError("positive RAM cap and round count required")
    if out.is_relative_to(root / "A") or out.is_relative_to(root / "B"):
        raise ValueError("write results outside engine trees")
    spec = json.loads((root / "comparison.json").read_text())
    worker = Path(__file__).resolve().parent / "kernels" / _WORKERS[spec["kernel"]]
    for arm in "AB":
        if not (root / f"build-{arm}/verified.json").is_file():
            raise ValueError("build and verify both engines first")
    out.mkdir(parents=True)
    rows = []
    for i, arm in enumerate("ABBA" * rounds):
        if i:
            time.sleep(10)
        folder = out / f"{i + 1:02}-{arm}"
        cmd = [
            launcher,
            "timeout",
            "--foreground",
            "-k",
            "100",
            "480",
            root / arm / ".venv/bin/python",
            "-u",
            worker,
            root,
            arm,
            folder,
            "--ram-max",
            str(ram_max),
        ]
        with folder.with_suffix(".log").open("wb") as log:
            subprocess.run(cmd, stdout=log, stderr=subprocess.STDOUT, check=True)
        row = json.loads((folder / "result.json").read_text())
        if row["arm"] != arm or row["revision"] != spec["revision"]:
            raise ValueError("wrong arm or engine revision")
        rows.append(row)
        _check(rows[0], row)
        print(folder.name, "passed", flush=True)
    _write(
        out / "summary.json",
        {
            "scope": spec["scope"],
            "cards": rows[0]["cards"],
            "exploratory": spec["exploratory"] or rounds < 3,
            "rounds": rounds,
            "prompts": summarize(rows),
        },
    )
