"""Export a trial's paired timings and ranks without paths or device identifiers."""

import csv
import json
from pathlib import Path


def export(folder: Path) -> None:
    """Write one CSV row per schedule and workload from folder/ranking.json.

    Input and output files belong to the run. Times are nanoseconds. File and
    malformed input errors propagate. Replaces only the derived ranking CSV.
    """
    result = json.loads((folder / "ranking.json").read_text())
    with (folder / "ranking.csv").open("w", newline="") as stream:
        writer = None
        for position, row in enumerate(result["rows"], 1):
            for index, (case, workload) in enumerate(zip(row["cases"], result["workloads"], strict=True)):
                aggregate = (
                    {}
                    if "phase" in result
                    else {
                        "aggregate_rank": position,
                        "aggregate_speedup": row["speedup"],
                        "aggregate_noise": row["noise"],
                        "flagged": row["flagged"],
                        "promising": row["promising"],
                    }
                )
                record = {
                    **aggregate,
                    "id": row["id"],
                    **row["parameters"],
                    "workload": index,
                    **workload,
                    **case,
                    **row["resources"],
                }
                if writer is None:
                    writer = csv.DictWriter(stream, fieldnames=list(record))
                    writer.writeheader()
                writer.writerow(record)
