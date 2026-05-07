#!/usr/bin/env python3
"""Sort raw.jsonl records for deterministic output.

Per [[WI-2026-03-31-002]]: cross-warp record arrival order is
non-deterministic. This script sorts probe records by
(instr_idx, cta, warp) so checked-in raw.jsonl files are stable
across re-extractions.

The sass_listing record (always first) is kept at the top.
Raw JSON lines are preserved exactly — no re-serialization.

Usage:
    python sort_raw_jsonl.py <path/to/raw.jsonl>

Sorts in-place.
"""

import json
import sys


def sort_key(line: str) -> tuple:
    record = json.loads(line)
    if record["type"] == "sass_listing":
        return (0,)
    if record["type"] == "output_buffer":
        # Per [[RFC-0001:C-OUTPUT-CAPTURE]]: output_buffer records sort last.
        return (2, record.get("name", ""))
    cta = tuple(record.get("cta", [0, 0, 0]))
    return (1, record["instr_idx"], cta, record.get("warp", 0), record.get("iteration", 0))


def main() -> None:
    path = sys.argv[1]
    with open(path) as f:
        lines = [line for line in f if line.strip()]

    lines.sort(key=sort_key)

    with open(path, "w") as f:
        for line in lines:
            if not line.endswith("\n"):
                line += "\n"
            f.write(line)


if __name__ == "__main__":
    main()
