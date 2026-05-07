"""Validate that all variant.json files store bit-pattern integers.

Per [[ADR-0003]] and [[ADR-0008]], fields input_data and expected_* in
variant.json MUST contain integer bit patterns, not Python floats. This
script checks all variant.json files under problems/ and exits non-zero
if any violation is found.

Usage: python scripts/validate_variants.py [problems_dir]
"""

from __future__ import annotations

import json
import sys
from pathlib import Path

def _numeric_fields(data: dict) -> list[str]:
    """Return all fields that should contain integer bit patterns.

    These are "input_data" and any field starting with "expected_".
    Per [[ADR-0003]], all such fields in variant.json MUST be integer
    bit patterns, never Python float values.
    """
    return ["input_data"] + [k for k in data if k.startswith("expected_")]


def validate_file(path: Path) -> list[str]:
    errors: list[str] = []
    try:
        with open(path) as f:
            data = json.load(f)
    except Exception as e:
        return [f"{path}: JSON parse error: {e}"]

    for field in _numeric_fields(data):
        values = data.get(field)
        if values is None:
            continue
        if not isinstance(values, list):
            errors.append(f"{path}: {field} is not a list (got {type(values).__name__})")
            continue
        for i, v in enumerate(values):
            if isinstance(v, float):
                errors.append(
                    f"{path}: {field}[{i}] = {v!r} is a float — "
                    "must be an integer bit pattern (per ADR-0008)"
                )
            elif not isinstance(v, int):
                errors.append(
                    f"{path}: {field}[{i}] = {v!r} is {type(v).__name__} — "
                    "must be an integer bit pattern"
                )

    return errors


def main(argv: list[str] | None = None) -> int:
    args = argv if argv is not None else sys.argv[1:]
    root = Path(args[0]) if args else Path(__file__).parent.parent / "problems"

    variant_files = sorted(root.glob("*/*/variant.json"))
    if not variant_files:
        print(f"No variant.json files found under {root}", file=sys.stderr)
        return 0

    all_errors: list[str] = []
    for vf in variant_files:
        all_errors.extend(validate_file(vf))

    if all_errors:
        for err in all_errors:
            print(f"ERROR: {err}", file=sys.stderr)
        print(
            f"\n{len(all_errors)} violation(s) found in variant.json files.",
            file=sys.stderr,
        )
        return 1

    print(f"OK: {len(variant_files)} variant.json file(s) validated.", file=sys.stderr)
    return 0


if __name__ == "__main__":
    sys.exit(main())
