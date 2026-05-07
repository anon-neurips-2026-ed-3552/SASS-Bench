"""Data generator for SASS-BENCH-021-tma-swizzle-reduce. Per [[ADR-0003]]."""
from __future__ import annotations

from sass_bench.datagen_utils import run_datagen

ROWS = 8
COLS = 32
N = ROWS * COLS


def _make_data(kind: str) -> list[int]:
    data: list[int] = []
    for row in range(ROWS):
        for col in range(COLS):
            if kind == "coded_rows":
                value = row * 257 + col * 11 + (((row * 5) + (col * 3)) % 19) - ((col & 3) * 5)
            elif kind == "signed_blocks":
                value = (row - 3) * 73 - (col * 9) + (((col >> 1) & 3) * 17)
            else:
                raise ValueError(f"unknown pattern kind: {kind}")
            data.append(value)
    return data


def _expected_groups(data: list[int]) -> list[int]:
    group_a = [1, 6, 11, 12]
    group_b = [4, 9, 18, 23]
    expected = [0] * (ROWS * 2)
    for row in range(ROWS):
        mask = row << 2
        base = row * COLS
        for col in group_a:
            expected[row] += data[base + (col ^ mask)]
        for col in group_b:
            expected[row + ROWS] += data[base + (col ^ mask)]
    return expected


def generate_variant(conf, var):
    pattern = var["pattern"]
    data = _make_data(pattern)
    expected = _expected_groups(data)
    return data, {"output": expected}


run_datagen(generate_variant)
