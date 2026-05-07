"""Data generator for SASS-BENCH-022-tma-swizzle-grid. Per [[ADR-0003]]."""
from __future__ import annotations

from sass_bench.datagen_utils import run_datagen

ROWS = 16
COLS = 16
N = ROWS * COLS


def _make_data(kind: str) -> list[int]:
    data: list[int] = []
    for row in range(ROWS):
        for col in range(COLS):
            if kind == "lattice":
                value = row * 131 + (col * col) * 3 - (((row ^ col) & 7) * 5)
            elif kind == "signed_lattice":
                value = row * 41 - col * 17 + (((row + col) & 3) * 23) - 220
            else:
                raise ValueError(f"unknown pattern kind: {kind}")
            data.append(value)
    return data


def _expected_groups(data: list[int]) -> list[int]:
    group_a = [0, 5, 10, 15]
    group_b = [3, 4, 9, 14]
    expected = [0] * (ROWS * 2)
    for row in range(ROWS):
        mask = (row & 0x6) << 1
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
