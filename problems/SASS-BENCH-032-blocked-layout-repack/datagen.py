"""Data generator for SASS-BENCH-032-blocked-layout-repack. Per [[ADR-0003]]."""
from __future__ import annotations

from sass_bench.datagen_utils import run_datagen

ROWS = 8
COLS = 8
N = ROWS * COLS


def blocked_index(row: int, col: int) -> int:
    block_row = row // 2
    block_col = col // 4
    in_block_row = row % 2
    in_block_col = col % 4
    blocks_per_row = COLS // 4
    return (((block_row * blocks_per_row) + block_col) * 8) + (in_block_row * 4) + in_block_col


def build_variant(name: str) -> list[int]:
    values: list[int] = []
    for row in range(ROWS):
        for col in range(COLS):
            if name == "coded_tile":
                value = row * 100 + col * 7 + ((row * 3 + col) % 5) * 13
            elif name == "signed_tile":
                value = (row - 3) * 41 - col * 9 + ((col ^ row) & 3) * 17
            elif name == "block_emphasis":
                value = row * 73 + col * 19 + blocked_index(row, col) * 3
            else:
                raise ValueError(f"unknown variant: {name}")
            values.append(value)
    return values


def expected_output(values: list[int]) -> list[int]:
    out: list[int] = []
    for tid in range(32):
        row = tid >> 2
        col = (tid & 3) * 2
        row_major_idx = row * COLS + col
        v0 = values[row_major_idx]

        remap_row = (row + 3) & 7
        remap_col = col ^ (3 if (row & 1) else 1)
        block_idx = blocked_index(remap_row, remap_col)
        v1 = values[block_idx]

        out.append(v0 * 3 + v1 * 5 + row * 17 - col * 11)
    return out


def generate_variant(conf, var):
    name = var["name"]
    values = build_variant(name)
    out = expected_output(values)
    return values, {"output": out}


run_datagen(generate_variant)
