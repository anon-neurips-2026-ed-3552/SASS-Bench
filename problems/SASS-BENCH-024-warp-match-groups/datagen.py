"""Data generator for SASS-BENCH-024-warp-match-groups. Per [[ADR-0003]].

Generates a single-warp key/value input where identical keys form match-any
groups of varying sizes.
"""
from __future__ import annotations

from sass_bench.datagen_utils import run_datagen

N = 32


def build_variant(name: str) -> tuple[list[int], list[int]]:
    keys: list[int] = []
    values: list[int] = []
    for lane in range(N):
        if name == "balanced_groups":
            key = lane // 4
            value = 20 + lane * 7
        elif name == "alternating_groups":
            key = (lane % 2) + ((lane // 8) * 2)
            value = ((lane * 11) % 97) - 30
        elif name == "ragged_groups":
            if lane < 3:
                key = 0
            elif lane < 8:
                key = 1
            elif lane < 15:
                key = 2
            elif lane < 16:
                key = 3
            elif lane < 24:
                key = 4
            else:
                key = 5 + ((lane - 24) // 2)
            value = 100 - lane * 5 if lane & 1 else -40 + lane * 9
        else:
            raise ValueError(f"unknown variant: {name}")
        keys.append(key)
        values.append(value)
    return keys, values


def expected_output(keys: list[int], values: list[int]) -> list[int]:
    out: list[int] = []
    for lane, key in enumerate(keys):
        group_lanes = [src for src, other in enumerate(keys) if other == key]
        total = sum(values[src] for src in group_lanes)
        out.append(total + len(group_lanes) * 17 + group_lanes[0])
    return out


def generate_variant(conf, var):
    name = var["name"]
    keys, values = build_variant(name)
    out = expected_output(keys, values)
    return keys + values, {"output": out}


run_datagen(generate_variant)
