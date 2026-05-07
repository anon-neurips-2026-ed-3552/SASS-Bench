"""Data generator for SASS-BENCH-023-predicated-merge. Per [[ADR-0003]].

Single-warp predicated multi-path merge. Inputs are arranged so different
lanes take different paths before converging into a shared post-merge stage.
"""
from __future__ import annotations

from sass_bench.datagen_utils import run_datagen

N = 32


def path_value(x: int, lane: int) -> int:
    if x < 0:
        return ((x ^ 0x5A5A5A5A) & 0x3FF) - lane * 7
    if (x & 1) == 0:
        value = x * 3 + lane
        return value - 257 if value > 900 else value
    value = -x + (lane << 3) + 17
    return value + 111 if value < -300 else value


def expected_output(data: list[int]) -> list[int]:
    out: list[int] = []
    for lane, x in enumerate(data):
        v = path_value(x, lane)
        peer = path_value(data[lane ^ 1], lane ^ 1)
        merged = v + peer + ((lane & 3) << 4)
        if lane & 1:
            merged ^= 0x55
        else:
            merged += 0x33
        out.append(merged)
    return out


def build_variant(name: str) -> list[int]:
    data: list[int] = []
    for lane in range(N):
        if name == "balanced_paths":
            selector = lane % 3
            if selector == 0:
                data.append(-(17 + lane * 9))
            elif selector == 1:
                data.append(40 + lane * 10)
            else:
                data.append(33 + lane * 8)
        elif name == "skewed_paths":
            if lane in {3, 14, 27, 30}:
                data.append(-(29 + lane * 5))
            elif lane in {9, 21, 25}:
                data.append(55 + lane * 6)
            else:
                data.append(120 + lane * 12)
        elif name == "signed_mix":
            if lane % 4 == 0:
                data.append(-(91 + lane * 11))
            elif lane % 4 == 1:
                data.append(260 + lane * 14)
            elif lane % 4 == 2:
                data.append(71 + lane * 10)
            else:
                data.append(-(37 + lane * 13))
        else:
            raise ValueError(f"unknown variant: {name}")
    return data


def generate_variant(conf, var):
    name = var["name"]
    data = build_variant(name)
    out = expected_output(data)
    return data, {"output": out}


run_datagen(generate_variant)
