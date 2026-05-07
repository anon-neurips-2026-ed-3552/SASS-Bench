"""Data generator for SASS-BENCH-007-popcount. Per [[ADR-0003]].

SWAR popcount + warp butterfly reduction.
Generates 32 uint32 values per variant. The expected result is the sum
of popcount of all non-zero values (matching the kernel's divergent path).

Variants:
  dense  — values 0x80000000-0xFFFFFFFF (many bits set)
  sparse — values 0-255 (few bits set)
  mixed  — full uint32 range
"""
from __future__ import annotations

import random

from sass_bench.datagen_utils import run_datagen

N = 32


def popcount(x: int) -> int:
    """Population count of a uint32 value."""
    return bin(x & 0xFFFFFFFF).count("1")


def generate_variant(conf, var):
    seed = conf.get("datagen", {}).get("seed", 42)

    lo = var.get("min", 0)
    hi = var.get("max", 0xFFFFFFFF)

    rng = random.Random(seed)
    data = [rng.randint(lo, hi) for _ in range(N)]

    expected_total = sum(popcount(v) for v in data if v != 0)

    return data, {"result": [expected_total]}


run_datagen(generate_variant)
