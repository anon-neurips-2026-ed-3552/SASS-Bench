"""Data generator for SASS-BENCH-006-stencil. Per [[ADR-0003]].

1D 5-point Jacobi stencil with high register pressure.
Input: N float32 values (integers stored as float for exact arithmetic).
Output: N float32 stencil results.
"""
from __future__ import annotations

import random

from sass_bench.datagen_utils import run_datagen


def compute_stencil(data: list[float], n: int) -> list[float]:
    """Exact same computation as the CUDA kernel."""
    tile = [0.0] * 2 + list(data) + [0.0] * 2

    out = []
    for tid in range(n):
        gid = tid + 2

        v0 = tile[gid - 2]
        v1 = tile[gid - 1]
        v2 = tile[gid]
        v3 = tile[gid + 1]
        v4 = tile[gid + 2]

        c0 = 0.375
        c1 = 0.25
        c2 = 0.125
        c3 = 0.0625
        c4 = 0.03125
        c5 = 0.15625
        c6 = 0.09375
        c7 = 0.046875

        r1 = c0 * v2 + c1 * (v1 + v3) + c2 * (v0 + v4)
        r2 = c3 * v0 + c4 * v1 + c0 * v2 + c4 * v3 + c3 * v4
        r3 = r1 * c1 + r2 * c2 + v2 * c0
        r4 = r1 * c5 + r2 * c6 + v0 * c7 + v4 * c7
        r5 = r3 * c0 + r4 * c1 + r1 * c3 + r2 * c4
        r6 = v1 * c5 + v3 * c6 + r5 * c2 + r3 * c7
        r7 = (r5 * c0 + r6 * c1 + r4 * c2 + r3 * c3 + r2 * c4
              + r1 * c5 + v2 * c6 + v0 * c7 + v4 * c7)

        out.append(r7)

    return out


def generate_variant(conf, var):
    datagen = conf.get("datagen", {})
    seed = datagen.get("seed", 42)
    n = datagen.get("n", 256)

    lo = var.get("min", 1)
    hi = var.get("max", 100)

    rng = random.Random(seed)
    data = [float(rng.randint(lo, hi)) for _ in range(n)]

    expected = compute_stencil(data, n)

    return data, {"output": expected}


run_datagen(generate_variant)
