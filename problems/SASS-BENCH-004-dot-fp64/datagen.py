"""Data generator for SASS-BENCH-004-dot-fp64. Per [[ADR-0003]].

Mixed-precision dot product: two float32 arrays (a, b) packed into one
data buffer. Expected output is the FP64 dot product sum(a[i]*b[i]).

Integer values are used as float32 inputs to guarantee exact FP64 arithmetic
regardless of reduction order.
"""
from __future__ import annotations

import random

from sass_bench.datagen_utils import run_datagen


def generate_variant(conf, var):
    datagen = conf.get("datagen", {})
    seed = datagen.get("seed", 42)
    n = datagen.get("n", 32)

    lo = var.get("min", -100)
    hi = var.get("max", 100)

    rng = random.Random(seed)
    a_vals = [float(rng.randint(lo, hi)) for _ in range(n)]
    b_vals = [float(rng.randint(lo, hi)) for _ in range(n)]
    data = a_vals + b_vals

    expected = sum(a_vals[i] * b_vals[i] for i in range(n))

    return data, {"result": [expected]}


run_datagen(generate_variant)
