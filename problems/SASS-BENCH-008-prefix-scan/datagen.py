"""Data generator for SASS-BENCH-008-prefix-scan. Per [[ADR-0003]].

Inclusive prefix sum: output[i] = sum(input[0..i]).
"""
from __future__ import annotations

import random

from sass_bench.datagen_utils import run_datagen


def generate_variant(conf, var):
    datagen = conf.get("datagen", {})
    seed = datagen.get("seed", 42)
    n = datagen.get("n", 256)

    lo = var.get("min", 0)
    hi = var.get("max", 100)

    rng = random.Random(seed)
    data = [rng.randint(lo, hi) for _ in range(n)]

    prefix = []
    acc = 0
    for v in data:
        acc += v
        prefix.append(acc)

    return data, {"output": prefix}


run_datagen(generate_variant)
