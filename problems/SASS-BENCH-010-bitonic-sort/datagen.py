"""Data generator for SASS-BENCH-010-bitonic-sort. Per [[ADR-0003]].

Bitonic sort of key-value pairs. Input: N int32 keys.
Output: sorted keys + original indices (values).

For equal keys, the bitonic network is not stable, so we verify
only sorted keys. To avoid ambiguity, we generate distinct values.
"""
from __future__ import annotations

import random

from sass_bench.datagen_utils import run_datagen


def generate_variant(conf, var):
    datagen = conf.get("datagen", {})
    seed = datagen.get("seed", 42)
    n = datagen.get("n", 256)

    lo = var.get("min", 0)
    hi = var.get("max", 10000)

    rng = random.Random(seed)
    population = list(range(lo, hi + 1))
    rng.shuffle(population)
    data = population[:n]

    indexed = sorted(enumerate(data), key=lambda x: x[1])
    expected_keys = [v for _, v in indexed]
    expected_vals = [i for i, _ in indexed]

    return data, {"keys_out": expected_keys, "vals_out": expected_vals}


run_datagen(generate_variant)
