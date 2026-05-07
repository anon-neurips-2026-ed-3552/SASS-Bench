"""Data generator for SASS-BENCH-013-sparse-gather. Per [[ADR-0003]].

Sparse gather-reduce: each thread reads an index, gathers a value from
a data array at that index, then all values are summed via warp reduction.
"""
from __future__ import annotations

import random

from sass_bench.datagen_utils import run_datagen

N_DATA = 1024
N_INDICES = 256


def generate_variant(conf, var):
    seed = conf.get("datagen", {}).get("seed", 42)

    data_min = var.get("data_min", 1)
    data_max = var.get("data_max", 100)
    idx_spread = var.get("idx_spread", N_DATA)

    rng = random.Random(seed)
    data = [rng.randint(data_min, data_max) for _ in range(N_DATA)]
    indices = [rng.randint(0, idx_spread - 1) for _ in range(N_INDICES)]

    expected_total = sum(data[idx] for idx in indices)

    return data + indices, {"total": [expected_total]}


run_datagen(generate_variant)
