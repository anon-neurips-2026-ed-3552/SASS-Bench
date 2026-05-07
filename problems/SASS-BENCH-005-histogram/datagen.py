"""Data generator for SASS-BENCH-005-histogram. Per [[ADR-0003]].

Histogram: bin N integers into num_bins bins via val % num_bins.
Output is the bin counts array.
"""
from __future__ import annotations

import random

from sass_bench.datagen_utils import run_datagen

NUM_BINS = 16


def generate_variant(conf, var):
    datagen = conf.get("datagen", {})
    seed = datagen.get("seed", 42)
    n = datagen.get("n", 256)

    lo = var.get("min", 0)
    hi = var.get("max", 255)

    rng = random.Random(seed)
    data = [rng.randint(lo, hi) for _ in range(n)]

    bins = [0] * NUM_BINS
    for val in data:
        bins[val % NUM_BINS] += 1

    return data, {"bins": bins}


run_datagen(generate_variant)
