"""Data generator for SASS-BENCH-014-histogram-large. Per [[ADR-0003]].

Grid-stride histogram: N integers binned into 16 bins via val % 16.
Large inputs (4096) to exercise datagen_script feature.
"""
from __future__ import annotations

import random

from sass_bench.datagen_utils import run_datagen

NUM_BINS = 16


def generate_variant(conf, var):
    datagen = conf.get("datagen", {})
    seed = datagen.get("seed", 42)
    n = datagen.get("n", 4096)

    lo = var.get("min", 0)
    hi = var.get("max", 255)

    rng = random.Random(seed)
    data = [rng.randint(lo, hi) for _ in range(n)]

    bins = [0] * NUM_BINS
    for val in data:
        bins[val % NUM_BINS] += 1

    return data, {"bins": bins}


run_datagen(generate_variant)
