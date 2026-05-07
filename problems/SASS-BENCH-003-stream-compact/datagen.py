"""Data generator for SASS-BENCH-003-stream-compact. Per [[ADR-0003]]."""
from __future__ import annotations

import random

from sass_bench.datagen_utils import run_datagen


def generate_variant(conf, var):
    datagen = conf.get("datagen", {})
    seed = datagen.get("seed", 42)
    n = datagen.get("n", 32)

    lo = var.get("min", -1000)
    hi = var.get("max", 1000)

    rng = random.Random(seed)
    data = [rng.randint(lo, hi) for _ in range(n)]

    compacted = [v for v in data if v > 0]
    count = len(compacted)
    expected_output = compacted + [0] * (n - count)
    expected_count = [count]

    return data, {"output": expected_output, "count": expected_count}


run_datagen(generate_variant)
