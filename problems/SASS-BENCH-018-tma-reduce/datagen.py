"""Data generator for SASS-BENCH-018-tma-reduce. Per [[ADR-0003]]."""
from __future__ import annotations

import random

from sass_bench.datagen_utils import run_datagen


def generate_variant(conf, var):
    datagen = conf.get("datagen", {})
    seed = datagen.get("seed", 42)
    n = datagen.get("n", 256)

    lo = var.get("min", 0)
    hi = var.get("max", 1000)

    rng = random.Random(seed)
    data = [rng.randint(lo, hi) for _ in range(n)]

    expected = sum(data)

    return data, {"output": [expected]}


run_datagen(generate_variant)
