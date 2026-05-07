"""Data generator for SASS-BENCH-017-warp-special. Per [[ADR-0003]]."""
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

    partials = [0, 0, 0, 0]
    for tile_idx in range(2):
        tile_base = tile_idx * 128
        for w in range(4):
            partials[w] += sum(data[tile_base + w * 32 : tile_base + (w + 1) * 32])

    return data, {"output": partials}


run_datagen(generate_variant)
