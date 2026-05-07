"""Data generator for SASS-BENCH-011-binary-search. Per [[ADR-0003]].

Binary search: 256 threads each search a sorted array for their target.
Output is the index where each target was found, or -1 if not found.
"""
from __future__ import annotations

import bisect
import random

from sass_bench.datagen_utils import run_datagen

N_SORTED = 256
N_TARGETS = 256


def generate_variant(conf, var):
    seed = conf.get("datagen", {}).get("seed", 42)

    hit_rate = var.get("hit_rate", 0.5)

    rng = random.Random(seed)
    pool = sorted(rng.sample(range(0, 10000), N_SORTED))

    targets = []
    for _ in range(N_TARGETS):
        if rng.random() < hit_rate:
            targets.append(rng.choice(pool))
        else:
            val = rng.randint(0, 10000)
            while val in pool:
                val = rng.randint(0, 10000)
            targets.append(val)

    pool_set = set(pool)
    expected = []
    for t in targets:
        if t in pool_set:
            idx = bisect.bisect_left(pool, t)
            expected.append(idx)
        else:
            expected.append(-1)

    return pool + targets, {"results": expected}


run_datagen(generate_variant)
