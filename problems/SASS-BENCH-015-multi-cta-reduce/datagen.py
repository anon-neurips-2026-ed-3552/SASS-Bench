"""Data generator for SASS-BENCH-015-multi-cta-reduce. Per [[ADR-0003]].

Two-stage reduction: 2 CTAs each reduce 256 elements.
Outputs are the 2 partial sums and the final total.
"""
from __future__ import annotations

import random

from sass_bench.datagen_utils import run_datagen

NUM_CTAS = 2
PER_CTA = 256


def generate_variant(conf, var):
    datagen = conf.get("datagen", {})
    seed = datagen.get("seed", 42)
    n = datagen.get("n", NUM_CTAS * PER_CTA)

    lo = var.get("min", 0)
    hi = var.get("max", 1000)

    rng = random.Random(seed)
    data = [rng.randint(lo, hi) for _ in range(n)]

    partials = []
    for c in range(NUM_CTAS):
        s = sum(data[c * PER_CTA : (c + 1) * PER_CTA])
        partials.append(s)

    return data, {"partials": partials, "total": [sum(partials)]}


run_datagen(generate_variant)
