"""Data generator for SASS-BENCH-012-softmax. Per [[ADR-0003]].

Softmax: output[i] = exp(x[i] - max(x)) / sum(exp(x[j] - max(x))).

Python reference is stored as expected_output_ref. Authoritative GPU ground
truth is captured by the extractor via [[extract.outputs]] per
[[RFC-0001:C-OUTPUT-CAPTURE]] and supersedes the Python reference in full.json.
"""
from __future__ import annotations

import math
import random

from sass_bench.datagen_utils import run_datagen


def generate_variant(conf, var):
    n = conf["datagen"]["n"]
    seed = conf["datagen"]["seed"]
    lo, hi = var.get("min", -10), var.get("max", 10)

    rng = random.Random(seed)
    data = [float(rng.randint(lo, hi)) for _ in range(n)]

    max_val = max(data)
    exps = [math.exp(x - max_val) for x in data]
    sum_exp = sum(exps)
    softmax = [e / sum_exp for e in exps]

    return data, {"output": softmax}


run_datagen(generate_variant)
