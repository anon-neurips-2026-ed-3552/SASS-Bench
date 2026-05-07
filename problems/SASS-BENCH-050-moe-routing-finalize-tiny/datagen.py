"""Data generator for SASS-BENCH-050-moe-routing-finalize-tiny. Per [[ADR-0003]]."""
from __future__ import annotations

import random

from sass_bench.datagen_utils import run_datagen

SEED = 42
TOKENS = 64
EXPERTS = 4
N = TOKENS * 2


def make_variant(name: str, rng: random.Random):
    if name == "balanced_experts":
        expert_ids = [(i % EXPERTS) for i in range(TOKENS)]
        rng.shuffle(expert_ids)
        scores = [((i * 37) % 401) - 200 for i in range(TOKENS)]
    elif name == "hot_expert":
        expert_ids = [0 if (i % 4) != 3 else ((i // 4) % EXPERTS) for i in range(TOKENS)]
        scores = [180 - ((i * 29) % 361) for i in range(TOKENS)]
    elif name == "signed_scores":
        expert_ids = [((i * 5 + 1) % EXPERTS) for i in range(TOKENS)]
        scores = [((i * 53) % 701) - 350 for i in range(TOKENS)]
    else:
        raise ValueError(f"unknown variant {name}")

    counts = [0] * EXPERTS
    for expert in expert_ids:
        counts[expert] += 1
    offsets = [0] * EXPERTS
    running = 0
    for i in range(EXPERTS):
        offsets[i] = running
        running += counts[i]

    payload = expert_ids + scores
    expected_output = counts + offsets
    return payload, expected_output


def generate_variant(conf, var):
    name = var["name"]
    rng = random.Random(SEED)
    payload, expected = make_variant(name, rng)
    return payload, {"output": expected}


run_datagen(generate_variant)
