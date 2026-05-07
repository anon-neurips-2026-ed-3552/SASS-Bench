"""Data generator for SASS-BENCH-009-gemm-tile. Per [[ADR-0003]].

Tiled GEMM: C[M×N] = A[M×K] × B[K×N] with FP64 accumulation.
A and B are packed contiguously as float32. M=N=16, K=32.
Integer values as float32 inputs guarantee exact FP64 arithmetic.
"""
from __future__ import annotations

import random

from sass_bench.datagen_utils import run_datagen

M, N, K = 16, 16, 32


def generate_variant(conf, var):
    seed = conf.get("datagen", {}).get("seed", 42)

    lo = var.get("min", 1)
    hi = var.get("max", 10)

    rng = random.Random(seed)
    a_vals = [float(rng.randint(lo, hi)) for _ in range(M * K)]
    b_vals = [float(rng.randint(lo, hi)) for _ in range(K * N)]
    data = a_vals + b_vals

    c_vals = []
    for i in range(M):
        for j in range(N):
            s = 0.0
            for k in range(K):
                s += a_vals[i * K + k] * b_vals[k * N + j]
            c_vals.append(s)

    return data, {"C": c_vals}


run_datagen(generate_variant)
