"""Data generator for SASS-BENCH-039-layernorm-tiny. Per [[ADR-0003]]."""
from __future__ import annotations

import math

from sass_bench.datagen_utils import run_datagen

N = 128
EPS = 1e-5


def build_variant(name: str) -> list[float]:
    x: list[float] = []
    gamma: list[float] = []
    beta: list[float] = []
    for i in range(N):
        if name == "smooth":
            xv = -2.0 + i * (4.25 / 127.0)
            g = 0.75 + (i % 16) * 0.028
            b = -0.35 + (i % 8) * 0.0625
        elif name == "shifted":
            xv = 1.25 + ((i % 13) - 6) * 0.37 + (i // 16) * 0.042
            g = 0.55 + ((i * 7) % 19) * 0.031
            b = -0.8 + ((i * 5) % 11) * 0.11
        elif name == "signed_mix":
            xv = ((i % 9) - 4) * 0.58 + ((i >> 3) & 7) * 0.09375
            g = 0.60 + ((i ^ (i >> 2)) & 15) * 0.024
            b = ((i % 7) - 3) * 0.145
        else:
            raise ValueError(f"unknown variant: {name}")
        x.append(float(xv))
        gamma.append(float(g))
        beta.append(float(b))
    return x + gamma + beta


def expected_output(buf: list[float]) -> list[int]:
    x = buf[:N]
    gamma = buf[N : 2 * N]
    beta = buf[2 * N :]
    mean = sum(x) / N
    var = sum((v - mean) * (v - mean) for v in x) / N
    inv_std = 1.0 / math.sqrt(var + EPS)
    return [int(round((((x[i] - mean) * inv_std) * gamma[i] + beta[i]) * 1024.0)) for i in range(N)]


def generate_variant(conf, var):
    name = var["name"]
    buf = build_variant(name)
    out = expected_output(buf)
    return buf, {"output": out}


run_datagen(generate_variant)
