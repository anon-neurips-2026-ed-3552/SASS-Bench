"""Data generator for SASS-BENCH-040-swish-glu-fused. Per [[ADR-0003]]."""
from __future__ import annotations

import math

from sass_bench.datagen_utils import run_datagen

N = 64


def build_variant(name: str) -> list[float]:
    gate: list[float] = []
    up: list[float] = []
    bias: list[float] = []
    for i in range(N):
        if name == "smooth":
            g = -2.2 + i * (4.4 / 63.0)
            u = 0.30 + (i % 16) * 0.07
            b = -0.40 + (i % 8) * 0.085
        elif name == "offset_branch":
            g = ((i % 11) - 5) * 0.42 + (i // 16) * 0.09
            u = 0.20 + ((i * 5) % 13) * 0.11
            b = -0.75 + ((i * 3) % 9) * 0.17
        elif name == "signed_mix":
            g = ((i % 9) - 4) * 0.57 + ((i >> 3) & 3) * 0.14
            u = ((i % 7) - 3) * 0.23 + 0.95
            b = ((i % 5) - 2) * 0.21
        else:
            raise ValueError(f"unknown variant: {name}")
        gate.append(float(g))
        up.append(float(u))
        bias.append(float(b))
    return gate + up + bias


def branch_bias(base: float, lane: int) -> float:
    if lane & 1:
        return base + 0.125
    return base - 0.0625


def expected_output(buf: list[float]) -> list[int]:
    gate = buf[:N]
    up = buf[N : 2 * N]
    bias = buf[2 * N :]
    out: list[int] = []
    for i in range(N):
        sig = 1.0 / (1.0 + math.exp(-gate[i]))
        swish = gate[i] * sig
        up_adj = up[i] + branch_bias(bias[i], i)
        y = swish * up_adj + ((i & 3) - 1) * 0.125
        out.append(int(round(y * 1024.0)))
    return out


def generate_variant(conf, var):
    name = var["name"]
    buf = build_variant(name)
    out = expected_output(buf)
    return buf, {"output": out}


run_datagen(generate_variant)
