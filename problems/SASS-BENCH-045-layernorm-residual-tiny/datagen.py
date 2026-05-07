"""Data generator for SASS-BENCH-045-layernorm-residual-tiny. Per [[ADR-0003]]."""
from __future__ import annotations

import math

from sass_bench.datagen_utils import run_datagen

N = 128
EPS = 1e-5


def build_variant(name: str) -> list[float]:
    residual: list[float] = []
    main: list[float] = []
    gamma: list[float] = []
    beta: list[float] = []
    for i in range(N):
        if name == "smooth":
            r = -1.2 + i * (2.8 / 127.0)
            m = -0.7 + (i % 17) * 0.085
            g = 0.70 + (i % 16) * 0.026
            b = -0.30 + (i % 8) * 0.06125
        elif name == "shifted":
            r = 0.95 + ((i % 9) - 4) * 0.29 + (i // 16) * 0.05
            m = -0.35 + ((i * 5) % 13) * 0.14
            g = 0.58 + ((i * 7) % 19) * 0.029
            b = -0.75 + ((i * 3) % 11) * 0.115
        elif name == "signed_mix":
            r = ((i % 11) - 5) * 0.33 + ((i >> 2) & 7) * 0.07
            m = ((i % 7) - 3) * 0.41 + ((i >> 3) & 3) * 0.12
            g = 0.62 + ((i ^ (i >> 1)) & 15) * 0.022
            b = ((i % 7) - 3) * 0.14
        else:
            raise ValueError(f"unknown variant: {name}")
        residual.append(float(r))
        main.append(float(m))
        gamma.append(float(g))
        beta.append(float(b))
    return residual + main + gamma + beta


def expected_output(buf: list[float]) -> list[int]:
    residual = buf[:N]
    main = buf[N : 2 * N]
    gamma = buf[2 * N : 3 * N]
    beta = buf[3 * N :]
    x = [residual[i] + main[i] for i in range(N)]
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
