"""Data generator for SASS-BENCH-033-rmsnorm-tiny. Per [[ADR-0003]]."""
from __future__ import annotations

import math

from sass_bench.datagen_utils import run_datagen

N = 128
EPS = 1e-5


def build_variant(name: str) -> list[float]:
    xs: list[float] = []
    ws: list[float] = []
    for i in range(N):
        if name == "smooth":
            x = -1.5 + i * (3.0 / 127.0)
            w = 0.75 + (i % 16) * 0.03125
        elif name == "spiky":
            x = ((i % 11) - 5) * 0.375 + (0.125 if (i & 7) == 0 else 0.0)
            w = 0.60 + ((i * 7) % 23) * 0.021
        elif name == "signed_mix":
            x = ((i % 9) - 4) * 0.42 + ((i // 9) * 0.015625)
            w = 0.55 + ((i ^ (i >> 2)) & 15) * 0.0375
        else:
            raise ValueError(f"unknown variant: {name}")
        xs.append(float(x))
        ws.append(float(w))
    return xs + ws


def expected_output(buf: list[float]) -> list[int]:
    x = buf[:N]
    w = buf[N:]
    sumsq = sum(v * v for v in x)
    inv_rms = 1.0 / math.sqrt(sumsq / N + EPS)
    return [int(round(x[i] * inv_rms * w[i] * 1024.0)) for i in range(N)]


def generate_variant(conf, var):
    name = var["name"]
    buf = build_variant(name)
    out = expected_output(buf)
    return buf, {"output": out}


run_datagen(generate_variant)
