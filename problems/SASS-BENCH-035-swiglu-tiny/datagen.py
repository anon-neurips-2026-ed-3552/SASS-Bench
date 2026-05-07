"""Data generator for SASS-BENCH-035-swiglu-tiny. Per [[ADR-0003]]."""
from __future__ import annotations

import math

from sass_bench.datagen_utils import run_datagen

N = 64


def build_variant(name: str) -> list[float]:
    gate: list[float] = []
    up: list[float] = []
    for i in range(N):
        if name == "smooth":
            g = -2.5 + i * (5.0 / 63.0)
            u = 0.4 + (i % 16) * 0.085
        elif name == "signed_mix":
            g = ((i % 11) - 5) * 0.46 + (i // 16) * 0.0625
            u = ((i % 9) - 4) * 0.29 + ((i >> 3) & 3) * 0.11
        elif name == "offset_gate":
            g = -1.2 + ((i * 7) % 29) * 0.14
            u = 0.25 + ((i * 5) % 17) * 0.095
        else:
            raise ValueError(f"unknown variant: {name}")
        gate.append(float(g))
        up.append(float(u))
    return gate + up


def expected_output(buf: list[float]) -> list[int]:
    gate = buf[:N]
    up = buf[N:]
    out: list[int] = []
    for i in range(N):
        sig = 1.0 / (1.0 + math.exp(-gate[i]))
        y = gate[i] * sig * up[i]
        out.append(int(round(y * 1024.0)))
    return out


def generate_variant(conf, var):
    name = var["name"]
    buf = build_variant(name)
    out = expected_output(buf)
    return buf, {"output": out}


run_datagen(generate_variant)
