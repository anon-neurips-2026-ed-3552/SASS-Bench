"""Data generator for SASS-BENCH-030-transcendental-mix. Per [[ADR-0003]].

Python reference uses IEEE 754 correctly-rounded math; GPU uses MUFU
faithful-rounding. Differences up to 1 ULP are accepted per [[ADR-0010]].
"""
from __future__ import annotations

import math

from sass_bench.datagen_utils import run_datagen

LANES = 32
N = LANES * 2


def build_variant(name: str) -> list[float]:
    values: list[float] = []
    xs: list[float] = []
    ys: list[float] = []
    for lane in range(LANES):
        if name == "smooth_positive":
            x = 0.75 + lane * 0.125
            y = 1.50 + lane * 0.1875
        elif name == "wide_positive":
            x = 0.50 + (lane % 8) * 0.375 + (lane // 8) * 0.625
            y = 2.25 + (lane % 4) * 0.75 + (lane // 4) * 0.28125
        elif name == "staggered_mix":
            x = 0.625 + (lane * 0.15625) + ((lane & 3) * 0.03125)
            y = 1.25 + (lane * 0.21875) + (((lane >> 1) & 3) * 0.0625)
        else:
            raise ValueError(f"unknown variant: {name}")
        xs.append(float(x))
        ys.append(float(y))
    values.extend(xs)
    values.extend(ys)
    return values


def expected_output(values: list[float]) -> list[float]:
    """Python IEEE 754 reference — may differ from GPU MUFU by ±1 ULP."""
    out: list[float] = []
    for lane in range(LANES):
        x = values[lane]
        y = values[lane + LANES]
        e = math.pow(2.0, x * 0.25)
        lg = math.log2(y)
        rsq = 1.0 / math.sqrt(y + 1.0)
        recip = 1.0 / (x + 2.0)
        acc = e + lg - rsq * recip
        out.append(acc)
    return out


def generate_variant(conf, var):
    name = var["name"]
    values = build_variant(name)
    out = expected_output(values)
    return values, {"output": out}


run_datagen(generate_variant)
