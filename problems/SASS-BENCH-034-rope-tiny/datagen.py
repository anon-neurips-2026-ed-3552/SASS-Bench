"""Data generator for SASS-BENCH-034-rope-tiny. Per [[ADR-0003]]."""
from __future__ import annotations

import math

from sass_bench.datagen_utils import run_datagen

PAIRS = 32
N = PAIRS * 4


def build_variant(name: str) -> list[float]:
    even: list[float] = []
    odd: list[float] = []
    cos_v: list[float] = []
    sin_v: list[float] = []
    for i in range(PAIRS):
        if name == "smooth_angles":
            x0 = -1.0 + i * 0.0625
            x1 = 0.5 - i * 0.03125
            theta = 0.05 * i
        elif name == "offset_angles":
            x0 = ((i % 7) - 3) * 0.27 + (i // 8) * 0.03125
            x1 = ((i % 5) - 2) * -0.19 + (i // 4) * 0.015625
            theta = 0.17 + 0.035 * i
        elif name == "signed_mix":
            x0 = ((i % 9) - 4) * 0.21
            x1 = ((i % 11) - 5) * 0.18
            theta = 0.11 + 0.041 * i
        else:
            raise ValueError(f"unknown variant: {name}")
        even.append(float(x0))
        odd.append(float(x1))
        cos_v.append(float(math.cos(theta)))
        sin_v.append(float(math.sin(theta)))
    return even + odd + cos_v + sin_v


def expected_output(buf: list[float]) -> list[int]:
    even = buf[:PAIRS]
    odd = buf[PAIRS : PAIRS * 2]
    cos_v = buf[PAIRS * 2 : PAIRS * 3]
    sin_v = buf[PAIRS * 3 :]
    out: list[int] = []
    for i in range(PAIRS):
        y0 = even[i] * cos_v[i] - odd[i] * sin_v[i]
        y1 = even[i] * sin_v[i] + odd[i] * cos_v[i]
        out.append(int(round(y0 * 1024.0)))
        out.append(int(round(y1 * 1024.0)))
    return out


def generate_variant(conf, var):
    name = var["name"]
    buf = build_variant(name)
    out = expected_output(buf)
    return buf, {"output": out}


run_datagen(generate_variant)
