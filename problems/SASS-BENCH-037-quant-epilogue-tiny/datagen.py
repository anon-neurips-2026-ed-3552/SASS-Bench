"""Data generator for SASS-BENCH-037-quant-epilogue-tiny. Per [[ADR-0003]]."""
from __future__ import annotations

from sass_bench.datagen_utils import run_datagen

LANES = 32
N = LANES * 4


def build_variant(name: str) -> list[float]:
    acc: list[float] = []
    scale: list[float] = []
    bias: list[float] = []
    for i in range(LANES):
        if name == "smooth":
            a = -2.0 + i * (4.5 / 31.0)
            s = 0.35 + (i % 8) * 0.09
            b = -0.5 + (i % 5) * 0.21
        elif name == "clamp_heavy":
            a = ((i % 7) - 3) * 2.25 + (i // 8) * 0.5
            s = 0.8 + ((i * 5) % 9) * 0.19
            b = -3.0 + (i % 6) * 0.85
        elif name == "signed_mix":
            a = ((i % 11) - 5) * 1.35 + ((i >> 2) & 3) * 0.33
            s = 0.5 + ((i ^ (i >> 1)) & 7) * 0.11
            b = ((i % 9) - 4) * 0.42
        else:
            raise ValueError(f"unknown variant: {name}")
        acc.append(float(a))
        scale.append(float(s))
        bias.append(float(b))
    return acc + scale + bias + [0.0] * LANES


def clamp_int8(x: int) -> int:
    return max(-128, min(127, x))


def expected_output(buf: list[float]) -> list[int]:
    acc = buf[:LANES]
    scale = buf[LANES : LANES * 2]
    bias = buf[LANES * 2 : LANES * 3]
    out: list[int] = []
    for i in range(LANES):
        y = acc[i] * scale[i] + bias[i]
        q = clamp_int8(int(round(y * 16.0)))
        out.append(q & 0xFF)
    return out


def generate_variant(conf, var):
    name = var["name"]
    buf = build_variant(name)
    out = expected_output(buf)
    return buf, {"output": out}


run_datagen(generate_variant)
