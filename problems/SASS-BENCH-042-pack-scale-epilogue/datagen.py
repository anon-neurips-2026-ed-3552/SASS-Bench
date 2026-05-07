"""Data generator for SASS-BENCH-042-pack-scale-epilogue. Per [[ADR-0003]]."""
from __future__ import annotations

from sass_bench.datagen_utils import run_datagen

LANES = 32
GROUP = 4
SCALES = LANES // GROUP
N = LANES * 2 + SCALES


def build_variant(name: str) -> list[float]:
    acc: list[float] = []
    bias: list[float] = []
    scales: list[float] = []
    for i in range(LANES):
        if name == "smooth":
            a = -1.8 + i * (4.1 / 31.0)
            b = -0.55 + (i % 8) * 0.14
        elif name == "clamp_pack":
            a = ((i % 9) - 4) * 1.45 + (i // 8) * 0.35
            b = -1.5 + ((i * 3) % 7) * 0.48
        elif name == "signed_mix":
            a = ((i % 11) - 5) * 0.92 + ((i >> 2) & 3) * 0.27
            b = ((i % 5) - 2) * 0.33
        else:
            raise ValueError(f"unknown variant: {name}")
        acc.append(float(a))
        bias.append(float(b))
    for g in range(SCALES):
        if name == "smooth":
            s = 0.55 + g * 0.08
        elif name == "clamp_pack":
            s = 0.95 + (g % 4) * 0.21
        elif name == "signed_mix":
            s = 0.65 + ((g * 5) % 7) * 0.12
        else:
            raise ValueError(f"unknown variant: {name}")
        scales.append(float(s))
    return acc + bias + scales


def clamp_nibble(x: int) -> int:
    return max(-8, min(7, x))


def expected_output(buf: list[float]) -> list[int]:
    acc = buf[:LANES]
    bias = buf[LANES : 2 * LANES]
    scales = buf[2 * LANES :]
    packed: list[int] = []
    for g in range(SCALES):
        word = 0
        for j in range(GROUP):
            lane = g * GROUP + j
            y = acc[lane] * scales[g] + bias[lane]
            q = clamp_nibble(int(round(y * 4.0)))
            nib = q & 0xF
            word |= nib << (j * 4)
        packed.append(word)
    return packed


def generate_variant(conf, var):
    name = var["name"]
    buf = build_variant(name)
    out = expected_output(buf)
    return buf, {"output": out}


run_datagen(generate_variant)
