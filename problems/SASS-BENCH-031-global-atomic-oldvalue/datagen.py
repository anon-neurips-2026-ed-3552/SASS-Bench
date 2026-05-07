"""Data generator for SASS-BENCH-031-global-atomic-oldvalue. Per [[ADR-0003]]."""
from __future__ import annotations

from sass_bench.datagen_utils import run_datagen

CTAS = 2
LANES = 32
N = CTAS * LANES


def build_variant(name: str) -> list[int]:
    data: list[int] = []
    for i in range(N):
        if name == "balanced":
            value = 40 + i * 9
        elif name == "skewed":
            value = 120 + (i % 8) * 5 - (i // 8) * 17
        elif name == "signed":
            value = (95 - i * 7) if (i & 1) == 0 else (-70 + i * 11)
        else:
            raise ValueError(f"unknown variant: {name}")
        data.append(value)
    return data


def reference(data: list[int]) -> list[int]:
    phase_totals = [0] * 8
    counters = [0] * 4
    output = [0] * 12

    for cta in range(CTAS):
        for tid in range(LANES):
            idx = cta * LANES + tid
            bucket = ((tid >> 1) ^ cta) & 3
            delta0 = ((data[idx] ^ (tid * 17 + cta * 29)) & 31) + 1
            phase_totals[cta * 4 + bucket] += delta0

    for tid in range(4):
        delta1 = phase_totals[tid] + (tid + 1) * 7
        old = counters[tid]
        counters[tid] += delta1
        output[tid] = old ^ (delta1 << 1) ^ 0x1234 ^ (tid * 9)

    for tid in range(4):
        delta1 = phase_totals[4 + tid] + (tid + 1) * 11
        old = counters[tid]
        counters[tid] += delta1
        output[4 + tid] = old ^ (delta1 << 1) ^ 0x4321 ^ (tid * 9)
        output[8 + tid] = counters[tid]

    return output


def generate_variant(conf, var):
    name = var["name"]
    data = build_variant(name)
    out = reference(data)
    return data, {"output": out}


run_datagen(generate_variant)
