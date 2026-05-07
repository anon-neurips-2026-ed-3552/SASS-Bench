"""Data generator for SASS-BENCH-016-bf16-dot. Per [[ADR-0003]]."""
from __future__ import annotations

import random
import struct

from sass_bench.datagen_utils import f32_bits, run_datagen


def to_bf16(f_val: float) -> float:
    bits = f32_bits(f_val)
    bits += 0x7FFF + ((bits >> 16) & 1)
    bits &= 0xFFFF0000
    return struct.unpack("<f", struct.pack("<I", bits))[0]


def generate_variant(conf, var):
    datagen = conf.get("datagen", {})
    seed = datagen.get("seed", 42)
    n = datagen.get("n", 64)

    lo = var.get("min", -10.0)
    hi = var.get("max", 10.0)

    rng = random.Random(seed)
    a = [round(rng.uniform(lo, hi), 2) for _ in range(n)]
    b = [round(rng.uniform(lo, hi), 2) for _ in range(n)]

    dot = 0.0
    for i in range(0, n, 2):
        a0_bf = to_bf16(a[i])
        a1_bf = to_bf16(a[i + 1])
        b0_bf = to_bf16(b[i])
        b1_bf = to_bf16(b[i + 1])
        dot += to_bf16(a0_bf * b0_bf) + to_bf16(a1_bf * b1_bf)

    return a + b, {"result": [dot]}


run_datagen(generate_variant)
