"""Data generator for SASS-BENCH-038-localmem-addressed-refill. Per [[ADR-0003]]."""
from __future__ import annotations

from sass_bench.datagen_utils import run_datagen

LANES = 32
SLOTS = 8
N = LANES * 2


def build_variant(name: str) -> list[int]:
    data: list[int] = []
    mix: list[int] = []
    for i in range(LANES):
        if name == "ascending":
            d = 100 + i * 13
            m = (i * 5 + 3) & 31
        elif name == "xor_mix":
            d = ((i ^ (i << 1)) * 37) - 210
            m = ((i * 9) ^ 0x15) & 31
        elif name == "signed_offsets":
            d = ((i % 9) - 4) * 53 + (i // 8) * 11
            m = ((i * 7) + (i >> 1) + 5) & 31
        else:
            raise ValueError(f"unknown variant: {name}")
        data.append(int(d))
        mix.append(int(m))
    return data + mix


def expected_output(buf: list[int]) -> list[int]:
    data = buf[:LANES]
    mix = buf[LANES:]
    out: list[int] = []
    for lane in range(LANES):
        slots = [data[lane] + s * ((lane & 3) + 5) - (mix[lane] & 7) for s in range(SLOTS)]
        idx0 = (mix[lane] ^ lane) & 7
        idx1 = ((mix[lane] >> 2) + (lane & 3) + 1) & 7
        a = slots[idx0]
        b = slots[idx1]
        out.append(a * 3 - b + lane)
    return out


def generate_variant(conf, var):
    name = var["name"]
    buf = build_variant(name)
    out = expected_output(buf)
    return buf, {"output": out}


run_datagen(generate_variant)
