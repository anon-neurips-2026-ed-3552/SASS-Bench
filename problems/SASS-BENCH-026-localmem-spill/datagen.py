"""Data generator for SASS-BENCH-026-localmem-spill. Per [[ADR-0003]]."""
from __future__ import annotations

from sass_bench.datagen_utils import run_datagen

N = 32


def build_variant(name: str) -> list[int]:
    data: list[int] = []
    for lane in range(N):
        if name == "ascending":
            data.append(17 + lane * 9)
        elif name == "xor_mix":
            data.append((lane * 37) ^ 0x55)
        elif name == "signed_offsets":
            data.append((90 - lane * 11) if (lane & 1) == 0 else (-70 + lane * 13))
        else:
            raise ValueError(f"unknown variant: {name}")
    return data


def expected_output(data: list[int]) -> list[int]:
    out: list[int] = []
    for lane, x in enumerate(data):
        scratch = [x + i * 13 - lane * 5 for i in range(40)]
        idx0 = (x ^ lane) & 31
        idx1 = (idx0 + 7) & 31
        idx2 = (idx0 + 19) & 31
        a = scratch[idx0]
        b = scratch[idx1]
        scratch[32 + (lane & 7)] = a - b + lane
        c = scratch[idx2]
        d = scratch[32 + (lane & 7)]
        out.append(a + c - d + ((lane & 3) << 4))
    return out


def generate_variant(conf, var):
    name = var["name"]
    data = build_variant(name)
    out = expected_output(data)
    return data, {"output": out}


run_datagen(generate_variant)
