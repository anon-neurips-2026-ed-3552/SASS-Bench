"""Data generator for SASS-BENCH-027-publish-poll-alias. Per [[ADR-0003]]."""
from __future__ import annotations

from sass_bench.datagen_utils import run_datagen

PER_CTA = 32
N_DATA = 64


def build_variant(name: str) -> tuple[list[int], list[int]]:
    data: list[int] = []
    alias_map: list[int] = []

    for i in range(N_DATA):
        if name == "permuted":
            data.append(30 + i * 9)
        elif name == "signed_mix":
            data.append((120 - i * 5) if (i & 1) == 0 else (-90 + i * 7))
        elif name == "clustered_alias":
            data.append(50 + ((i * 13) % 97) - (i // 8) * 6)
        else:
            raise ValueError(f"unknown variant: {name}")

    for tid in range(PER_CTA):
        if name == "permuted":
            alias_map.append((tid * 9 + 5) % PER_CTA)
        elif name == "signed_mix":
            alias_map.append(31 - tid)
        elif name == "clustered_alias":
            alias_map.append(((tid // 4) * 4) + ((tid * 3 + 1) & 3))
    return data, alias_map


def expected_output(data: list[int], alias_map: list[int]) -> list[int]:
    out = [0] * PER_CTA
    for tid in range(PER_CTA):
        published = data[PER_CTA + tid] * 2 - tid * 3 + 11
        mixed = published + data[tid] * 5 - tid * 7
        out[alias_map[tid]] = mixed
    return out


def generate_variant(conf, var):
    name = var["name"]
    data, alias_map = build_variant(name)
    out = expected_output(data, alias_map)
    return data + alias_map, {"output": out}


run_datagen(generate_variant)
