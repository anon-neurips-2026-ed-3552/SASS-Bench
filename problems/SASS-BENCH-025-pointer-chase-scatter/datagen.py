"""Data generator for SASS-BENCH-025-pointer-chase-scatter. Per [[ADR-0003]]."""
from __future__ import annotations

from sass_bench.datagen_utils import run_datagen

N_NEXT = 64
N_PAYLOAD = 64
N_SCATTER = 64
N_QUERIES = 32


def build_variant(name: str) -> tuple[list[int], list[int], list[int], list[int]]:
    next_idx = [0] * N_NEXT
    payload = [0] * N_PAYLOAD
    scatter_map = [63] * N_SCATTER
    queries = [0] * N_QUERIES

    if name == "permuted_chain":
        for i in range(N_NEXT):
            next_idx[i] = (i * 9 + 7) % N_NEXT
            payload[i] = 40 + i * 5
        for lane in range(N_QUERIES):
            query = (lane * 5 + 3) % N_NEXT
            queries[lane] = query
            hop1 = next_idx[query]
            scatter_map[hop1] = (lane * 11 + 5) % N_QUERIES
    elif name == "clustered_chain":
        for i in range(N_NEXT):
            base = (i // 8) * 8
            next_idx[i] = base + ((i * 3 + 1) & 7)
            payload[i] = 200 - i * 3
        for lane in range(N_QUERIES):
            query = ((lane // 4) * 8) + ((lane * 3 + 2) & 7)
            queries[lane] = query
            hop1 = next_idx[query]
            scatter_map[hop1] = lane
    elif name == "signed_payloads":
        for i in range(N_NEXT):
            next_idx[i] = (i * 13 + 11) % N_NEXT
            payload[i] = (90 - i * 4) if (i & 1) == 0 else (-75 + i * 3)
        for lane in range(N_QUERIES):
            query = (lane * 7 + 1) % N_NEXT
            queries[lane] = query
            hop1 = next_idx[query]
            scatter_map[hop1] = (31 - lane)
    else:
        raise ValueError(f"unknown variant: {name}")

    return next_idx, payload, scatter_map, queries


def expected_output(
    next_idx: list[int], payload: list[int], scatter_map: list[int], queries: list[int]
) -> list[int]:
    out = [0] * N_QUERIES
    for lane, query in enumerate(queries):
        hop1 = next_idx[query]
        hop2 = next_idx[hop1]
        val = payload[hop2]
        dst = scatter_map[hop1]
        out[dst] = val + hop1 * 7 - hop2 * 3 + lane
    return out


def generate_variant(conf, var):
    name = var["name"]
    next_idx, payload, scatter_map, queries = build_variant(name)
    out = expected_output(next_idx, payload, scatter_map, queries)
    input_data = next_idx + payload + scatter_map + queries
    return input_data, {"output": out}


run_datagen(generate_variant)
