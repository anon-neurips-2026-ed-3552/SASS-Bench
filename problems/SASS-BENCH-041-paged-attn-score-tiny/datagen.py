"""Data generator for SASS-BENCH-041-paged-attn-score-tiny. Per [[ADR-0003]]."""
from __future__ import annotations

import math

from sass_bench.datagen_utils import run_datagen

LANES = 32
DIM = 4
LOGICAL_PAGES = 8
PHYSICAL_PAGES = 8
PAGE_SIZE = 4
KV_STRIDE = DIM
N = LANES * DIM + LANES + LOGICAL_PAGES + PHYSICAL_PAGES * PAGE_SIZE * KV_STRIDE
SCALE = 0.25
LOG2E = 1.4426950408889634


def query_value(name: str, lane: int, dim: int) -> float:
    if name == "permuted_scores":
        return ((lane % 7) - 3) * 0.35 + dim * 0.22
    if name == "page_reuse":
        return 0.15 + ((lane * 3 + dim * 5) % 11) * 0.19
    if name == "signed_mix":
        return ((lane % 9) - 4) * 0.28 + ((dim ^ lane) & 3) * 0.17
    raise ValueError(f"unknown variant: {name}")


def token_pattern(name: str) -> list[int]:
    if name == "permuted_scores":
        return [((i * 5) + (i >> 2)) % (LOGICAL_PAGES * PAGE_SIZE) for i in range(LANES)]
    if name == "page_reuse":
        return [((i % 4) * 4 + ((i // 4) % 4)) for i in range(LANES)]
    if name == "signed_mix":
        return [((i * 3) ^ (i >> 1)) % (LOGICAL_PAGES * PAGE_SIZE) for i in range(LANES)]
    raise ValueError(f"unknown variant: {name}")


def page_table(name: str) -> list[int]:
    if name == "permuted_scores":
        return [4, 1, 6, 0, 7, 3, 5, 2]
    if name == "page_reuse":
        return [5, 2, 7, 1, 6, 0, 4, 3]
    if name == "signed_mix":
        return [3, 7, 0, 5, 1, 6, 2, 4]
    raise ValueError(f"unknown variant: {name}")


def kv_value(name: str, phys: int, slot: int, dim: int) -> float:
    if name == "permuted_scores":
        return -0.6 + phys * 0.19 + slot * 0.11 + dim * 0.07
    if name == "page_reuse":
        return 0.25 + ((phys * 5 + slot * 3 + dim * 7) % 17) * 0.09
    if name == "signed_mix":
        return ((phys ^ slot) - 2) * 0.23 + (dim - 1.5) * 0.31
    raise ValueError(f"unknown variant: {name}")


def build_variant(name: str) -> list[float]:
    query: list[float] = []
    for lane in range(LANES):
        for dim in range(DIM):
            query.append(float(query_value(name, lane, dim)))
    tokens = [float(v) for v in token_pattern(name)]
    table = [float(v) for v in page_table(name)]
    cache: list[float] = []
    for phys in range(PHYSICAL_PAGES):
        for slot in range(PAGE_SIZE):
            for dim in range(KV_STRIDE):
                cache.append(float(kv_value(name, phys, slot, dim)))
    return query + tokens + table + cache


def expected_output(buf: list[float]) -> list[int]:
    query = buf[: LANES * DIM]
    token_base = LANES * DIM
    tokens = [int(v) for v in buf[token_base : token_base + LANES]]
    table_base = token_base + LANES
    table = [int(v) for v in buf[table_base : table_base + LOGICAL_PAGES]]
    cache = buf[table_base + LOGICAL_PAGES :]
    out: list[int] = []
    for lane in range(LANES):
        token = tokens[lane]
        logical_page = token // PAGE_SIZE
        slot = token % PAGE_SIZE
        phys = table[logical_page]
        base = (phys * PAGE_SIZE + slot) * KV_STRIDE
        score = 0.0
        for dim in range(DIM):
            score += query[lane * DIM + dim] * cache[base + dim]
        score *= SCALE
        shifted = score - 1.0
        exp_score = 2.0 ** (shifted * LOG2E)
        out.append(int(round(exp_score * 1024.0)))
    return out


def generate_variant(conf, var):
    name = var["name"]
    buf = build_variant(name)
    out = expected_output(buf)
    return buf, {"output": out}


run_datagen(generate_variant)
