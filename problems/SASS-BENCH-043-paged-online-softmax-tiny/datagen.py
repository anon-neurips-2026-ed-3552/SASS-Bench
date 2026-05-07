"""Data generator for SASS-BENCH-043-paged-online-softmax-tiny. Per [[ADR-0003]]."""
from __future__ import annotations

from sass_bench.datagen_utils import run_datagen

LANES = 32
DIM = 4
LOGICAL_PAGES = 8
PHYSICAL_PAGES = 8
PAGE_SIZE = 4
KV_STRIDE = DIM
N = DIM + LANES + LOGICAL_PAGES + PHYSICAL_PAGES * PAGE_SIZE * KV_STRIDE
SCALE = 0.25
LOG2E = 1.4426950408889634


def query_value(name: str, dim: int) -> float:
    if name == "permuted":
        return -0.45 + dim * 0.38
    if name == "reused_pages":
        return 0.15 + dim * 0.29
    if name == "signed_mix":
        return -0.25 + ((dim * 3) % 5) * 0.31
    raise ValueError(f"unknown variant: {name}")


def token_pattern(name: str) -> list[int]:
    if name == "permuted":
        return [((i * 5) + (i >> 2)) % (LOGICAL_PAGES * PAGE_SIZE) for i in range(LANES)]
    if name == "reused_pages":
        return [((i % 4) * 4 + ((i // 4) & 3)) for i in range(LANES)]
    if name == "signed_mix":
        return [((i * 3) ^ (i >> 1) ^ 0x5) % (LOGICAL_PAGES * PAGE_SIZE) for i in range(LANES)]
    raise ValueError(f"unknown variant: {name}")


def page_table(name: str) -> list[int]:
    if name == "permuted":
        return [4, 1, 6, 0, 7, 3, 5, 2]
    if name == "reused_pages":
        return [5, 2, 7, 1, 6, 0, 4, 3]
    if name == "signed_mix":
        return [3, 7, 0, 5, 1, 6, 2, 4]
    raise ValueError(f"unknown variant: {name}")


def kv_value(name: str, phys: int, slot: int, dim: int) -> float:
    if name == "permuted":
        return -0.55 + phys * 0.18 + slot * 0.13 + dim * 0.09
    if name == "reused_pages":
        return 0.20 + ((phys * 7 + slot * 5 + dim * 3) % 19) * 0.07
    if name == "signed_mix":
        return ((phys ^ slot) - 2) * 0.26 + (dim - 1.5) * 0.34
    raise ValueError(f"unknown variant: {name}")


def build_variant(name: str) -> list[float]:
    query = [float(query_value(name, d)) for d in range(DIM)]
    tokens = [float(v) for v in token_pattern(name)]
    table = [float(v) for v in page_table(name)]
    cache: list[float] = []
    for phys in range(PHYSICAL_PAGES):
        for slot in range(PAGE_SIZE):
            for dim in range(KV_STRIDE):
                cache.append(float(kv_value(name, phys, slot, dim)))
    return query + tokens + table + cache


def expected_output(buf: list[float]) -> list[int]:
    query = buf[:DIM]
    token_base = DIM
    tokens = [int(v) for v in buf[token_base : token_base + LANES]]
    table_base = token_base + LANES
    table = [int(v) for v in buf[table_base : table_base + LOGICAL_PAGES]]
    cache = buf[table_base + LOGICAL_PAGES :]

    scores: list[float] = []
    for lane in range(LANES):
        token = tokens[lane]
        logical_page = token // PAGE_SIZE
        slot = token % PAGE_SIZE
        phys = table[logical_page]
        base = (phys * PAGE_SIZE + slot) * KV_STRIDE
        score = 0.0
        for dim in range(DIM):
            score += query[dim] * cache[base + dim]
        scores.append(score * SCALE)

    max_score = max(scores)
    exps = [2.0 ** ((s - max_score) * LOG2E) for s in scores]
    denom = sum(exps)
    return [int(round((v / denom) * 4096.0)) for v in exps]


def generate_variant(conf, var):
    name = var["name"]
    buf = build_variant(name)
    out = expected_output(buf)
    return buf, {"output": out}


run_datagen(generate_variant)
