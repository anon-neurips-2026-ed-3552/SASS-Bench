"""Data generator for SASS-BENCH-036-paged-kv-gather-tiny. Per [[ADR-0003]]."""
from __future__ import annotations

from sass_bench.datagen_utils import run_datagen

REQUESTS = 32
LOGICAL_PAGES = 8
PHYSICAL_PAGES = 8
PAGE_SIZE = 4
KV_STRIDE = 8
N = REQUESTS + LOGICAL_PAGES + PHYSICAL_PAGES * PAGE_SIZE * KV_STRIDE


def query_pattern(name: str) -> list[int]:
    if name == "permuted_queries":
        return [((i * 5) + (i // 4)) % (LOGICAL_PAGES * PAGE_SIZE) for i in range(REQUESTS)]
    if name == "page_reuse":
        return [((i % 4) * 4 + ((i // 4) % 4)) for i in range(REQUESTS)]
    if name == "staggered_pages":
        return [((i * 3) ^ (i >> 1)) % (LOGICAL_PAGES * PAGE_SIZE) for i in range(REQUESTS)]
    raise ValueError(f"unknown variant: {name}")


def page_table(name: str) -> list[int]:
    if name == "permuted_queries":
        return [3, 0, 6, 1, 7, 4, 2, 5]
    if name == "page_reuse":
        return [5, 2, 7, 1, 6, 0, 4, 3]
    if name == "staggered_pages":
        return [4, 7, 1, 6, 0, 3, 5, 2]
    raise ValueError(f"unknown variant: {name}")


def kv_value(name: str, phys: int, slot: int, chan: int) -> int:
    token = phys * PAGE_SIZE + slot
    if name == "permuted_queries":
        return 1000 + phys * 97 + slot * 19 + chan * 7
    if name == "page_reuse":
        return ((token * 29 + chan * 11) % 257) - 96
    if name == "staggered_pages":
        return 400 + ((phys ^ slot) * 53) + chan * 13 - slot * 17
    raise ValueError(f"unknown variant: {name}")


def build_variant(name: str) -> list[int]:
    queries = query_pattern(name)
    table = page_table(name)
    cache: list[int] = []
    for phys in range(PHYSICAL_PAGES):
        for slot in range(PAGE_SIZE):
            for chan in range(KV_STRIDE):
                cache.append(kv_value(name, phys, slot, chan))
    return queries + table + cache


def expected_output(buf: list[int]) -> list[int]:
    queries = buf[:REQUESTS]
    table = buf[REQUESTS : REQUESTS + LOGICAL_PAGES]
    cache = buf[REQUESTS + LOGICAL_PAGES :]
    out: list[int] = []
    for lane, token in enumerate(queries):
        logical_page = token // PAGE_SIZE
        slot = token % PAGE_SIZE
        phys = table[logical_page]
        base = (phys * PAGE_SIZE + slot) * KV_STRIDE
        k0 = cache[base + 0]
        k1 = cache[base + 1]
        v2 = cache[base + 6]
        v3 = cache[base + 7]
        sig = k0 + 2 * k1 - v2 + 3 * v3 + lane
        out.append(sig)
    return out


def generate_variant(conf, var):
    name = var["name"]
    buf = build_variant(name)
    out = expected_output(buf)
    return buf, {"output": out}


run_datagen(generate_variant)
