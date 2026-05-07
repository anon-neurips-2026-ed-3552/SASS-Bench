"""Data generator for SASS-BENCH-047-decode-cache-update-tiny. Per [[ADR-0003]]."""
from __future__ import annotations

from sass_bench.datagen_utils import run_datagen

LANES = 32
DIM = 4
LOGICAL_PAGES = 8
PHYSICAL_PAGES = 8
PAGE_SIZE = 4
STRIDE = DIM * 2
CACHE_SIZE = PHYSICAL_PAGES * PAGE_SIZE * STRIDE
N = LANES + LOGICAL_PAGES + LANES * DIM + LANES * DIM + CACHE_SIZE


def build_variant(name: str) -> list[int]:
    if name == "permuted":
        page_table = [3, 6, 1, 7, 0, 5, 2, 4]
        tokens = [(i * 5 + 3) % LANES for i in range(LANES)]
    elif name == "page_reuse":
        page_table = [5, 2, 7, 1, 6, 0, 4, 3]
        tokens = [((i % 8) * 4) + ((i // 8) % 4) for i in range(LANES)]
    elif name == "signed_mix":
        page_table = [4, 1, 7, 0, 6, 3, 5, 2]
        tokens = [((i * 7) + 1) % LANES for i in range(LANES)]
    else:
        raise ValueError(f"unknown variant: {name}")

    k_in: list[int] = []
    v_in: list[int] = []
    for lane in range(LANES):
        for d in range(DIM):
            if name == "permuted":
                kval = (lane - 12) * (d + 2) + (lane % 5) * 3
                vval = (lane * 3) - d * 7 + ((lane >> 1) % 4)
            elif name == "page_reuse":
                kval = ((lane % 11) - 5) * (d + 1) + (lane // 4) * 2
                vval = ((lane % 7) - 3) * (d + 2) - (lane % 3) * 5
            else:
                kval = ((lane % 9) - 4) * (d + 3) - ((lane * 3) % 5)
                vval = ((lane % 13) - 6) * (d + 1) + ((lane >> 2) % 3) * 4
            k_in.append(int(kval))
            v_in.append(int(vval))

    cache_init: list[int] = []
    for row in range(PHYSICAL_PAGES * PAGE_SIZE):
        for c in range(STRIDE):
            if name == "permuted":
                x = (row - 10) * (c + 1) + (row % 3) * 5
            elif name == "page_reuse":
                x = ((row % 9) - 4) * (c + 2) - (c % 3) * 7
            else:
                x = ((row % 7) - 3) * (c + 1) + ((row * 5) % 11) - c
            cache_init.append(int(x))

    return tokens + page_table + k_in + v_in + cache_init


def expected_output(buf: list[int]) -> list[int]:
    tokens = buf[:LANES]
    page_table = buf[LANES : LANES + LOGICAL_PAGES]
    k_in = buf[LANES + LOGICAL_PAGES : LANES + LOGICAL_PAGES + LANES * DIM]
    v_in = buf[LANES + LOGICAL_PAGES + LANES * DIM : LANES + LOGICAL_PAGES + 2 * LANES * DIM]
    cache = list(buf[LANES + LOGICAL_PAGES + 2 * LANES * DIM :])
    for lane in range(LANES):
        token = tokens[lane]
        logical_page = token // PAGE_SIZE
        slot = token % PAGE_SIZE
        phys = page_table[logical_page]
        base = (phys * PAGE_SIZE + slot) * STRIDE
        lane_base = lane * DIM
        for d in range(DIM):
            cache[base + d] = k_in[lane_base + d] + ((slot + 1) << d) - logical_page
            cache[base + DIM + d] = v_in[lane_base + d] - ((phys + 1) * (d + 1)) + (lane & 3)
    return cache


def generate_variant(conf, var):
    name = var["name"]
    buf = build_variant(name)
    out = expected_output(buf)
    return buf, {"output": out}


run_datagen(generate_variant)
