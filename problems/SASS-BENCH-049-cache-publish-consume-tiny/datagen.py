"""Data generator for SASS-BENCH-049-cache-publish-consume-tiny. Per [[ADR-0003]]."""
from __future__ import annotations

from sass_bench.datagen_utils import run_datagen

LANES = 32
DIM = 4
LOGICAL_PAGES = 8
PAGE_SIZE = 4
N = LANES + LANES + LOGICAL_PAGES + LANES * DIM + LANES * DIM


def build_variant(name: str) -> list[int]:
    if name == "permuted":
        page_table = [3, 6, 1, 7, 0, 5, 2, 4]
        produce = [((i * 5) + 3) % LANES for i in range(LANES)]
        consume = [produce[(i * 7) % LANES] for i in range(LANES)]
    elif name == "page_reuse":
        page_table = [5, 2, 7, 1, 6, 0, 4, 3]
        produce = [((i % 8) * 4) + ((i // 8) % 4) for i in range(LANES)]
        consume = [produce[(i + (i // 4)) % LANES] for i in range(LANES)]
    elif name == "signed_mix":
        page_table = [4, 1, 7, 0, 6, 3, 5, 2]
        produce = [((i * 7) + 1) % LANES for i in range(LANES)]
        consume = [produce[((i * 3) ^ 5) % LANES] for i in range(LANES)]
    else:
        raise ValueError(name)

    k_in: list[int] = []
    v_in: list[int] = []
    for lane in range(LANES):
        for d in range(DIM):
            if name == "permuted":
                kval = (lane - 10) * (d + 2) + (lane % 5) * 3
                vval = (lane * 2) - d * 6 + ((lane >> 1) % 4)
            elif name == "page_reuse":
                kval = ((lane % 11) - 5) * (d + 1) + (lane // 4) * 3
                vval = ((lane % 7) - 3) * (d + 2) - (lane % 3) * 4
            else:
                kval = ((lane % 9) - 4) * (d + 3) - ((lane * 3) % 5)
                vval = ((lane % 13) - 6) * (d + 1) + ((lane >> 2) % 3) * 5
            k_in.append(int(kval))
            v_in.append(int(vval))

    return produce + consume + page_table + k_in + v_in


def expected_output(buf: list[int]) -> list[int]:
    produce = buf[:LANES]
    consume = buf[LANES : 2 * LANES]
    page_table = buf[2 * LANES : 2 * LANES + LOGICAL_PAGES]
    k_in = buf[2 * LANES + LOGICAL_PAGES : 2 * LANES + LOGICAL_PAGES + LANES * DIM]
    v_in = buf[2 * LANES + LOGICAL_PAGES + LANES * DIM :]
    stride = DIM * 2
    cache = [-9999] * (LOGICAL_PAGES * PAGE_SIZE * stride)
    for tid in range(LANES):
        token = produce[tid]
        logical_page = token // PAGE_SIZE
        slot = token % PAGE_SIZE
        phys = page_table[logical_page]
        base = (phys * PAGE_SIZE + slot) * stride
        lane_base = tid * DIM
        for d in range(DIM):
            cache[base + d] = k_in[lane_base + d] + (logical_page << d) - (slot * (d + 1))
            cache[base + DIM + d] = v_in[lane_base + d] - (phys * (d + 2)) + ((tid & 3) << d)
    out: list[int] = []
    for tid in range(LANES):
        token = consume[tid]
        logical_page = token // PAGE_SIZE
        slot = token % PAGE_SIZE
        phys = page_table[logical_page]
        base = (phys * PAGE_SIZE + slot) * stride
        k0 = cache[base + 0]
        k1 = cache[base + 1]
        v2 = cache[base + 6]
        v3 = cache[base + 7]
        out.append(k0 + 2 * k1 - v2 + 3 * v3 + logical_page - phys)
    return out


def generate_variant(conf, var):
    name = var["name"]
    buf = build_variant(name)
    out = expected_output(buf)
    return buf, {"output": out}


run_datagen(generate_variant)
