"""Data generator for SASS-BENCH-044-paged-kv-decode-step. Per [[ADR-0003]]."""
from __future__ import annotations

from sass_bench.datagen_utils import run_datagen

LANES = 32
DIM = 4
LOGICAL_PAGES = 8
PHYSICAL_PAGES = 8
PAGE_SIZE = 4
STRIDE = DIM
N = DIM + LANES + LANES + LOGICAL_PAGES + PHYSICAL_PAGES * PAGE_SIZE * STRIDE * 2
SCALE = 0.25
LOG2E = 1.4426950408889634


def query_value(name: str, dim: int) -> float:
    if name == "permuted":
        return -0.42 + dim * 0.29
    if name == "reused_pages":
        return 0.08 + dim * 0.25
    if name == "signed_mix":
        return -0.31 + ((dim * 3) % 5) * 0.35
    raise ValueError(name)


def token_pattern(name: str, phase: int) -> list[int]:
    if name == "permuted":
        base = 5 if phase == 0 else 11
        return [((i * base) + (i >> (phase + 1))) % (LOGICAL_PAGES * PAGE_SIZE) for i in range(LANES)]
    if name == "reused_pages":
        if phase == 0:
            return [((i % 4) * 4 + ((i // 4) & 3)) for i in range(LANES)]
        return [(((i + 2) % 4) * 4 + ((i // 4) & 3)) for i in range(LANES)]
    if name == "signed_mix":
        salt = 0x5 if phase == 0 else 0xB
        return [((i * (3 + phase)) ^ (i >> 1) ^ salt) % (LOGICAL_PAGES * PAGE_SIZE) for i in range(LANES)]
    raise ValueError(name)


def page_table(name: str) -> list[int]:
    if name == "permuted":
        return [4, 1, 6, 0, 7, 3, 5, 2]
    if name == "reused_pages":
        return [5, 2, 7, 1, 6, 0, 4, 3]
    if name == "signed_mix":
        return [3, 7, 0, 5, 1, 6, 2, 4]
    raise ValueError(name)


def key_value(name: str, phys: int, slot: int, dim: int) -> float:
    if name == "permuted":
        return -0.48 + phys * 0.17 + slot * 0.12 + dim * 0.08
    if name == "reused_pages":
        return 0.15 + ((phys * 7 + slot * 5 + dim * 3) % 19) * 0.075
    if name == "signed_mix":
        return ((phys ^ slot) - 2) * 0.22 + (dim - 1.5) * 0.31
    raise ValueError(name)


def value_value(name: str, phys: int, slot: int, dim: int) -> float:
    if name == "permuted":
        return -0.24 + phys * 0.11 + slot * 0.19 + dim * 0.16
    if name == "reused_pages":
        return 0.20 + ((phys * 3 + slot * 7 + dim * 5) % 17) * 0.085
    if name == "signed_mix":
        return ((phys + slot) - 3) * 0.17 + (dim - 1.5) * 0.27
    raise ValueError(name)


def build_variant(name: str) -> list[float]:
    query = [float(query_value(name, d)) for d in range(DIM)]
    tokens0 = [float(v) for v in token_pattern(name, 0)]
    tokens1 = [float(v) for v in token_pattern(name, 1)]
    table = [float(v) for v in page_table(name)]
    keys: list[float] = []
    vals: list[float] = []
    for phys in range(PHYSICAL_PAGES):
        for slot in range(PAGE_SIZE):
            for dim in range(DIM):
                keys.append(float(key_value(name, phys, slot, dim)))
            for dim in range(DIM):
                vals.append(float(value_value(name, phys, slot, dim)))
    return query + tokens0 + tokens1 + table + keys + vals


def expected_output(buf: list[float]) -> list[int]:
    query = buf[:DIM]
    token_base0 = DIM
    tokens0 = [int(v) for v in buf[token_base0 : token_base0 + LANES]]
    token_base1 = token_base0 + LANES
    tokens1 = [int(v) for v in buf[token_base1 : token_base1 + LANES]]
    table_base = token_base1 + LANES
    table = [int(v) for v in buf[table_base : table_base + LOGICAL_PAGES]]
    key_base = table_base + LOGICAL_PAGES
    keys = buf[key_base : key_base + PHYSICAL_PAGES * PAGE_SIZE * STRIDE]
    vals = buf[key_base + PHYSICAL_PAGES * PAGE_SIZE * STRIDE :]

    running_max = float("-inf")
    running_denom = 0.0
    running_ctx = [0.0] * DIM

    for tokens in (tokens0, tokens1):
        scores: list[float] = []
        bases: list[int] = []
        for lane in range(LANES):
            token = tokens[lane]
            logical_page = token // PAGE_SIZE
            slot = token % PAGE_SIZE
            phys = table[logical_page]
            base = (phys * PAGE_SIZE + slot) * STRIDE
            bases.append(base)
            score = sum(query[d] * keys[base + d] for d in range(DIM)) * SCALE
            scores.append(score)

        phase_max = max(scores)
        new_max = max(running_max, phase_max)
        carry = 0.0 if running_denom == 0.0 else 2.0 ** ((running_max - new_max) * LOG2E)
        phase_sum = 0.0
        phase_ctx = [0.0] * DIM
        for lane in range(LANES):
            weight = 2.0 ** ((scores[lane] - new_max) * LOG2E)
            phase_sum += weight
            for d in range(DIM):
                phase_ctx[d] += weight * vals[bases[lane] + d]
        running_denom = running_denom * carry + phase_sum
        for d in range(DIM):
            running_ctx[d] = running_ctx[d] * carry + phase_ctx[d]
        running_max = new_max

    return [int(round((running_ctx[d] / running_denom) * 1024.0)) for d in range(DIM)]


def generate_variant(conf, var):
    name = var["name"]
    buf = build_variant(name)
    out = expected_output(buf)
    return buf, {"output": out}


run_datagen(generate_variant)
