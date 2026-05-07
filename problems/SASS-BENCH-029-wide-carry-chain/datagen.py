"""Data generator for SASS-BENCH-029-wide-carry-chain. Per [[ADR-0003]]."""
from __future__ import annotations

from sass_bench.datagen_utils import run_datagen

LANES = 32
WORDS_PER_LANE = 4
NWORDS = LANES * WORDS_PER_LANE


def rotl32(x: int, shift: int) -> int:
    return ((x << shift) | (x >> (32 - shift))) & 0xFFFFFFFF


def add_u64_pair(a_lo: int, a_hi: int, b_lo: int, b_hi: int) -> tuple[int, int]:
    lo = (a_lo + b_lo) & 0xFFFFFFFF
    carry = 1 if lo < a_lo else 0
    hi = (a_hi + b_hi + carry) & 0xFFFFFFFF
    return lo, hi


def build_variant(name: str) -> list[int]:
    words: list[int] = []
    for lane in range(LANES):
        if name == "carry_dense":
            a_lo = (0xFFFFF000 + lane * 0x101) & 0xFFFFFFFF
            a_hi = (0x10000000 + lane * 0x01010101) & 0xFFFFFFFF
            b_lo = (0x00002000 + lane * 0x211) & 0xFFFFFFFF
            b_hi = (0x20000000 + lane * 0x00110011) & 0xFFFFFFFF
        elif name == "staggered_carries":
            a_lo = (0xFFFFFF00 - lane * 0x31) & 0xFFFFFFFF
            a_hi = (0x0F0F0F0F + lane * 0x01020304) & 0xFFFFFFFF
            b_lo = (0x00000180 + lane * 0x29) & 0xFFFFFFFF
            b_hi = (0x00FF00FF ^ (lane * 0x00010001)) & 0xFFFFFFFF
        elif name == "mixed_words":
            a_lo = ((lane * 0x13579B) ^ 0x89ABCDEF) & 0xFFFFFFFF
            a_hi = ((lane * 0x2468AD) + 0x76543210) & 0xFFFFFFFF
            b_lo = ((lane * 0x10203) + 0xF0F0F0F0) & 0xFFFFFFFF
            b_hi = ((lane * 0x550055) ^ 0x0F0FF00F) & 0xFFFFFFFF
        else:
            raise ValueError(f"unknown variant: {name}")
        words.extend([a_lo, a_hi, b_lo, b_hi])
    return words


def expected_output(words: list[int]) -> list[int]:
    out: list[int] = [0] * (LANES * 2)
    for lane in range(LANES):
        base = lane * WORDS_PER_LANE
        a_lo, a_hi, b_lo, b_hi = words[base : base + 4]
        sum0_lo, sum0_hi = add_u64_pair(a_lo, a_hi, b_lo, b_hi)
        shift0 = (lane & 7) + 1
        shift1 = ((lane >> 1) & 7) + 1
        mix_lo = rotl32(a_hi ^ ((0x9E3779B9 + lane * 0x11111111) & 0xFFFFFFFF), shift0)
        mix_hi = rotl32((b_lo + (0x01020408 * ((lane & 3) + 1))) & 0xFFFFFFFF, shift1)
        sum1_lo, sum1_hi = add_u64_pair(sum0_lo, sum0_hi, mix_lo, mix_hi)
        out[lane * 2 + 0] = sum1_lo
        out[lane * 2 + 1] = sum1_hi
    return out


def generate_variant(conf, var):
    name = var["name"]
    words = build_variant(name)
    out = expected_output(words)
    return words, {"output": out}


run_datagen(generate_variant)
