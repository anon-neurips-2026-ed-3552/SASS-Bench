"""Data generator for SASS-BENCH-028-bitfield-pipeline. Per [[ADR-0003]]."""
from __future__ import annotations

from sass_bench.datagen_utils import run_datagen

N = 32


def pack_word(a: int, b: int, c: int, d: int) -> int:
    return (a & 0x3F) | ((b & 0x3F) << 6) | ((c & 0xFF) << 12) | ((d & 0xFF) << 20)


def build_variant(name: str) -> list[int]:
    words: list[int] = []
    for lane in range(N):
        if name == "structured":
            a = (lane * 5 + 7) & 0x3F
            b = ((lane % 11) - 5) & 0x3F
            c = (40 + lane * 9) & 0xFF
            d = (90 - lane * 6) & 0xFF
        elif name == "signed_edges":
            a = (lane * 3 + 1) & 0x3F
            b = (-16 + lane) & 0x3F
            c = (200 - lane * 7) & 0xFF
            d = (-120 + lane * 5) & 0xFF
        elif name == "xor_dense":
            a = ((lane * 17) ^ 0x15) & 0x3F
            b = (((lane * 9) ^ 0x1B) - 24) & 0x3F
            c = ((lane * 29) ^ 0xA5) & 0xFF
            d = (((lane * 13) ^ 0x5C) - 80) & 0xFF
        else:
            raise ValueError(f"unknown variant: {name}")
        words.append(pack_word(a, b, c, d))
    return words


def sign_extend(value: int, width: int) -> int:
    sign_bit = 1 << (width - 1)
    if value & sign_bit:
        return value - (1 << width)
    return value


def clamp_s8(x: int) -> int:
    return -128 if x < -128 else (127 if x > 127 else x)


def expected_output(words: list[int]) -> list[int]:
    out: list[int] = []
    for lane, word in enumerate(words):
        a = word & 0x3F
        b = sign_extend((word >> 6) & 0x3F, 6)
        c = (word >> 12) & 0xFF
        d = sign_extend((word >> 20) & 0xFF, 8)
        a2 = (a + lane) & 0x3F
        b2 = (b * 2 - 3) & 0x3F
        c2 = (c ^ ((a * 3 + lane) & 0xFF)) & 0xFF
        d2 = clamp_s8(d + b - lane)
        out.append(pack_word(a2, b2, c2, d2))
    return out


def generate_variant(conf, var):
    name = var["name"]
    words = build_variant(name)
    out = expected_output(words)
    return words, {"output": out}


run_datagen(generate_variant)
