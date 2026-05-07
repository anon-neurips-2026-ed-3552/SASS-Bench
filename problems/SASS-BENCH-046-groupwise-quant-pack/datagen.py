"""Data generator for SASS-BENCH-046-groupwise-quant-pack. Per [[ADR-0003]]."""
from __future__ import annotations

from sass_bench.datagen_utils import run_datagen

ELEMS = 32
GROUP = 8
GROUPS = ELEMS // GROUP
N = ELEMS


def build_variant(name: str) -> list[float]:
    acc: list[float] = []
    for i in range(ELEMS):
        if name == "smooth":
            a = -3.2 + i * (8.6 / 31.0)
        elif name == "clipped":
            a = ((i % 13) - 6) * 1.35 + (i // 8) * 0.65
        elif name == "signed_mix":
            a = ((i % 9) - 4) * 0.95 + ((i * 5) % 7) * 0.37 - 1.4
        else:
            raise ValueError(f"unknown variant: {name}")
        acc.append(float(a))
    return acc


def clamp_u4(x: int) -> int:
    return max(0, min(15, x))


def expected_output(buf: list[float]) -> list[int]:
    acc = buf[:ELEMS]
    out: list[int] = []
    for g in range(GROUPS):
        group_vals = [acc[g * GROUP + j] for j in range(GROUP)]
        mn = min(group_vals)
        mx = max(group_vals)
        inv_scale = 15.0 / (mx - mn + 1.0e-4)
        zero = -mn * inv_scale
        word = 0
        for j in range(GROUP):
            idx = g * GROUP + j
            q = clamp_u4(int(round(acc[idx] * inv_scale + zero)))
            word |= (q & 0xF) << (j * 4)
        out.append(word)
    return out


def generate_variant(conf, var):
    name = var["name"]
    buf = build_variant(name)
    out = expected_output(buf)
    return buf, {"output": out}


run_datagen(generate_variant)
