"""Data generator for SASS-BENCH-048-splitk-workspace-finalize-tiny. Per [[ADR-0003]]."""
from __future__ import annotations

from sass_bench.datagen_utils import run_datagen

ELEMS = 32
GROUP = 8
GROUPS = ELEMS // GROUP
SLICES = 2
TERMS = 2
N = SLICES * TERMS * ELEMS * 2 + GROUPS + GROUPS


def build_variant(name: str) -> list[float]:
    lhs: list[float] = []
    rhs: list[float] = []
    for s in range(SLICES):
        for term in range(TERMS):
            for i in range(ELEMS):
                if name == "balanced":
                    a = ((i % 9) - 4) * 0.45 + s * 0.35 + term * 0.22
                    b = 0.8 + ((i * 3 + s + term) % 7) * 0.17
                elif name == "skewed":
                    a = ((i % 11) - 5) * (0.72 + s * 0.18) + term * 0.4
                    b = 0.55 + ((i + term * 5) % 8) * 0.26
                elif name == "signed_mix":
                    a = ((i % 13) - 6) * 0.58 + ((s * 2 + term) % 3) * 0.31
                    b = -0.9 + ((i * 5 + s + term) % 9) * 0.29
                else:
                    raise ValueError(f"unknown variant: {name}")
                lhs.append(float(a))
                rhs.append(float(b))

    inv_scales: list[float] = []
    zero_points: list[float] = []
    for g in range(GROUPS):
        if name == "balanced":
            inv_scales.append(float(0.95 + g * 0.21))
            zero_points.append(float(7.0 + (g % 2)))
        elif name == "skewed":
            inv_scales.append(float(1.2 + (g % 3) * 0.34))
            zero_points.append(float(6.0 + ((g * 3) % 5)))
        else:
            inv_scales.append(float(1.05 + ((g * 5) % 7) * 0.19))
            zero_points.append(float(5.0 + (g % 4) * 1.5))

    return lhs + rhs + inv_scales + zero_points


def expected_output(buf: list[float]) -> list[int]:
    lhs = buf[: SLICES * TERMS * ELEMS]
    rhs = buf[SLICES * TERMS * ELEMS : 2 * SLICES * TERMS * ELEMS]
    inv_scales = buf[2 * SLICES * TERMS * ELEMS : 2 * SLICES * TERMS * ELEMS + GROUPS]
    zero_points = buf[2 * SLICES * TERMS * ELEMS + GROUPS :]

    workspace: list[float] = [0.0] * (SLICES * ELEMS)
    for s in range(SLICES):
        for i in range(ELEMS):
            base = s * TERMS * ELEMS + i
            acc = lhs[base] * rhs[base]
            acc = lhs[base + ELEMS] * rhs[base + ELEMS] + acc
            workspace[s * ELEMS + i] = acc

    out: list[int] = []
    for g in range(GROUPS):
        word = 0
        for j in range(GROUP):
            idx = g * GROUP + j
            total = workspace[idx] + workspace[ELEMS + idx]
            q = int(round(total * inv_scales[g] + zero_points[g]))
            q = max(0, min(15, q))
            word |= (q & 0xF) << (j * 4)
        out.append(word)
    return out


def generate_variant(conf, var):
    name = var["name"]
    buf = build_variant(name)
    out = expected_output(buf)
    return buf, {"output": out}


run_datagen(generate_variant)
