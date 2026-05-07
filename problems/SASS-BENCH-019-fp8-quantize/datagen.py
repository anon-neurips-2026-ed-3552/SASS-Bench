"""Data generator for SASS-BENCH-019-fp8-quantize. Per [[ADR-0003]]."""
from __future__ import annotations

import bisect
import math
import random
import struct

from sass_bench.datagen_utils import run_datagen


def _build_e4m3_table() -> list[float]:
    """Build sorted list of all positive FP8 E4M3FN representable values."""
    vals = [0.0]
    for m in range(1, 8):
        vals.append(m * 2**-9)
    for e in range(1, 15):
        for m in range(8):
            vals.append((8 + m) * 2 ** (e - 10))
    for m in range(7):
        vals.append((8 + m) * 2**5)
    return sorted(vals)


_E4M3_TABLE = _build_e4m3_table()


def _fp8_e4m3_roundtrip(val: float) -> float:
    """Simulate float32 → FP8 E4M3FN → float32 with SATFINITE + RNE."""
    if math.isnan(val):
        return 448.0
    sign = -1.0 if val < 0 else 1.0
    a = abs(val)
    if a > 448.0:
        a = 448.0
    if a == 0.0:
        return 0.0

    idx = bisect.bisect_left(_E4M3_TABLE, a)
    if idx == 0:
        return sign * _E4M3_TABLE[0]
    if idx >= len(_E4M3_TABLE):
        return sign * _E4M3_TABLE[-1]

    lo = _E4M3_TABLE[idx - 1]
    hi = _E4M3_TABLE[idx]
    if a == hi:
        return sign * hi

    d_lo = a - lo
    d_hi = hi - a
    if d_lo < d_hi:
        return sign * lo
    elif d_hi < d_lo:
        return sign * hi
    else:
        lo_idx = idx - 1
        if lo_idx % 2 == 0:
            return sign * lo
        else:
            return sign * hi


def _f32(x: float) -> float:
    """Round to IEEE 754 float32."""
    return struct.unpack("<f", struct.pack("<f", x))[0]


def generate_variant(conf, var):
    datagen = conf.get("datagen", {})
    seed = datagen.get("seed", 42)
    n = datagen.get("n", 64)

    lo = var.get("min", 0.0)
    hi = var.get("max", 500.0)

    rng = random.Random(seed)
    data = [round(rng.uniform(lo, hi), 2) for _ in range(n)]

    threads = 32
    elems_per_thread = n // threads
    thread_acc = [0.0] * threads
    dequant_vals = [_fp8_e4m3_roundtrip(data[i]) for i in range(n)]

    for t in range(threads):
        acc = 0.0
        for j in range(elems_per_thread):
            idx = t * elems_per_thread + j
            acc = _f32(acc + _f32(dequant_vals[idx]))
        thread_acc[t] = acc

    for delta in [16, 8, 4, 2, 1]:
        new_acc = [0.0] * threads
        for t in range(threads):
            partner = t ^ delta
            new_acc[t] = _f32(thread_acc[t] + thread_acc[partner])
        thread_acc = new_acc

    expected = thread_acc[0]

    return data, {"result": [expected]}


run_datagen(generate_variant)
