"""Data generator for SASS-BENCH-020-nvfp4-dequant. Per [[ADR-0003]]."""
from __future__ import annotations

import random
import struct

from sass_bench.datagen_utils import run_datagen

# E2M1 decode table: nibble → float value
_E2M1_TABLE = [
    0.0, 0.5, 1.0, 1.5, 2.0, 3.0, 4.0, 6.0,
    -0.0, -0.5, -1.0, -1.5, -2.0, -3.0, -4.0, -6.0,
]


def _decode_e4m3(byte_val: int) -> float:
    """Decode FP8 E4M3FN byte to float."""
    s = (byte_val >> 7) & 1
    e = (byte_val >> 3) & 0xF
    m = byte_val & 7
    if e == 0 and m == 0:
        return 0.0
    if e == 0:
        val = m * 2**-9
    elif e == 15 and m == 7:
        return 0.0
    else:
        val = (8 + m) * 2.0 ** (e - 10)
    return -val if s else val


def _f32(x: float) -> float:
    """Round to IEEE 754 float32."""
    return struct.unpack("<f", struct.pack("<f", x))[0]


def generate_variant(conf, var):
    datagen = conf.get("datagen", {})
    seed = datagen.get("seed", 42)
    n = datagen.get("n", 128)

    lo = var.get("min", 0)
    hi = var.get("max", 15)

    rng = random.Random(seed)
    fp4_nibbles = [rng.randint(lo, hi) for _ in range(n)]

    block_count = n // 16
    scale_bytes = []
    for _ in range(block_count):
        e = rng.randint(5, 10)
        m = rng.randint(0, 7)
        scale_bytes.append((e << 3) | m)

    tensor_scale = 1.0

    packed_bytes = []
    for i in range(0, n, 2):
        lo_nib = fp4_nibbles[i] & 0x0F
        hi_nib = fp4_nibbles[i + 1] & 0x0F
        packed_bytes.append(lo_nib | (hi_nib << 4))

    threads = 32
    elems_per_thread = n // threads
    thread_acc = [0.0] * threads

    for t in range(threads):
        acc = 0.0
        for j in range(elems_per_thread):
            elem_idx = t * elems_per_thread + j
            byte_idx = elem_idx // 2
            byte_val = packed_bytes[byte_idx]
            nibble = (byte_val >> 4) if (elem_idx & 1) else (byte_val & 0x0F)

            fp4_val = _E2M1_TABLE[nibble]
            block_scale = _decode_e4m3(scale_bytes[elem_idx // 16])

            product = _f32(_f32(fp4_val * block_scale) * tensor_scale)
            acc = _f32(acc + product)
        thread_acc[t] = acc

    for delta in [16, 8, 4, 2, 1]:
        new_acc = [0.0] * threads
        for t in range(threads):
            partner = t ^ delta
            new_acc[t] = _f32(thread_acc[t] + thread_acc[partner])
        thread_acc = new_acc

    expected = thread_acc[0]

    # Build uint32 array for input_values
    all_bytes = (
        bytes(packed_bytes)
        + bytes(scale_bytes)
        + struct.pack("<f", tensor_scale)
    )
    while len(all_bytes) % 4 != 0:
        all_bytes += b"\x00"
    uint32_data = [
        struct.unpack("<I", all_bytes[i : i + 4])[0]
        for i in range(0, len(all_bytes), 4)
    ]

    return uint32_data, {"result": [expected]}


run_datagen(generate_variant)
