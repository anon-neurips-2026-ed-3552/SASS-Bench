# SASS Hardware Semantics Primer

This reference documents NVIDIA SASS behaviors that are not in the public ISA
documentation but have been reconstructed from compiler output, microbenchmarks,
and community work. Apply each section only when the kernel exercises the
corresponding instruction or pattern.

---

## 1. HFMA2 / HFMA2.BF16_V2: packed half-precision FMA

`HFMA2 Rd, Ra, Rb, Rc` is a packed half-precision fused multiply-add. **The
base opcode is FP16 (IEEE 754 binary16); the `.BF16_V2` modifier selects
BF16.** The same family covers `HMUL2` (multiply, no add) and `HADD2`. On
Blackwell `sm_120`, BF16 packed FMA is emitted as `HFMA2.BF16_V2`; without the
modifier the instruction operates on FP16. The two formats have different
exponent fields and different value ranges and are NOT interchangeable.

**FP16 lane layout** (default `HFMA2`):
`sign(1) | exp(5, bias 15) | mantissa(10)` per lane.

**BF16 lane layout** (`HFMA2.BF16_V2`, `HMUL2.BF16_V2`):
`sign(1) | exp(8, bias 127) | mantissa(7)` per lane — the top 16 bits of an
FP32 number with the low 16 mantissa bits dropped.

**Lane positions in the 32-bit register (both formats):**

```
bits [31:16] = lane 1 (high half)
bits [15:0]  = lane 0 (low half)
```

The pair `(lane 0, lane 1)` corresponds to consecutive elements: `a[2i]` in
lane 0, `a[2i+1]` in lane 1.

**FMA semantics:** the multiply-add is computed lane-independently with a
single round at the end (IEEE FMA: `round(a*b + c)`, round-to-nearest-even by
default). Treating the operation as `round(a*b) + c` (two rounds) is wrong.

**Reference implementation (BF16 variant):**

```python
import struct, math
def bf16_to_fp32(b):  return struct.unpack("<f", struct.pack("<I", b << 16))[0]
def fp32_to_bf16(f):
    bits = struct.unpack("<I", struct.pack("<f", f))[0]
    # round-to-nearest-even on the 16 dropped low bits
    rounded = bits + 0x7FFF + ((bits >> 16) & 1)
    return (rounded >> 16) & 0xFFFF
def hfma2_bf16(ra, rb, rc):
    def lo(x): return x & 0xFFFF
    def hi(x): return (x >> 16) & 0xFFFF
    out_lo = fp32_to_bf16(math.fma(bf16_to_fp32(lo(ra)), bf16_to_fp32(lo(rb)), bf16_to_fp32(lo(rc))))
    out_hi = fp32_to_bf16(math.fma(bf16_to_fp32(hi(ra)), bf16_to_fp32(hi(rb)), bf16_to_fp32(hi(rc))))
    return (out_hi << 16) | out_lo
```

**Common pitfalls:**

- Mixing up `HFMA2` (FP16) and `HFMA2.BF16_V2` (BF16) — always inspect the
  modifier.
- Splitting one HFMA2 into two scalar FMAs and re-rounding intermediates.
- Negation modifier `-Ra` flips the sign bit of **both** lanes; saturation
  modifier `.SAT` clamps each lane independently to the format range.
- Reduction kernels accumulate per-lane through several HFMA2/HMUL2 calls
  and only sum the two halves at the end — not at every step.

---

## 2. F2FP.F8E4M3: packed FP32 → FP8 (E4M3) conversion

`F2FP.F8E4M3 Rd, Rsrc0, Rsrc1` packs FP32 values into E4M3 bytes within a
32-bit register. (`F2FP.F8E5M2` exists for the alternative FP8 format.)

**E4M3 layout:** `sign(1) | exp(4, bias 7) | mantissa(3)`.

- Range: ±448 finite (largest normal), smallest positive normal 2⁻⁶,
  smallest positive subnormal 2⁻⁹.
- **NaN encoding:** only `0x7F` and `0xFF` (sign-bit + all-ones) are NaNs;
  there is no infinity in E4M3.
- **Saturation:** values whose magnitude exceeds 448 saturate to ±448
  (encoded as `0x7E` / `0xFE`), **not** to NaN. Ground truth was extracted
  with `F2FP.SATFINITE`-style saturation; verify the actual modifier on each
  variant.
- **Rounding mode:** round-to-nearest-even by default for `F2FP`.

**Packed-byte ordering inside the 32-bit register is implementation-specific
and was determined empirically per kernel.** When simulating, locate the
`F2FP` instruction in the SASS listing, identify which source register
contributes which input, and verify the byte position with a probe rather
than assuming low-byte = first input.

**Reference encoder:**

```python
import math, struct
def fp32_bits_to_e4m3(x_bits):
    x = struct.unpack("<f", struct.pack("<I", x_bits))[0]
    if math.isnan(x): return 0x7F
    sign = 0x80 if (x < 0 or (x == 0 and x_bits & 0x80000000)) else 0x00
    ax = abs(x)
    if ax > 448.0: return sign | 0x7E         # saturate to ±448 (NOT 0x7F = NaN)
    if ax == 0.0: return sign
    e = math.floor(math.log2(ax))
    if e >= -6:                                # normal
        m = round((ax / 2**e - 1) * 8)
        if m == 8: m = 0; e += 1
        if e > 8: return sign | 0x7E           # overflow → saturate
        return sign | ((e + 7) << 3) | m
    else:                                       # subnormal
        m = round(ax / 2**-9)
        if m > 7: m = 0; return sign | 0x08    # round up into smallest normal
        return sign | m
```

---

## 3. NVFP4 / E2M1: 4-bit float with per-block FP8 scale

NVFP4 stores values as 4-bit floats grouped into **blocks of 16** with one
per-block scale plus one per-tensor FP32 scale. The MX-FP4 standard uses
blocks of 32 with a `UE8M0` scale and is a separate format.

**E2M1 nibble layout (4 bits per value):**
`sign(1) | exp(2, bias 1) | mantissa(1)`. No infinities, no NaN. Signed zero
distinguishes `0x0` (+0) from `0x8` (-0).

**Decoded value table (positive nibbles 0..7):**

| nibble | sign | exp | m | value |
|---|---|---|---|---|
| 0 (0b0000) | + | 0 | 0 | 0 |
| 1 (0b0001) | + | 0 | 1 | 0.5 |
| 2 (0b0010) | + | 1 | 0 | 1.0 |
| 3 (0b0011) | + | 1 | 1 | 1.5 |
| 4 (0b0100) | + | 2 | 0 | 2.0 |
| 5 (0b0101) | + | 2 | 1 | 3.0 |
| 6 (0b0110) | + | 3 | 0 | 4.0 |
| 7 (0b0111) | + | 3 | 1 | 6.0 |

Negative values flip the sign bit (`nibble | 0x8`).

**Per-block scale: NVFP4 uses E4M3** (the FP8 format from §2) for the
per-block scale, with one additional FP32 per-tensor scale for the overall
range. Do not confuse with MX-FP4, which uses `UE8M0`.

**Eight nibbles pack into a 32-bit register; CUTLASS convention is
low-nibble-first, but verify against the actual `MOVM`/`PRMT` permutation
the kernel uses before assuming.**

```
register bits [3:0]   = element 0 (low-nibble first; verify per-kernel)
register bits [7:4]   = element 1
...
register bits [31:28] = element 7
```

**Reconstruction with blockscale:**

```python
NVFP4_TABLE = [0.0, 0.5, 1.0, 1.5, 2.0, 3.0, 4.0, 6.0]
def nvfp4_decode(nibble, blockscale_e4m3_as_fp32, tensor_scale_fp32=1.0):
    sign = -1.0 if (nibble & 0x8) else 1.0
    return sign * NVFP4_TABLE[nibble & 0x7] * blockscale_e4m3_as_fp32 * tensor_scale_fp32
```

---

## 4. TMA shared-memory swizzle (XOR pattern)

The Tensor Memory Accelerator (TMA) writes tiles into shared memory with a
swizzle that XORs address bits to avoid bank conflicts on subsequent reads.
Three swizzle modes are common: 32B, 64B, 128B (named by the byte size of
the contiguous unswizzled run). The CuTe library defines them as
`Swizzle<B, M, S>`; the formulas below match `Swizzle<3,4,3>` (128B),
`Swizzle<2,4,3>` (64B-style), and `Swizzle<1,4,3>` (32B-style) in the
configurations these kernels actually use.

Let `addr` be the byte offset within the swizzle tile.

**128B swizzle:**

```
swizzled[6:4] = addr[6:4] XOR addr[10:8]
swizzled[other] = addr[other]
```

**64B swizzle:**

```
swizzled[5:3] = addr[5:3] XOR addr[8:6]
```

**32B swizzle:**

```
swizzled[4]   = addr[4] XOR addr[7]
```

The XOR is its own inverse, so the same formula maps logical→physical and
physical→logical.

```python
def tma_swizzle_128b(addr):
    bits_4_6  = (addr >> 4) & 0b111
    bits_8_10 = (addr >> 8) & 0b111
    swizzled  = bits_4_6 ^ bits_8_10
    return (addr & ~(0b111 << 4)) | (swizzled << 4)
```

**Practical implication:** when a kernel loads a row via TMA into shared
memory and then reads element-by-element, the read offset must be swizzled
with the same XOR. Failing to apply it yields data from a permuted bank
position rather than the logical one.

---

## 5. Multi-CTA publish–poll consistency

Multi-CTA kernels coordinate via global memory: a producer CTA writes data
and then sets a flag; consumer CTAs poll the flag and then read the data.
Correctness requires that the data writes are visible to consumers
**before** the flag observation is.

**The hardware-level rule on Hopper/Blackwell:** the publishing thread uses
release semantics on the flag write (PTX `st.release.gpu` or
`atom.cas.release.gpu`); the consumer uses acquire semantics on the flag
load (PTX `ld.acquire.gpu`). At the SASS level these are encoded as
scope+order qualifiers on the global memory instructions (`STG`/`LDG`/`ATOM`),
not as a literal `RELEASE`/`ACQUIRE` opcode — inspect the instruction's
modifiers. A plain `STG.E.SYS` without ordering does **not** guarantee
inter-CTA ordering and requires an explicit `MEMBAR` for visibility.

**Critical for simulation:**

- Each CTA executes as an independent block of warps with its own
  `blockIdx`. CTAs run logically in parallel.
- Global memory is a single shared address space, but **per-CTA caches and
  write buffers** mean that without release/acquire (or `MEMBAR`) a write
  from CTA A is not guaranteed to be visible to CTA B at any specific
  point in B's execution.
- A correct simulator iterates CTAs honoring the publish/poll dependency:
  a producer's store-with-release acts as a happens-before edge to any
  consumer's load-with-acquire that observes the new flag value, and all
  earlier stores by the producer become visible to the consumer at that
  observation.

**Common simulation error:** treating the kernel as if there were a single
CTA, so the producer's writes always appear "already there" when the
consumer reads. This produces correct register values inside the producer
CTA but wrong values inside consumers (whose reads should see stale data
when polling fails, then fresh data only after the flag flips).

**Logical CTA indexing:** SASS-Bench checkpoints address CTAs by `blockIdx.x`
(linear, 0-indexed in a 1D-flattened grid). Simulate each CTA fully and
report the checkpoint value for the indicated `blockIdx`, not for whichever
CTA the scheduler ran first.

---

## 6. MUFU.EX2 / RCP / RSQ: hardware transcendentals

`MUFU` is the Multi-Function Unit. The variants `EX2`, `RCP`, `RSQ`, `LG2`,
`SIN`, `COS`, `SQRT` are the same family as the PTX `.approx` instructions:
**faithfully rounded (within 1 ULP), but not correctly rounded.** Their
outputs differ from `math.exp(x*log(2))`, `1.0/x`, `1.0/sqrt(x)` etc. in the
**low mantissa bits**.

**Why it matters for SASS-Bench:** checkpoints downstream of MUFU
instructions score by exact uint32 bit-pattern. A correct algorithm that
uses libm transcendentals will be off by ±1 ULP on a substantial fraction
of inputs and zero on the rest — producing wrong checkpoint bit-patterns
even though the high-level computation is right.

**What is documented:**

- The PTX `.approx` family contract: `≤1 ULP` faithful rounding for `ex2`,
  `lg2`, `rcp`, `rsq`, `sqrt`. NVIDIA does not publish the polynomial
  constants or refinement structure used internally.
- The **only contract is the ≤1 ULP bound**; specific implementation
  details (whether `RCP` is "lookup + one Newton-Raphson iteration",
  whether `EX2` is fixed-point polynomial, etc.) are reverse-engineered
  conjectures and vary across architectures. Do not rely on a particular
  refinement count.

**What this means for the simulator:**

- Bit-exact checkpoint reproduction downstream of a MUFU op requires the
  exact hardware polynomial constants for the targeted SM, which are not
  publicly distributed. Standard math-library calls (`math.exp`,
  `math.log2`, `1.0/x`, `1.0/math.sqrt(x)`) and ad-hoc tricks (mantissa
  truncation, round-bit emulation, R+1 fix-up) do **not** reproduce MUFU
  bit-patterns and will mismatch on a substantial fraction of inputs.
- Output arrays whose ground truth was captured from MUFU outputs (softmax,
  rmsnorm, swiglu, sigmoid, GELU) declare a nonzero `ulp_tolerance`
  (typically 1) — partial output credit is recoverable.
- Checkpoints sitting immediately after a MUFU op generally cannot be
  recovered through Python simulation. If a checkpoint depends on a MUFU
  result and a faithful bit-exact emulator is not available, **accept the
  score loss on that specific checkpoint** rather than fabricating a wrong
  libm value — wrong values are graded zero, and a libm value is wrong on
  half of the inputs in expectation.

---

## 7. Logical vs physical warp/CTA indexing (cross-cutting)

SASS-Bench checkpoint addresses use **logical** indices:

- `location.cta` is the linear `blockIdx` from a flattened 3D grid
  (`blockIdx.x + blockIdx.y * gridDim.x + blockIdx.z * gridDim.x * gridDim.y`).
- `location.warp` is `threadIdx.x // 32` within that CTA, **not** the
  scheduler's physical warp ID. Every scheduler may assign these to
  different hardware warps, but the logical mapping is reproducible.
- `location.iteration`, when present, addresses the iteration index of a
  loop containing the instruction (0-indexed, in execution order).

A simulator that reports values for "the warp the scheduler ran first"
rather than for the indicated `(cta, warp, iteration)` tuple will mismatch
every multi-warp checkpoint.
