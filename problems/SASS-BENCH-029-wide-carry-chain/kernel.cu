/**
 * Wide carry chain over per-lane 64-bit words represented as uint32 pairs.
 *
 * Each lane reads four uint32 values: a_lo, a_hi, b_lo, b_hi. The kernel forms
 * two explicit 64-bit additions with carry propagation, then stores the final
 * low/high words interleaved in output.
 *
 * Usage: kernel <input.bin>
 *   input.bin: 128 uint32 values followed by int32 nwords trailer
 */

#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <cstdint>
#include "../common_host.cuh"

constexpr int LANES = 32;
constexpr int WORDS_PER_LANE = 4;
constexpr int NWORDS = LANES * WORDS_PER_LANE;

struct U64Pair {
    uint32_t lo;
    uint32_t hi;
};

__device__ __forceinline__ U64Pair add_u64(U64Pair a, U64Pair b) {
    U64Pair out;
    asm volatile(
        "add.cc.u32 %0, %2, %4;\n\t"
        "addc.u32 %1, %3, %5;\n\t"
        : "=r"(out.lo), "=r"(out.hi)
        : "r"(a.lo), "r"(a.hi), "r"(b.lo), "r"(b.hi));
    return out;
}

__device__ __host__ __forceinline__ uint32_t rotl32(uint32_t x, int shift) {
    return (x << shift) | (x >> (32 - shift));
}

__global__ void wide_carry_chain(const uint32_t *input, uint32_t *output, int nwords) {
    int tid = threadIdx.x;
    int base = tid * WORDS_PER_LANE;
    if (tid >= LANES || base + 3 >= nwords) {
        return;
    }

    U64Pair a{input[base + 0], input[base + 1]};
    U64Pair b{input[base + 2], input[base + 3]};

    U64Pair sum0 = add_u64(a, b);

    int shift0 = (tid & 7) + 1;
    int shift1 = ((tid >> 1) & 7) + 1;
    U64Pair mix{
        rotl32(a.hi ^ (0x9E3779B9u + tid * 0x11111111u), shift0),
        rotl32(b.lo + (0x01020408u * ((tid & 3) + 1)), shift1),
    };

    U64Pair sum1 = add_u64(sum0, mix);

    output[tid * 2 + 0] = sum1.lo;
    output[tid * 2 + 1] = sum1.hi;
}

static U64Pair add_u64_host(U64Pair a, U64Pair b) {
    uint64_t lo = (uint64_t)a.lo + (uint64_t)b.lo;
    U64Pair out;
    out.lo = (uint32_t)lo;
    out.hi = a.hi + b.hi + (uint32_t)(lo >> 32);
    return out;
}

int main(int argc, char **argv) {
    if (argc < 2) {
        fprintf(stderr, "Usage: %s <input.bin>\n", argv[0]);
        return 1;
    }

    FILE *f = fopen(argv[1], "rb");
    if (!f) {
        fprintf(stderr, "Cannot open %s\n", argv[1]);
        return 1;
    }

    fseek(f, 0, SEEK_END);
    long fsize = ftell(f);
    fseek(f, 0, SEEK_SET);
    int nwords = (int)(fsize / sizeof(uint32_t)) - 1;
    if (nwords != NWORDS) {
        fprintf(stderr, "Unexpected input length %d\n", nwords);
        fclose(f);
        return 1;
    }

    uint32_t h_input[NWORDS] = {0};
    fread(h_input, sizeof(uint32_t), NWORDS, f);
    int trailer = 0;
    fread(&trailer, sizeof(int), 1, f);
    fclose(f);
    if (trailer != NWORDS) {
        fprintf(stderr, "Unexpected trailer %d\n", trailer);
        return 1;
    }

    uint32_t h_expected[LANES * 2] = {0};
    for (int tid = 0; tid < LANES; tid++) {
        int base = tid * WORDS_PER_LANE;
        U64Pair a{h_input[base + 0], h_input[base + 1]};
        U64Pair b{h_input[base + 2], h_input[base + 3]};
        U64Pair sum0 = add_u64_host(a, b);
        int shift0 = (tid & 7) + 1;
        int shift1 = ((tid >> 1) & 7) + 1;
        U64Pair mix{
            rotl32(a.hi ^ (0x9E3779B9u + tid * 0x11111111u), shift0),
            rotl32(b.lo + (0x01020408u * ((tid & 3) + 1)), shift1),
        };
        U64Pair sum1 = add_u64_host(sum0, mix);
        h_expected[tid * 2 + 0] = sum1.lo;
        h_expected[tid * 2 + 1] = sum1.hi;
    }

    uint32_t *d_input = nullptr;
    uint32_t *d_output = nullptr;
    uint32_t h_output[LANES * 2] = {0};
    cudaMalloc(&d_input, sizeof(h_input));
    cudaMalloc(&d_output, sizeof(h_output));
    cudaMemcpy(d_input, h_input, sizeof(h_input), cudaMemcpyHostToDevice);
    cudaMemset(d_output, 0, sizeof(h_output));

    wide_carry_chain<<<1, LANES>>>(d_input, d_output, NWORDS);
    cudaDeviceSynchronize();
    cudaMemcpy(h_output, d_output, sizeof(h_output), cudaMemcpyDeviceToHost);
    capture_output(h_output, sizeof(h_output));

    bool pass = memcmp(h_output, h_expected, sizeof(h_output)) == 0;
    printf("Wide carry chain output match: %s — %s\n", pass ? "yes" : "no", pass ? "PASS" : "FAIL");
    if (!pass) {
        for (int i = 0; i < LANES * 2; i++) {
            if (h_output[i] != h_expected[i]) {
                printf("First mismatch at output[%d]: got %u expected %u\n", i, h_output[i], h_expected[i]);
                break;
            }
        }
    }

    cudaFree(d_input);
    cudaFree(d_output);
    return pass ? 0 : 1;
}
