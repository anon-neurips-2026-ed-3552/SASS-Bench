/**
 * Bitfield extract-transform-repack pipeline.
 *
 * Each thread reads one packed uint32 word with four fields:
 *   bits [ 5: 0] : a (unsigned 6-bit)
 *   bits [11: 6] : b (signed 6-bit)
 *   bits [19:12] : c (unsigned 8-bit)
 *   bits [27:20] : d (signed 8-bit)
 *
 * The kernel extracts the fields, sign-extends the signed ones, applies
 * lane-dependent transforms, then repacks into the same bit layout.
 *
 * Usage: kernel <input.bin>
 *   input.bin: 32 uint32 values followed by int32 N
 */

#include <cstdint>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include "../common_host.cuh"

__device__ __forceinline__ int sign_extend(int value, int width) {
    int shift = 32 - width;
    return (value << shift) >> shift;
}

__device__ __forceinline__ int clamp_s8(int x) {
    return x < -128 ? -128 : (x > 127 ? 127 : x);
}

__global__ void bitfield_pipeline(const uint32_t *input, uint32_t *output, int n) {
    int lane = threadIdx.x;
    if (lane >= n) {
        return;
    }

    uint32_t word = input[lane];
    int a = word & 0x3F;
    int b = sign_extend((word >> 6) & 0x3F, 6);
    int c = (word >> 12) & 0xFF;
    int d = sign_extend((word >> 20) & 0xFF, 8);

    int a2 = (a + lane) & 0x3F;
    int b2 = (b * 2 - 3) & 0x3F;
    int c2 = (c ^ ((a * 3 + lane) & 0xFF)) & 0xFF;
    int d2 = clamp_s8(d + b - lane);

    uint32_t packed =
        (uint32_t)a2 |
        ((uint32_t)b2 << 6) |
        ((uint32_t)c2 << 12) |
        (((uint32_t)d2 & 0xFFu) << 20);
    output[lane] = packed;
}

static int host_sign_extend(int value, int width) {
    int shift = 32 - width;
    return (value << shift) >> shift;
}

static int host_clamp_s8(int x) {
    return x < -128 ? -128 : (x > 127 ? 127 : x);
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
    int n = (int)(fsize / sizeof(uint32_t)) - 1;
    if (n != 32) {
        fprintf(stderr, "Unexpected input length %d\n", n);
        fclose(f);
        return 1;
    }

    uint32_t h_input[32] = {0};
    fread(h_input, sizeof(uint32_t), 32, f);
    int trailer = 0;
    fread(&trailer, sizeof(int), 1, f);
    fclose(f);
    if (trailer != 32) {
        fprintf(stderr, "Unexpected trailer %d\n", trailer);
        return 1;
    }

    uint32_t h_expected[32] = {0};
    for (int lane = 0; lane < 32; lane++) {
        uint32_t word = h_input[lane];
        int a = word & 0x3F;
        int b = host_sign_extend((word >> 6) & 0x3F, 6);
        int c = (word >> 12) & 0xFF;
        int d = host_sign_extend((word >> 20) & 0xFF, 8);

        int a2 = (a + lane) & 0x3F;
        int b2 = (b * 2 - 3) & 0x3F;
        int c2 = (c ^ ((a * 3 + lane) & 0xFF)) & 0xFF;
        int d2 = host_clamp_s8(d + b - lane);
        h_expected[lane] =
            (uint32_t)a2 |
            ((uint32_t)b2 << 6) |
            ((uint32_t)c2 << 12) |
            (((uint32_t)d2 & 0xFFu) << 20);
    }

    uint32_t *d_input = nullptr;
    uint32_t *d_output = nullptr;
    uint32_t h_output[32] = {0};
    cudaMalloc(&d_input, sizeof(h_input));
    cudaMalloc(&d_output, sizeof(h_output));
    cudaMemcpy(d_input, h_input, sizeof(h_input), cudaMemcpyHostToDevice);
    cudaMemset(d_output, 0, sizeof(h_output));

    bitfield_pipeline<<<1, 32>>>(d_input, d_output, 32);
    cudaDeviceSynchronize();
    cudaMemcpy(h_output, d_output, sizeof(h_output), cudaMemcpyDeviceToHost);
    capture_output(h_output, sizeof(h_output));

    bool pass = memcmp(h_output, h_expected, sizeof(h_output)) == 0;
    printf("Bitfield pipeline output match: %s — %s\n",
           pass ? "yes" : "no",
           pass ? "PASS" : "FAIL");
    if (!pass) {
        for (int i = 0; i < 32; i++) {
            if (h_output[i] != h_expected[i]) {
                printf("First mismatch at lane %d: got 0x%08x expected 0x%08x\n",
                       i, h_output[i], h_expected[i]);
                break;
            }
        }
    }

    cudaFree(d_input);
    cudaFree(d_output);
    return pass ? 0 : 1;
}
