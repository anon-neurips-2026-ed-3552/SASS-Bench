/**
 * Tiny RoPE slice over a split-half channel layout.
 *
 * Input layout:
 *   even[32], odd[32], cos[32], sin[32]
 * Each lane rotates one channel pair:
 *   y_even = even * cos - odd * sin
 *   y_odd  = even * sin + odd * cos
 * Results are written as interleaved int32 values after fixed scaling.
 *
 * Usage: kernel <input.bin>
 *   input.bin: 128 float32 values followed by int32 n trailer
 */

#include <cmath>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include "../common_host.cuh"

constexpr int PAIRS = 32;
constexpr int N = PAIRS * 4;

__global__ void rope_tiny(const float *input, int *output, int n) {
    int tid = threadIdx.x;
    if (tid >= PAIRS || n != N) {
        return;
    }

    const float *even = input;
    const float *odd = input + PAIRS;
    const float *c = input + PAIRS * 2;
    const float *s = input + PAIRS * 3;

    float x0 = even[tid];
    float x1 = odd[tid];
    float cos_v = c[tid];
    float sin_v = s[tid];

    float y0 = x0 * cos_v - x1 * sin_v;
    float y1 = x0 * sin_v + x1 * cos_v;

    output[tid * 2 + 0] = __float2int_rn(y0 * 1024.0f);
    output[tid * 2 + 1] = __float2int_rn(y1 * 1024.0f);
}

static void reference(const float *input, int *output) {
    const float *even = input;
    const float *odd = input + PAIRS;
    const float *c = input + PAIRS * 2;
    const float *s = input + PAIRS * 3;

    for (int i = 0; i < PAIRS; i++) {
        float y0 = even[i] * c[i] - odd[i] * s[i];
        float y1 = even[i] * s[i] + odd[i] * c[i];
        output[i * 2 + 0] = (int)lrintf(y0 * 1024.0f);
        output[i * 2 + 1] = (int)lrintf(y1 * 1024.0f);
    }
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
    int n = (int)(fsize / sizeof(float)) - 1;
    if (n != N) {
        fprintf(stderr, "Unexpected input length %d\n", n);
        fclose(f);
        return 1;
    }

    float h_input[N] = {0.0f};
    fread(h_input, sizeof(float), N, f);
    int trailer = 0;
    fread(&trailer, sizeof(int), 1, f);
    fclose(f);
    if (trailer != N) {
        fprintf(stderr, "Unexpected trailer %d\n", trailer);
        return 1;
    }

    int h_expected[PAIRS * 2] = {0};
    reference(h_input, h_expected);

    float *d_input = nullptr;
    int *d_output = nullptr;
    int h_output[PAIRS * 2] = {0};
    cudaMalloc(&d_input, sizeof(h_input));
    cudaMalloc(&d_output, sizeof(h_output));
    cudaMemcpy(d_input, h_input, sizeof(h_input), cudaMemcpyHostToDevice);
    cudaMemset(d_output, 0, sizeof(h_output));

    rope_tiny<<<1, PAIRS>>>(d_input, d_output, N);
    cudaDeviceSynchronize();
    cudaMemcpy(h_output, d_output, sizeof(h_output), cudaMemcpyDeviceToHost);
    capture_output(h_output, sizeof(h_output));

    bool pass = memcmp(h_output, h_expected, sizeof(h_output)) == 0;
    printf("RoPE tiny output match: %s — %s\n", pass ? "yes" : "no", pass ? "PASS" : "FAIL");
    if (!pass) {
        for (int i = 0; i < PAIRS * 2; i++) {
            if (h_output[i] != h_expected[i]) {
                printf("First mismatch at output[%d]: got %d expected %d\n", i, h_output[i], h_expected[i]);
                break;
            }
        }
    }

    cudaFree(d_input);
    cudaFree(d_output);
    return pass ? 0 : 1;
}
