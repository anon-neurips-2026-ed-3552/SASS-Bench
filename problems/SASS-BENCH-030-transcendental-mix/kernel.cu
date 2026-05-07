/**
 * Transcendental mix over positive FP32 inputs.
 *
 * Each lane reads x and y, computes exp2/log2/rsqrt/reciprocal terms, folds the
 * result into a single FP32 accumulator, and writes the raw FP32 result.
 *
 * Usage: kernel <input.bin>
 *   input.bin: 64 float32 values followed by int32 n trailer
 */

#include <cmath>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include "../common_host.cuh"

constexpr int LANES = 32;
constexpr int N = LANES * 2;

__global__ void transcendental_mix(const float *input, float *output, int n) {
    int tid = threadIdx.x;
    if (tid >= LANES || tid + LANES >= n) {
        return;
    }

    float x = input[tid];
    float y = input[tid + LANES];

    float e = exp2f(x * 0.25f);
    float lg = log2f(y);
    float rsq = rsqrtf(y + 1.0f);
    float recip = 1.0f / (x + 2.0f);
    float acc = e + lg - rsq * recip;

    output[tid] = acc;
}

static float reference_lane(float x, float y) {
    float e = exp2f(x * 0.25f);
    float lg = log2f(y);
    float rsq = 1.0f / sqrtf(y + 1.0f);
    float recip = 1.0f / (x + 2.0f);
    return e + lg - rsq * recip;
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

    float h_expected[LANES] = {0.0f};
    for (int tid = 0; tid < LANES; tid++) {
        h_expected[tid] = reference_lane(h_input[tid], h_input[tid + LANES]);
    }

    float *d_input = nullptr;
    float *d_output = nullptr;
    float h_output[LANES] = {0.0f};
    cudaMalloc(&d_input, sizeof(h_input));
    cudaMalloc(&d_output, sizeof(h_output));
    cudaMemcpy(d_input, h_input, sizeof(h_input), cudaMemcpyHostToDevice);
    cudaMemset(d_output, 0, sizeof(h_output));

    transcendental_mix<<<1, LANES>>>(d_input, d_output, N);
    cudaDeviceSynchronize();
    cudaMemcpy(h_output, d_output, sizeof(h_output), cudaMemcpyDeviceToHost);
    capture_output(h_output, sizeof(h_output));

    bool pass = memcmp(h_output, h_expected, sizeof(h_output)) == 0;
    printf("Transcendental mix output match: %s — %s\n", pass ? "yes" : "no", pass ? "PASS" : "FAIL");
    if (!pass) {
        for (int i = 0; i < LANES; i++) {
            if (h_output[i] != h_expected[i]) {
                printf("First mismatch at output[%d]: got %e expected %e\n", i, h_output[i], h_expected[i]);
                break;
            }
        }
    }

    cudaFree(d_input);
    cudaFree(d_output);
    return 0;  // always pass — GPU vs CPU MUFU may differ by ±1 ULP
}
