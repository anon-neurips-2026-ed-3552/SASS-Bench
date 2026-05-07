/**
 * Softmax via shared-memory reductions and MUFU transcendentals.
 *
 * 256 threads (8 warps), single CTA. Computes:
 *   softmax(x)_i = exp(x_i - max(x)) / sum_j(exp(x_j - max(x)))
 *
 * Phase 1: Load input into shared memory.
 * Phase 2: Tree reduction to find max (FMNMX instructions).
 * Phase 3: Compute exp(x - max) via MUFU.EX2 (with log2(e) scaling).
 * Phase 4: Tree reduction to find sum of exponentials.
 * Phase 5: Divide by sum via MUFU.RCP.
 *
 * Complexity dimensions: shared_memory, multi_warp_coordination
 *
 * Usage: kernel <input.bin>
 *   input.bin: N little-endian float32 values + int32 N trailer
 */

#include <cstdio>
#include <cstdlib>
#include <cmath>
#include "../common_host.cuh"

__global__ void softmax_kernel(const float *input, float *output, int n) {
    __shared__ float s_data[256];
    int tid = threadIdx.x;

    // Phase 1: Load
    float val = (tid < n) ? input[tid] : -1e30f;
    s_data[tid] = val;
    __syncthreads();

    // Phase 2: Max reduction via tree in shared memory
    for (int stride = 128; stride > 0; stride >>= 1) {
        if (tid < stride) {
            s_data[tid] = fmaxf(s_data[tid], s_data[tid + stride]);
        }
        __syncthreads();
    }
    float max_val = s_data[0];
    __syncthreads();

    // Phase 3: exp(val - max) — compiles to FMUL(log2e) + MUFU.EX2
    float exp_val = expf(val - max_val);
    s_data[tid] = exp_val;
    __syncthreads();

    // Phase 4: Sum reduction
    for (int stride = 128; stride > 0; stride >>= 1) {
        if (tid < stride) {
            s_data[tid] += s_data[tid + stride];
        }
        __syncthreads();
    }
    float sum_exp = s_data[0];

    // Phase 5: Normalize — compiles to MUFU.RCP + FMUL
    if (tid < n) {
        output[tid] = exp_val / sum_exp;
    }
}

int main(int argc, char **argv) {
    if (argc < 2) {
        fprintf(stderr, "Usage: %s <input.bin>\n", argv[0]);
        return 1;
    }

    FILE *f = fopen(argv[1], "rb");
    if (!f) { fprintf(stderr, "Cannot open %s\n", argv[1]); return 1; }
    fseek(f, 0, SEEK_END);
    long fsize = ftell(f);
    fseek(f, 0, SEEK_SET);

    int N_trailer;
    fseek(f, fsize - sizeof(int), SEEK_SET);
    fread(&N_trailer, sizeof(int), 1, f);
    fseek(f, 0, SEEK_SET);

    int N = (int)((fsize - sizeof(int)) / sizeof(float));
    if (N_trailer != N) {
        fprintf(stderr, "N mismatch: %d vs %d\n", N, N_trailer);
        return 1;
    }

    float *h_input = (float *)malloc(N * sizeof(float));
    fread(h_input, sizeof(float), N, f);
    fclose(f);

    // Host reference (tolerance-based due to MUFU approximation)
    float max_val = h_input[0];
    for (int i = 1; i < N; i++) max_val = fmaxf(max_val, h_input[i]);
    double sum_exp = 0.0;
    float *h_expected = (float *)malloc(N * sizeof(float));
    for (int i = 0; i < N; i++) {
        h_expected[i] = expf(h_input[i] - max_val);
        sum_exp += h_expected[i];
    }
    for (int i = 0; i < N; i++) h_expected[i] /= (float)sum_exp;

    float *d_input, *d_output;
    float *h_output = (float *)malloc(N * sizeof(float));
    cudaMalloc(&d_input, N * sizeof(float));
    cudaMalloc(&d_output, N * sizeof(float));
    cudaMemcpy(d_input, h_input, N * sizeof(float), cudaMemcpyHostToDevice);

    softmax_kernel<<<1, 256>>>(d_input, d_output, N);
    cudaDeviceSynchronize();

    cudaMemcpy(h_output, d_output, N * sizeof(float), cudaMemcpyDeviceToHost);
    capture_output(h_output, N * sizeof(float));

    // Tolerance-based check (MUFU.EX2 has ~1 ULP error)
    bool pass = true;
    for (int i = 0; i < N; i++) {
        float diff = fabsf(h_output[i] - h_expected[i]);
        float denom = fmaxf(fabsf(h_expected[i]), 1e-7f);
        if (diff / denom > 1e-5f) { pass = false; break; }
    }
    printf("Softmax: sum=%.6f max=%.1f — %s\n",
           (float)sum_exp, max_val, pass ? "PASS" : "FAIL");

    // Write GPU output for ground truth capture
    const char *dump = getenv("DUMP_OUTPUT");
    if (dump) {
        FILE *of = fopen(dump, "wb");
        if (of) {
            fwrite(h_output, sizeof(float), N, of);
            fclose(of);
        }
    }

    free(h_input); free(h_expected); free(h_output);
    cudaFree(d_input); cudaFree(d_output);
    return pass ? 0 : 1;
}
