/**
 * BF16 packed dot product.
 *
 * 32 threads (1 warp). Computes dot product of two 64-element arrays
 * using BF16 (bfloat16) packed arithmetic:
 *   1. Load FP32 pairs, convert to packed BF16 via F2FP
 *   2. Multiply-add via HFMA2 (packed BF16 FMA)
 *   3. Unpack and accumulate in FP32
 *   4. Warp reduce via SHFL.XOR
 *
 * Tests: F2FP.F32.BF16, HFMA2, PRMT (byte permute for unpack),
 *        register packing (2 BF16 values per R register).
 *
 * Complexity dimensions: mixed_precision, warp_primitives
 *
 * Usage: kernel <input.bin>
 *   input.bin: 128 float32 values (64 a[] + 64 b[]) + int32 N trailer
 */

#include <cstdio>
#include <cstdlib>
#include <cmath>
#include <cuda_bf16.h>
#include "../common_host.cuh"

__global__ void bf16_dot(const float *a, const float *b, float *result, int n) {
    int tid = threadIdx.x;
    int pairs_per_thread = n / (2 * blockDim.x);  // n=64, 32 threads → 1 pair each

    float acc = 0.0f;

    for (int p = 0; p < pairs_per_thread; p++) {
        int base = tid * pairs_per_thread * 2 + p * 2;

        // Load FP32 pairs
        float a0 = a[base], a1 = a[base + 1];
        float b0 = b[base], b1 = b[base + 1];

        // Convert to packed BF16 (2 values per register)
        __nv_bfloat162 a_bf16 = __floats2bfloat162_rn(a0, a1);
        __nv_bfloat162 b_bf16 = __floats2bfloat162_rn(b0, b1);

        // Packed BF16 multiply → FP32 unpack → accumulate
        __nv_bfloat162 prod = __hmul2(a_bf16, b_bf16);
        float lo = __low2float(prod);
        float hi = __high2float(prod);
        acc += lo + hi;
    }

    // Warp reduction via SHFL.XOR
    acc += __shfl_xor_sync(0xffffffff, acc, 16);
    acc += __shfl_xor_sync(0xffffffff, acc, 8);
    acc += __shfl_xor_sync(0xffffffff, acc, 4);
    acc += __shfl_xor_sync(0xffffffff, acc, 2);
    acc += __shfl_xor_sync(0xffffffff, acc, 1);

    if (tid == 0) {
        *result = acc;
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

    int N = N_trailer;  // number of elements per array
    float *h_data = (float *)malloc(2 * N * sizeof(float));
    fread(h_data, sizeof(float), 2 * N, f);
    fclose(f);

    float *h_a = h_data;
    float *h_b = h_data + N;

    // Host reference: BF16 dot product (simulate BF16 rounding)
    float expected = 0.0f;
    for (int i = 0; i < N; i += 2) {
        __nv_bfloat162 a_bf16 = __floats2bfloat162_rn(h_a[i], h_a[i + 1]);
        __nv_bfloat162 b_bf16 = __floats2bfloat162_rn(h_b[i], h_b[i + 1]);
        __nv_bfloat162 prod = __hmul2(a_bf16, b_bf16);
        expected += __low2float(prod) + __high2float(prod);
    }

    float *d_a, *d_b, *d_result;
    float h_result = 0.0f;
    cudaMalloc(&d_a, N * sizeof(float));
    cudaMalloc(&d_b, N * sizeof(float));
    cudaMalloc(&d_result, sizeof(float));
    cudaMemcpy(d_a, h_a, N * sizeof(float), cudaMemcpyHostToDevice);
    cudaMemcpy(d_b, h_b, N * sizeof(float), cudaMemcpyHostToDevice);
    cudaMemset(d_result, 0, sizeof(float));

    bf16_dot<<<1, 32>>>(d_a, d_b, d_result, N);
    cudaDeviceSynchronize();

    cudaMemcpy(&h_result, d_result, sizeof(float), cudaMemcpyDeviceToHost);
    capture_output(&h_result, sizeof(float));

    bool pass = (h_result == expected);
    printf("BF16 dot: result=%.4f expected=%.4f — %s\n",
           h_result, expected, pass ? "PASS" : "FAIL");

    free(h_data);
    cudaFree(d_a); cudaFree(d_b); cudaFree(d_result);
    return pass ? 0 : 1;
}
