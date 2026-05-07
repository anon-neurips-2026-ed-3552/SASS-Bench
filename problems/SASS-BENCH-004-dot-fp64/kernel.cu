/**
 * Mixed-precision dot product: FP32 inputs, FP64 accumulation with warp shuffle.
 *
 * Takes a single data pointer: first n elements are 'a', next n are 'b'.
 * Each thread loads a[tid] and b[tid], promotes to FP64, multiplies,
 * then performs butterfly warp reduction in FP64. Thread 0 writes
 * the final FP64 result.
 *
 * Complexity dimensions: mixed_precision, warp_primitives
 *
 * Usage: dot_fp64 <input.bin>
 *   input.bin: 2*N little-endian float32 values followed by 4-byte int32 N
 */

#include <cstdio>
#include <cstdlib>
#include "../common_host.cuh"

__global__ void dot_fp64(const float *data, double *result, int n) {
    int tid = threadIdx.x;

    // Load FP32 values and promote to FP64
    float a_val = (tid < n) ? data[tid] : 0.0f;
    float b_val = (tid < n) ? data[tid + n] : 0.0f;
    double prod = (double)a_val * (double)b_val;

    // Butterfly reduction via __shfl_xor_sync (FP64 — compiles to paired SHFL)
    prod += __shfl_xor_sync(0xffffffff, prod, 16);
    prod += __shfl_xor_sync(0xffffffff, prod, 8);
    prod += __shfl_xor_sync(0xffffffff, prod, 4);
    prod += __shfl_xor_sync(0xffffffff, prod, 2);
    prod += __shfl_xor_sync(0xffffffff, prod, 1);

    if (tid == 0) {
        *result = prod;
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

    // Binary format: 2*N float32 values + int32 N
    int N = ((int)(fsize - sizeof(int))) / (int)(2 * sizeof(float));
    float *h_data = (float *)malloc(2 * N * sizeof(float));
    fread(h_data, sizeof(float), 2 * N, f);
    int n_check;
    fread(&n_check, sizeof(int), 1, f);
    fclose(f);

    if (n_check != N) {
        fprintf(stderr, "N mismatch: %d vs %d\n", N, n_check);
        return 1;
    }

    // Host reference: FP64 dot product (exact for integer-valued floats)
    double expected = 0.0;
    for (int i = 0; i < N; i++) {
        expected += (double)h_data[i] * (double)h_data[i + N];
    }

    float *d_data;
    double *d_result;
    double h_result = 0.0;
    cudaMalloc(&d_data, 2 * N * sizeof(float));
    cudaMalloc(&d_result, sizeof(double));
    cudaMemcpy(d_data, h_data, 2 * N * sizeof(float), cudaMemcpyHostToDevice);
    cudaMemcpy(d_result, &h_result, sizeof(double), cudaMemcpyHostToDevice);

    dot_fp64<<<1, 32>>>(d_data, d_result, N);
    cudaDeviceSynchronize();

    cudaMemcpy(&h_result, d_result, sizeof(double), cudaMemcpyDeviceToHost);
    capture_output(&h_result, sizeof(double));

    bool pass = (h_result == expected);
    printf("Result: %.15g (expected %.15g) — %s\n",
           h_result, expected, pass ? "PASS" : "FAIL");

    free(h_data);
    cudaFree(d_data);
    cudaFree(d_result);

    return pass ? 0 : 1;
}
