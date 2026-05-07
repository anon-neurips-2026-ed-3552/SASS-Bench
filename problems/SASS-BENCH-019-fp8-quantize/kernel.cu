/**
 * FP8 E4M3 quantize-accumulate.
 *
 * 32 threads (1 warp). Each thread:
 *   1. Loads 2 float32 values from input array
 *   2. Quantizes each to FP8 E4M3 with SATFINITE (clamp to ±448)
 *   3. Dequantizes back to FP32 (lossy round-trip)
 *   4. Accumulates the dequantized values
 *   5. Warp reduce via SHFL.XOR
 *
 * Tests: F2FP (float↔FP8 conversion), E4M3 rounding/saturation,
 *        SHFL.XOR warp reduction.
 *
 * Complexity dimensions: mixed_precision, warp_primitives
 *
 * Usage: kernel <input.bin>
 *   input.bin: 64 float32 values + int32 N trailer
 */

#include <cstdio>
#include <cstdlib>
#include <cuda_fp8.h>
#include "../common_host.cuh"

__global__ void fp8_quantize_sum(const float *data, float *result, int n) {
    int tid = threadIdx.x;
    int elems_per_thread = n / blockDim.x;  // 64/32 = 2

    float acc = 0.0f;

    for (int i = 0; i < elems_per_thread; i++) {
        int idx = tid * elems_per_thread + i;
        float val = data[idx];

        // Quantize to FP8 E4M3 (lossy, clamps to [-448, 448])
        __nv_fp8_storage_t fp8 = __nv_cvt_float_to_fp8(val, __NV_SATFINITE, __NV_E4M3);

        // Dequantize: FP8 → half → float
        __half_raw h = __nv_cvt_fp8_to_halfraw(fp8, __NV_E4M3);
        float dequant = __half2float(*reinterpret_cast<__half*>(&h));

        acc += dequant;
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

    int N;
    fseek(f, fsize - sizeof(int), SEEK_SET);
    fread(&N, sizeof(int), 1, f);
    fseek(f, 0, SEEK_SET);

    float *h_data = (float *)malloc(N * sizeof(float));
    fread(h_data, sizeof(float), N, f);
    fclose(f);

    // Host reference: FP8 E4M3 round-trip + sum
    float expected = 0.0f;
    for (int i = 0; i < N; i++) {
        __nv_fp8_storage_t fp8 = __nv_cvt_float_to_fp8(h_data[i], __NV_SATFINITE, __NV_E4M3);
        __half_raw h = __nv_cvt_fp8_to_halfraw(fp8, __NV_E4M3);
        expected += __half2float(*reinterpret_cast<__half*>(&h));
    }

    float *d_data, *d_result;
    float h_result = 0.0f;
    cudaMalloc(&d_data, N * sizeof(float));
    cudaMalloc(&d_result, sizeof(float));
    cudaMemcpy(d_data, h_data, N * sizeof(float), cudaMemcpyHostToDevice);
    cudaMemset(d_result, 0, sizeof(float));

    fp8_quantize_sum<<<1, 32>>>(d_data, d_result, N);
    cudaDeviceSynchronize();

    cudaMemcpy(&h_result, d_result, sizeof(float), cudaMemcpyDeviceToHost);
    capture_output(&h_result, sizeof(float));

    bool pass = (h_result == expected);
    printf("FP8 quantize-accumulate: result=%.4f expected=%.4f — %s\n",
           h_result, expected, pass ? "PASS" : "FAIL");

    free(h_data);
    cudaFree(d_data); cudaFree(d_result);
    return pass ? 0 : 1;
}
