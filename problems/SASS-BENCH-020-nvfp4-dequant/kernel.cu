/**
 * NVFP4 blockscale dequantization + sum.
 *
 * 32 threads (1 warp). Dequantizes 128 NVFP4 (E2M1) values with
 * per-block E4M3 scale factors and a per-tensor FP32 scale, then
 * warp-reduces the sum.
 *
 * Memory layout in the data buffer (byte-addressed):
 *   [0, N/2):            packed FP4 E2M1 (2 per byte, low nibble first)
 *   [N/2, N/2 + N/16):   E4M3 block scale factors (1 per 16 elements)
 *   [N/2 + N/16, +4):    tensor_scale (float32)
 *
 * Reconstruction: value = decode_e2m1(nibble) * decode_e4m3(scale) * tensor_scale
 *
 * Tests: nibble extraction (LOP3/BFE/PRMT), E2M1 decode,
 *        E4M3 scale decode (F2FP), FP32 multiply-accumulate,
 *        SHFL.XOR warp reduction.
 *
 * Complexity dimensions: mixed_precision, warp_primitives, bit_manipulation
 *
 * Usage: kernel <input.bin>
 *   input.bin: packed data (see layout above) + int32 N trailer
 */

#include <cstdint>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <cuda_fp8.h>
#include "../common_host.cuh"

__device__ float decode_fp4_e2m1(unsigned int nibble) {
    // E2M1: bit3=sign, bits[2:1]=exp (bias=1), bit0=mantissa
    // Representable values: 0, ±0.5, ±1, ±1.5, ±2, ±3, ±4, ±6
    int s = (nibble >> 3) & 1;
    int e = (nibble >> 1) & 3;
    int m = nibble & 1;

    float val;
    if (e == 0) {
        // Subnormal: 0.M * 2^0 = M * 0.5
        val = m * 0.5f;
    } else {
        // Normal: 1.M * 2^(E-1) = (1 + M*0.5) * 2^(E-1)
        val = (1.0f + m * 0.5f) * (float)(1 << (e - 1));
    }
    return s ? -val : val;
}

__global__ void nvfp4_dequant_sum(const int32_t *data, float *result, int n) {
    int tid = threadIdx.x;

    const uint8_t *packed = (const uint8_t *)data;
    const uint8_t *scales = packed + n / 2;
    float tensor_scale = *(const float *)(scales + n / 16);

    int elems_per_thread = n / blockDim.x;  // 128/32 = 4
    float acc = 0.0f;

    for (int i = 0; i < elems_per_thread; i++) {
        int elem_idx = tid * elems_per_thread + i;
        int byte_idx = elem_idx / 2;

        uint8_t byte_val = packed[byte_idx];
        unsigned int nibble = (elem_idx & 1) ? (byte_val >> 4) : (byte_val & 0x0F);

        // Decode FP4 E2M1 → float
        float fp4_val = decode_fp4_e2m1(nibble);

        // Decode block scale: E4M3 → half → float
        int block_idx = elem_idx / 16;
        __nv_fp8_storage_t scale_bits = scales[block_idx];
        __half_raw h = __nv_cvt_fp8_to_halfraw(scale_bits, __NV_E4M3);
        float block_scale = __half2float(*reinterpret_cast<__half*>(&h));

        acc += fp4_val * block_scale * tensor_scale;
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

    // Read packed data: N/2 bytes FP4 + N/16 bytes scales + 4 bytes tensor_scale
    int data_size = N / 2 + N / 16 + (int)sizeof(float);
    uint8_t *h_data = (uint8_t *)malloc(data_size);
    fread(h_data, 1, data_size, f);
    fclose(f);

    // Host reference
    const uint8_t *packed = h_data;
    const uint8_t *scales = h_data + N / 2;
    float tensor_scale;
    memcpy(&tensor_scale, scales + N / 16, sizeof(float));

    float expected = 0.0f;
    for (int i = 0; i < N; i++) {
        int byte_idx = i / 2;
        uint8_t byte_val = packed[byte_idx];
        unsigned int nibble = (i & 1) ? (byte_val >> 4) : (byte_val & 0x0F);

        // Decode E2M1
        int s = (nibble >> 3) & 1;
        int e = (nibble >> 1) & 3;
        int m = nibble & 1;
        float fp4_val;
        if (e == 0) {
            fp4_val = m * 0.5f;
        } else {
            fp4_val = (1.0f + m * 0.5f) * (float)(1 << (e - 1));
        }
        if (s) fp4_val = -fp4_val;

        // Decode block scale E4M3
        int block_idx = i / 16;
        __nv_fp8_storage_t scale_bits = scales[block_idx];
        __half_raw h = __nv_cvt_fp8_to_halfraw(scale_bits, __NV_E4M3);
        float block_scale = __half2float(*reinterpret_cast<__half*>(&h));

        expected += fp4_val * block_scale * tensor_scale;
    }

    int32_t *d_data;
    float *d_result;
    float h_result = 0.0f;

    // Pad to int32 alignment
    int padded_size = ((data_size + 3) / 4) * 4;
    cudaMalloc(&d_data, padded_size);
    cudaMalloc(&d_result, sizeof(float));
    cudaMemcpy(d_data, h_data, data_size, cudaMemcpyHostToDevice);
    cudaMemset(d_result, 0, sizeof(float));

    nvfp4_dequant_sum<<<1, 32>>>(d_data, d_result, N);
    cudaDeviceSynchronize();

    cudaMemcpy(&h_result, d_result, sizeof(float), cudaMemcpyDeviceToHost);
    capture_output(&h_result, sizeof(float));

    bool pass = (h_result == expected);
    printf("NVFP4 dequant sum: result=%.4f expected=%.4f — %s\n",
           h_result, expected, pass ? "PASS" : "FAIL");

    free(h_data);
    cudaFree(d_data); cudaFree(d_result);
    return pass ? 0 : 1;
}
