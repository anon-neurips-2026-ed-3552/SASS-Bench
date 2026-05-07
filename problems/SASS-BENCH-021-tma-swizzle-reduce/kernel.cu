/**
 * TMA 2D bulk copy with 128B shared-memory swizzle.
 *
 * Loads an 8x32 int32 tile from global memory to shared memory using
 * cp.async.bulk.tensor.2d with CU_TENSOR_MAP_SWIZZLE_128B. Threads then
 * perform two disjoint read groups from each row using linear shared-memory
 * addresses. The observed values depend on the swizzled shared-memory layout.
 *
 * For this exact tile shape and datatype on the local SM120 target, a linear
 * read at (row, col) observes source element (row, col ^ (row << 2)).
 *
 * Usage: kernel <input.bin>
 *   input.bin: 256 int32 values + int32 N trailer
 */

#include <cstdio>
#include <cstdlib>
#include <cuda.h>
#include <cuda_runtime.h>
#include "../common_host.cuh"

static constexpr int kRows = 8;
static constexpr int kCols = 32;
static constexpr int kElems = kRows * kCols;
static constexpr int kOutElems = kRows * 2;

extern "C" CUresult cuTensorMapEncodeTiled(
    CUtensorMap *tensorMap,
    CUtensorMapDataType tensorDataType,
    cuuint32_t tensorRank,
    void *globalAddress,
    const cuuint64_t *globalDim,
    const cuuint64_t *globalStrides,
    const cuuint32_t *boxDim,
    const cuuint32_t *elementStrides,
    CUtensorMapInterleave interleave,
    CUtensorMapSwizzle swizzle,
    CUtensorMapL2promotion l2Promotion,
    CUtensorMapFloatOOBfill oobFill);

__global__ void tma_swizzle_rows(const __grid_constant__ CUtensorMap tma_desc,
                                 int *output, int n) {
    __shared__ alignas(128) int tile[kElems];
    __shared__ alignas(8) unsigned long long mbar;

    int tid = threadIdx.x;

    if (tid == 0) {
        asm volatile("mbarrier.init.shared.b64 [%0], %1;"
                     :: "r"((unsigned)__cvta_generic_to_shared(&mbar)),
                        "r"(1));

        asm volatile(
            "cp.async.bulk.tensor.2d.shared::cluster.global.mbarrier::complete_tx::bytes"
            " [%0], [%1, {%2, %3}], [%4];"
            :: "r"((unsigned)__cvta_generic_to_shared(tile)),
               "l"(&tma_desc),
               "r"(0),
               "r"(0),
               "r"((unsigned)__cvta_generic_to_shared(&mbar))
            : "memory");
    }
    __syncthreads();

    if (tid == 0) {
        asm volatile("mbarrier.arrive.expect_tx.shared.b64 _, [%0], %1;"
                     :: "r"((unsigned)__cvta_generic_to_shared(&mbar)),
                        "r"(n * (int)sizeof(int)));
    }

    unsigned phase = 0;
    asm volatile(
        "{\n\t"
        ".reg .pred P;\n\t"
        "WAIT_LOOP:\n\t"
        "mbarrier.try_wait.parity.shared.b64 P, [%0], %1;\n\t"
        "@!P bra WAIT_LOOP;\n\t"
        "}"
        :: "r"((unsigned)__cvta_generic_to_shared(&mbar)),
           "r"(phase));

    if (tid < kRows) {
        int base = tid * kCols;

        int a0 = tile[base + 1];
        int a1 = tile[base + 6];
        int a2 = tile[base + 11];
        int a3 = tile[base + 12];

        int b0 = tile[base + 4];
        int b1 = tile[base + 9];
        int b2 = tile[base + 18];
        int b3 = tile[base + 23];

        output[tid] = a0 + a1 + a2 + a3;
        output[tid + kRows] = b0 + b1 + b2 + b3;
    }
}

static int expected_linear_value(const int *data, int row, int col) {
    return data[row * kCols + (col ^ (row << 2))];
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

    int n_trailer = 0;
    fseek(f, fsize - (long)sizeof(int), SEEK_SET);
    fread(&n_trailer, sizeof(int), 1, f);
    fseek(f, 0, SEEK_SET);

    int n = (int)((fsize - (long)sizeof(int)) / (long)sizeof(int));
    if (n_trailer != n) {
        fprintf(stderr, "N mismatch: %d vs %d\n", n, n_trailer);
        fclose(f);
        return 1;
    }
    if (n != kElems) {
        fprintf(stderr, "Expected %d elements, got %d\n", kElems, n);
        fclose(f);
        return 1;
    }

    int *h_data = (int *)malloc(n * sizeof(int));
    fread(h_data, sizeof(int), n, f);
    fclose(f);

    int expected[kOutElems];
    const int group_a[4] = {1, 6, 11, 12};
    const int group_b[4] = {4, 9, 18, 23};
    for (int row = 0; row < kRows; ++row) {
        expected[row] = 0;
        expected[row + kRows] = 0;
        for (int i = 0; i < 4; ++i) {
            expected[row] += expected_linear_value(h_data, row, group_a[i]);
            expected[row + kRows] += expected_linear_value(h_data, row, group_b[i]);
        }
    }

    int *d_data = nullptr;
    int *d_output = nullptr;
    cudaMalloc(&d_data, n * sizeof(int));
    cudaMalloc(&d_output, kOutElems * sizeof(int));
    cudaMemcpy(d_data, h_data, n * sizeof(int), cudaMemcpyHostToDevice);
    cudaMemset(d_output, 0, kOutElems * sizeof(int));

    CUtensorMap tma_desc{};
    uint64_t global_dim[2] = {(uint64_t)kCols, (uint64_t)kRows};
    uint64_t global_strides[1] = {(uint64_t)(kCols * (int)sizeof(int))};
    uint32_t box_dim[2] = {(uint32_t)kCols, (uint32_t)kRows};
    uint32_t element_strides[2] = {1, 1};

    CUresult res = cuTensorMapEncodeTiled(
        &tma_desc,
        CU_TENSOR_MAP_DATA_TYPE_INT32,
        2,
        d_data,
        global_dim,
        global_strides,
        box_dim,
        element_strides,
        CU_TENSOR_MAP_INTERLEAVE_NONE,
        CU_TENSOR_MAP_SWIZZLE_128B,
        CU_TENSOR_MAP_L2_PROMOTION_NONE,
        CU_TENSOR_MAP_FLOAT_OOB_FILL_NONE);
    if (res != CUDA_SUCCESS) {
        fprintf(stderr, "cuTensorMapEncodeTiled failed: %d\n", (int)res);
        free(h_data);
        cudaFree(d_data);
        cudaFree(d_output);
        return 1;
    }

    tma_swizzle_rows<<<1, 32>>>(tma_desc, d_output, n);
    cudaDeviceSynchronize();

    cudaError_t err = cudaGetLastError();
    if (err != cudaSuccess) {
        fprintf(stderr, "Kernel error: %s\n", cudaGetErrorString(err));
        free(h_data);
        cudaFree(d_data);
        cudaFree(d_output);
        return 1;
    }

    int actual[kOutElems];
    cudaMemcpy(actual, d_output, kOutElems * sizeof(int), cudaMemcpyDeviceToHost);
    capture_output(actual, kOutElems * sizeof(int));

    bool pass = true;
    for (int i = 0; i < kOutElems; ++i) {
        if (actual[i] != expected[i]) {
            pass = false;
        }
    }

    printf("TMA swizzle groups:");
    for (int i = 0; i < kOutElems; ++i) {
        printf(" %d", actual[i]);
    }
    printf(" — %s\n", pass ? "PASS" : "FAIL");

    free(h_data);
    cudaFree(d_data);
    cudaFree(d_output);
    return pass ? 0 : 1;
}
