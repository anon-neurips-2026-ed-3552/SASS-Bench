/**
 * TMA bulk copy + reduction.
 *
 * 256 threads (8 warps), single CTA. Uses Tensor Memory Accelerator
 * for bulk async copy from global to shared memory, then reduces
 * in shared memory.
 *
 * Phase 1: Thread 0 issues TMA bulk load (cp.async.bulk.tensor)
 *          via inline PTX. All threads wait on mbarrier.
 * Phase 2: Tree reduction in shared memory (same as 002-block-reduce).
 *
 * Tests: TMA instructions (UTMALDG), mbarrier for TMA completion,
 *        async copy semantics. The current checked checkpoints are all
 *        deterministic post-wait states.
 *
 * Complexity dimensions: shared_memory, multi_warp_coordination,
 *                        tma_async_copy, mbarrier
 *
 * Usage: kernel <input.bin>
 *   input.bin: 256 int32 values + int32 N trailer
 */

#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <cuda.h>
#include <cuda_runtime.h>
#include "../common_host.cuh"

// TMA descriptor creation requires the driver API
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

__global__ void tma_reduce(const __grid_constant__ CUtensorMap tma_desc,
                           int *output, int n) {
    __shared__ alignas(128) int tile[256];
    __shared__ alignas(8) uint64_t mbar;

    int tid = threadIdx.x;

    // Initialize mbarrier
    if (tid == 0) {
        asm volatile("mbarrier.init.shared.b64 [%0], %1;"
                     :: "r"((unsigned)__cvta_generic_to_shared(&mbar)),
                        "r"(1));

        // Issue TMA bulk load: global → shared
        asm volatile(
            "cp.async.bulk.tensor.1d.shared::cluster.global.mbarrier::complete_tx::bytes"
            " [%0], [%1, {%2}], [%3];"
            :: "r"((unsigned)__cvta_generic_to_shared(tile)),
               "l"(&tma_desc),
               "r"(0),
               "r"((unsigned)__cvta_generic_to_shared(&mbar))
            : "memory");
    }
    __syncthreads();

    // All threads wait for TMA completion
    if (tid == 0) {
        // Expect n*4 bytes
        asm volatile("mbarrier.arrive.expect_tx.shared.b64 _, [%0], %1;"
                     :: "r"((unsigned)__cvta_generic_to_shared(&mbar)),
                        "r"(n * 4));
    }

    // Wait on mbarrier
    uint32_t phase = 0;
    asm volatile(
        "{\n\t"
        ".reg .pred P;\n\t"
        "WAIT_LOOP:\n\t"
        "mbarrier.try_wait.parity.shared.b64 P, [%0], %1;\n\t"
        "@!P bra WAIT_LOOP;\n\t"
        "}"
        :: "r"((unsigned)__cvta_generic_to_shared(&mbar)),
           "r"(phase));

    // Phase 2: tree reduction (same pattern as 002-block-reduce)
    for (int stride = n / 2; stride > 0; stride >>= 1) {
        if (tid < stride) {
            tile[tid] += tile[tid + stride];
        }
        __syncthreads();
    }

    if (tid == 0) {
        *output = tile[0];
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

    int N = (int)((fsize - sizeof(int)) / sizeof(int));
    if (N_trailer != N) {
        fprintf(stderr, "N mismatch: %d vs %d\n", N, N_trailer);
        return 1;
    }

    int *h_data = (int *)malloc(N * sizeof(int));
    fread(h_data, sizeof(int), N, f);
    fclose(f);

    // Host reference
    long long expected = 0;
    for (int i = 0; i < N; i++) expected += h_data[i];

    // Create TMA descriptor
    int *d_data;
    cudaMalloc(&d_data, N * sizeof(int));
    cudaMemcpy(d_data, h_data, N * sizeof(int), cudaMemcpyHostToDevice);

    CUtensorMap tma_desc;
    uint64_t globalDim[1] = {(uint64_t)N};
    uint64_t globalStrides[1] = {sizeof(int)};  // element stride in bytes
    uint32_t boxDim[1] = {(uint32_t)N};
    uint32_t elementStrides[1] = {1};

    CUresult res = cuTensorMapEncodeTiled(
        &tma_desc,
        CU_TENSOR_MAP_DATA_TYPE_INT32,
        1,  // rank
        d_data,
        globalDim,
        globalStrides,
        boxDim,
        elementStrides,
        CU_TENSOR_MAP_INTERLEAVE_NONE,
        CU_TENSOR_MAP_SWIZZLE_NONE,
        CU_TENSOR_MAP_L2_PROMOTION_NONE,
        CU_TENSOR_MAP_FLOAT_OOB_FILL_NONE
    );

    if (res != CUDA_SUCCESS) {
        fprintf(stderr, "cuTensorMapEncodeTiled failed: %d\n", (int)res);
        return 1;
    }

    int *d_output;
    int h_output = 0;
    cudaMalloc(&d_output, sizeof(int));
    cudaMemset(d_output, 0, sizeof(int));

    tma_reduce<<<1, 256>>>(tma_desc, d_output, N);
    cudaDeviceSynchronize();

    cudaError_t err = cudaGetLastError();
    if (err != cudaSuccess) {
        fprintf(stderr, "Kernel error: %s\n", cudaGetErrorString(err));
        return 1;
    }

    cudaMemcpy(&h_output, d_output, sizeof(int), cudaMemcpyDeviceToHost);
    capture_output(&h_output, sizeof(int));

    bool pass = (h_output == (int)expected);
    printf("TMA reduce: %d (expected %lld) — %s\n",
           h_output, expected, pass ? "PASS" : "FAIL");

    free(h_data);
    cudaFree(d_data); cudaFree(d_output);
    return pass ? 0 : 1;
}
