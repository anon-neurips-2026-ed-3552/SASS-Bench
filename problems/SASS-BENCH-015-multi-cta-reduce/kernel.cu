/**
 * Two-stage reduction across 2 CTAs with cross-CTA finalize.
 *
 * Grid = [2,1,1], Block = [256,1,1]. Each CTA reduces its 256-element
 * slice of the input array via tree reduction in shared memory.
 * CTA 0 processes data[0..255], CTA 1 processes data[256..511].
 * Each CTA writes its partial sum to global memory and increments a
 * readiness counter. CTA 0 then waits for both partials and writes the
 * final total.
 *
 * Same SASS, different CTAs, different data → different register values.
 * This also exercises deterministic CTA-to-CTA coordination through
 * global memory and a readiness counter.
 *
 * Complexity dimensions: shared_memory, multi_warp_coordination, multi_cta,
 *                        global_memory_synchronization
 *
 * Usage: kernel <input.bin>
 *   input.bin: 512 int32 values + int32 N trailer
 */

#include <cstdio>
#include <cstdlib>
#include <cstring>
#include "../common_host.cuh"

__global__ void partitioned_reduce(
    const int *data, int *partials, int *total, int *ready, int n
) {
    __shared__ int s_data[256];
    int tid = threadIdx.x;
    int global_idx = blockIdx.x * blockDim.x + tid;

    // Load slice into shared memory
    s_data[tid] = (global_idx < n) ? data[global_idx] : 0;
    __syncthreads();

    // Tree reduction in shared memory
    for (int stride = 128; stride > 0; stride >>= 1) {
        if (tid < stride) {
            s_data[tid] += s_data[tid + stride];
        }
        __syncthreads();
    }

    // Thread 0 writes the CTA partial and participates in the finalize phase.
    if (tid == 0) {
        partials[blockIdx.x] = s_data[0];
        __threadfence();
        atomicAdd(ready, 1);

        if (blockIdx.x == 0) {
            while (atomicAdd(ready, 0) < gridDim.x) {
            }
            __threadfence();
            total[0] = partials[0] + partials[1];
        }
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

    int num_ctas = 2;
    int per_cta = N / num_ctas;

    // Host reference: partial sums per CTA and final total
    int h_expected[2] = {0, 0};
    for (int c = 0; c < num_ctas; c++) {
        for (int i = 0; i < per_cta; i++) {
            h_expected[c] += h_data[c * per_cta + i];
        }
    }
    int h_expected_total = h_expected[0] + h_expected[1];

    int *d_data, *d_partials, *d_total, *d_ready;
    int h_partials[2] = {0, 0};
    int h_total = 0;
    cudaMalloc(&d_data, N * sizeof(int));
    cudaMalloc(&d_partials, num_ctas * sizeof(int));
    cudaMalloc(&d_total, sizeof(int));
    cudaMalloc(&d_ready, sizeof(int));
    cudaMemcpy(d_data, h_data, N * sizeof(int), cudaMemcpyHostToDevice);
    cudaMemset(d_partials, 0, num_ctas * sizeof(int));
    cudaMemset(d_total, 0, sizeof(int));
    cudaMemset(d_ready, 0, sizeof(int));

    partitioned_reduce<<<num_ctas, 256>>>(d_data, d_partials, d_total, d_ready, N);
    cudaDeviceSynchronize();

    cudaMemcpy(h_partials, d_partials, num_ctas * sizeof(int), cudaMemcpyDeviceToHost);
    capture_output(h_partials, num_ctas * sizeof(int));
    cudaMemcpy(&h_total, d_total, sizeof(int), cudaMemcpyDeviceToHost);
    capture_output(&h_total, sizeof(int));

    bool pass = (
        h_partials[0] == h_expected[0] &&
        h_partials[1] == h_expected[1] &&
        h_total == h_expected_total
    );
    printf("Partitioned reduce: partials=[%d, %d] total=%d (expected [%d, %d] total=%d) — %s\n",
           h_partials[0], h_partials[1], h_total, h_expected[0], h_expected[1], h_expected_total,
           pass ? "PASS" : "FAIL");

    free(h_data);
    cudaFree(d_data);
    cudaFree(d_partials);
    cudaFree(d_total);
    cudaFree(d_ready);
    return pass ? 0 : 1;
}
