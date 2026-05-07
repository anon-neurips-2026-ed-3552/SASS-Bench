/**
 * Multi-CTA grid-stride histogram for large inputs.
 *
 * 4 CTAs × 256 threads. Each CTA accumulates a shared-memory local
 * histogram using a grid-stride loop, then merges its 16 local bins
 * into the final global histogram with global atomics.
 *
 * Phase 1: Zero shared bins.
 * Phase 2: Grid-stride loop — each CTA bins multiple elements.
 * Phase 3: Merge shared bins into the final global output.
 *
 * Complexity dimensions: shared_memory, multi_warp_coordination,
 *                        control_flow_divergence, grid_stride_loop,
 *                        multi_cta
 *
 * Usage: kernel <input.bin>
 *   input.bin: N little-endian int32 values + int32 N + int32 num_bins
 */

#include <cstdio>
#include <cstdlib>
#include <cstring>
#include "../common_host.cuh"

__global__ void histogram_large(const int *data, int *bins, int n, int num_bins) {
    __shared__ int local_bins[16];
    int tid = threadIdx.x;
    int global_tid = blockIdx.x * blockDim.x + tid;
    int stride = blockDim.x * gridDim.x;

    // Phase 1: Zero shared bins
    if (tid < num_bins) {
        local_bins[tid] = 0;
    }
    __syncthreads();

    // Phase 2: Grid-stride loop — each CTA covers a disjoint lane offset
    for (int i = global_tid; i < n; i += stride) {
        int val = data[i];
        int bin = val % num_bins;
        atomicAdd(&local_bins[bin], 1);
    }
    __syncthreads();

    // Phase 3: Merge local bins into the final global histogram
    if (tid < num_bins) {
        atomicAdd(&bins[tid], local_bins[tid]);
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

    int trailer[2];
    fseek(f, fsize - 2 * sizeof(int), SEEK_SET);
    fread(trailer, sizeof(int), 2, f);
    int N = trailer[0];
    int num_bins = trailer[1];
    fseek(f, 0, SEEK_SET);

    int *h_data = (int *)malloc(N * sizeof(int));
    fread(h_data, sizeof(int), N, f);
    fclose(f);

    // Host reference
    int h_expected[16] = {0};
    for (int i = 0; i < N; i++) {
        h_expected[h_data[i] % num_bins]++;
    }

    int *d_data, *d_bins;
    int h_bins[16] = {0};
    cudaMalloc(&d_data, N * sizeof(int));
    cudaMalloc(&d_bins, num_bins * sizeof(int));
    cudaMemcpy(d_data, h_data, N * sizeof(int), cudaMemcpyHostToDevice);
    cudaMemset(d_bins, 0, num_bins * sizeof(int));

    histogram_large<<<4, 256>>>(d_data, d_bins, N, num_bins);
    cudaDeviceSynchronize();

    cudaMemcpy(h_bins, d_bins, num_bins * sizeof(int), cudaMemcpyDeviceToHost);
    capture_output(h_bins, num_bins * sizeof(int));

    bool pass = (memcmp(h_bins, h_expected, num_bins * sizeof(int)) == 0);
    printf("Histogram-large: n=%d [", N);
    for (int i = 0; i < num_bins; i++) {
        if (i > 0) printf(", ");
        printf("%d", h_bins[i]);
    }
    printf("] — %s\n", pass ? "PASS" : "FAIL");

    free(h_data);
    cudaFree(d_data);
    cudaFree(d_bins);
    return pass ? 0 : 1;
}
