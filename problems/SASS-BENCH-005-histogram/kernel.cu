/**
 * Shared-memory histogram with atomic accumulation.
 *
 * 256 threads (8 warps) compute a 16-bin histogram of input data.
 * Phase 1: Zero shared bins (first 16 threads).
 * Phase 2: Each thread computes bin = data[tid] % num_bins,
 *          then atomicAdd(&local_bins[bin], 1).
 * Phase 3: First 16 threads write shared bins to global output.
 *
 * Complexity dimensions: shared_memory, multi_warp_coordination, control_flow_divergence
 *
 * Usage: histogram <input.bin>
 *   input.bin: N little-endian int32 values + int32 N + int32 num_bins
 */

#include <cstdio>
#include <cstdlib>
#include <cstring>
#include "../common_host.cuh"

__global__ void histogram_smem(const int *data, int *bins, int n, int num_bins) {
    __shared__ int local_bins[16];
    int tid = threadIdx.x;

    // Phase 1: Zero shared bins
    if (tid < num_bins) {
        local_bins[tid] = 0;
    }
    __syncthreads();

    // Phase 2: Bin data via shared-memory atomicAdd
    if (tid < n) {
        int val = data[tid];
        int bin = val % num_bins;
        atomicAdd(&local_bins[bin], 1);
    }
    __syncthreads();

    // Phase 3: Write results to global output
    if (tid < num_bins) {
        bins[tid] = local_bins[tid];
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

    // Binary format: N int32 values + int32 N + int32 num_bins
    int trailer[2];
    fseek(f, fsize - 2 * sizeof(int), SEEK_SET);
    fread(trailer, sizeof(int), 2, f);
    int N = trailer[0];
    int num_bins = trailer[1];
    fseek(f, 0, SEEK_SET);

    int *h_data = (int *)malloc(N * sizeof(int));
    fread(h_data, sizeof(int), N, f);
    fclose(f);

    // Host reference: histogram
    int h_expected[16] = {0};
    for (int i = 0; i < N; i++) {
        int bin = h_data[i] % num_bins;
        h_expected[bin]++;
    }

    int *d_data, *d_bins;
    int h_bins[16] = {0};
    cudaMalloc(&d_data, N * sizeof(int));
    cudaMalloc(&d_bins, num_bins * sizeof(int));
    cudaMemcpy(d_data, h_data, N * sizeof(int), cudaMemcpyHostToDevice);
    cudaMemset(d_bins, 0, num_bins * sizeof(int));

    histogram_smem<<<1, 256>>>(d_data, d_bins, N, num_bins);
    cudaDeviceSynchronize();

    cudaMemcpy(h_bins, d_bins, num_bins * sizeof(int), cudaMemcpyDeviceToHost);
    capture_output(h_bins, num_bins * sizeof(int));

    bool pass = (memcmp(h_bins, h_expected, num_bins * sizeof(int)) == 0);
    printf("Histogram: [");
    for (int i = 0; i < num_bins; i++) {
        if (i > 0) printf(", ");
        printf("%d", h_bins[i]);
    }
    printf("] — %s\n", pass ? "PASS" : "FAIL");

    if (!pass) {
        printf("Expected: [");
        for (int i = 0; i < num_bins; i++) {
            if (i > 0) printf(", ");
            printf("%d", h_expected[i]);
        }
        printf("]\n");
    }

    free(h_data);
    cudaFree(d_data);
    cudaFree(d_bins);

    return pass ? 0 : 1;
}
