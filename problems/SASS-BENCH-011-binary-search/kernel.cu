/**
 * Parallel binary search in shared memory with early exit.
 *
 * 256 threads (8 warps), single CTA. A sorted array of 256 int32
 * elements is loaded cooperatively into shared memory. Each thread
 * then binary-searches for its own target value.
 *
 * Threads that hit their target near the middle can break out early,
 * while misses and edge hits execute more iterations. This creates
 * true data-dependent loop trip counts within the CTA.
 *
 * Complexity dimensions: shared_memory, control_flow_divergence
 *
 * Usage: kernel <input.bin>
 *   input.bin: 256 sorted int32 + 256 target int32 + int32 n_sorted + int32 n_targets
 */

#include <cstdio>
#include <cstdlib>
#include <cstring>
#include "../common_host.cuh"

__global__ void binary_search(const int *data, int *results,
                              int n_sorted, int n_targets) {
    __shared__ int s_sorted[256];
    int tid = threadIdx.x;

    // Data layout: first n_sorted elements are sorted array,
    // next n_targets elements are target values.
    // Cooperatively load sorted array into shared memory
    if (tid < n_sorted) {
        s_sorted[tid] = data[tid];
    }
    __syncthreads();

    // Each thread binary-searches for its target
    if (tid < n_targets) {
        int target = data[n_sorted + tid];
        int lo = 0;
        int hi = n_sorted - 1;
        int found = -1;

        while (lo <= hi) {
            int mid = (lo + hi) >> 1;
            int val = s_sorted[mid];
            if (val == target) {
                found = mid;
                break;
            }
            if (val < target) {
                lo = mid + 1;
            } else {
                hi = mid - 1;
            }
        }

        results[tid] = found;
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

    // Binary format: n_sorted int32 + n_targets int32 + int32 n_sorted + int32 n_targets
    int trailer[2];
    fseek(f, fsize - 2 * sizeof(int), SEEK_SET);
    fread(trailer, sizeof(int), 2, f);
    int n_sorted = trailer[0];
    int n_targets = trailer[1];
    fseek(f, 0, SEEK_SET);

    int total = n_sorted + n_targets;
    int *h_data = (int *)malloc(total * sizeof(int));
    fread(h_data, sizeof(int), total, f);
    fclose(f);

    int *h_sorted = h_data;
    int *h_targets = h_data + n_sorted;

    // Host reference: binary search with early exit on exact hit
    int *h_expected = (int *)malloc(n_targets * sizeof(int));
    for (int i = 0; i < n_targets; i++) {
        int lo = 0, hi = n_sorted - 1;
        int found = -1;
        while (lo <= hi) {
            int mid = (lo + hi) / 2;
            if (h_sorted[mid] == h_targets[i]) {
                found = mid;
                break;
            }
            if (h_sorted[mid] < h_targets[i]) lo = mid + 1;
            else hi = mid - 1;
        }
        h_expected[i] = found;
    }

    int *d_data, *d_results;
    int *h_results = (int *)malloc(n_targets * sizeof(int));
    cudaMalloc(&d_data, total * sizeof(int));
    cudaMalloc(&d_results, n_targets * sizeof(int));
    cudaMemcpy(d_data, h_data, total * sizeof(int), cudaMemcpyHostToDevice);
    cudaMemset(d_results, 0xff, n_targets * sizeof(int));

    binary_search<<<1, 256>>>(d_data, d_results, n_sorted, n_targets);
    cudaDeviceSynchronize();

    cudaMemcpy(h_results, d_results, n_targets * sizeof(int), cudaMemcpyDeviceToHost);
    capture_output(h_results, n_targets * sizeof(int));

    bool pass = (memcmp(h_results, h_expected, n_targets * sizeof(int)) == 0);
    int hits = 0;
    for (int i = 0; i < n_targets; i++) if (h_results[i] >= 0) hits++;
    printf("Binary search: %d/%d found — %s\n", hits, n_targets, pass ? "PASS" : "FAIL");

    if (!pass) {
        for (int i = 0; i < n_targets; i++) {
            if (h_results[i] != h_expected[i]) {
                printf("First mismatch at [%d]: got %d, expected %d (target=%d)\n",
                       i, h_results[i], h_expected[i], h_targets[i]);
                break;
            }
        }
    }

    free(h_data); free(h_expected); free(h_results);
    cudaFree(d_data); cudaFree(d_results);
    return pass ? 0 : 1;
}
