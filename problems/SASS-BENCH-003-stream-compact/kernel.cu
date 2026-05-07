/**
 * Stream compaction: filter positive elements using warp ballot + popcount.
 *
 * Launched with a single warp (32 threads). Each thread loads one int,
 * tests val > 0, uses __ballot_sync to find which threads pass, then
 * uses __popc for prefix-sum indexing into the compacted output.
 *
 * Complexity dimensions: control_flow_divergence, warp_primitives
 *
 * Usage: stream_compact <input.bin>
 *   input.bin: N little-endian int32 values followed by 4-byte int32 N
 */

#include <cstdio>
#include <cstdlib>
#include <cstring>
#include "../common_host.cuh"

__global__ void stream_compact_positive(const int *input, int *output, int *count, int n) {
    int tid = threadIdx.x;

    // Zero-initialize output slot
    output[tid] = 0;

    // Load input value
    int val = (tid < n) ? input[tid] : 0;

    // Predicate: keep positive values
    bool keep = (tid < n) && (val > 0);

    // Warp vote: which lanes pass the predicate?
    unsigned ballot = __ballot_sync(0xffffffff, keep);

    // Exclusive prefix popcount: count passing lanes below me
    unsigned mask_below = (1u << tid) - 1;
    int idx = __popc(ballot & mask_below);

    // Conditional write to compacted output
    if (keep) {
        output[idx] = val;
    }

    // Thread 0 writes the total count
    if (tid == 0) {
        *count = __popc(ballot);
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
    int N = (int)(fsize / sizeof(int)) - 1;
    int *h_input = (int *)malloc(N * sizeof(int));
    fread(h_input, sizeof(int), N, f);
    int n_check;
    fread(&n_check, sizeof(int), 1, f);
    fclose(f);

    if (n_check != N) {
        fprintf(stderr, "N mismatch: %d vs %d\n", N, n_check);
        return 1;
    }

    // Host reference: compact positive elements
    int h_expected_output[32] = {0};
    int h_expected_count = 0;
    for (int i = 0; i < N; i++) {
        if (h_input[i] > 0) {
            h_expected_output[h_expected_count++] = h_input[i];
        }
    }

    // GPU execution
    int *d_input, *d_output, *d_count;
    cudaMalloc(&d_input, N * sizeof(int));
    cudaMalloc(&d_output, 32 * sizeof(int));
    cudaMalloc(&d_count, sizeof(int));
    cudaMemcpy(d_input, h_input, N * sizeof(int), cudaMemcpyHostToDevice);

    stream_compact_positive<<<1, 32>>>(d_input, d_output, d_count, N);
    cudaDeviceSynchronize();

    int h_output[32] = {0};
    int h_count = 0;
    cudaMemcpy(h_output, d_output, 32 * sizeof(int), cudaMemcpyDeviceToHost);
    capture_output(h_output, 32 * sizeof(int));
    cudaMemcpy(&h_count, d_count, sizeof(int), cudaMemcpyDeviceToHost);
    capture_output(&h_count, sizeof(int));

    // Verify count
    bool pass = (h_count == h_expected_count);
    // Verify compacted elements
    for (int i = 0; i < h_expected_count && pass; i++) {
        if (h_output[i] != h_expected_output[i]) pass = false;
    }

    printf("Count: %d (expected %d), Output match: %s — %s\n",
           h_count, h_expected_count,
           pass ? "yes" : "no",
           pass ? "PASS" : "FAIL");

    free(h_input);
    cudaFree(d_input);
    cudaFree(d_output);
    cudaFree(d_count);

    return pass ? 0 : 1;
}
