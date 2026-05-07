/**
 * Bitonic sort of key-value pairs in shared memory.
 *
 * 256 threads (8 warps), single CTA. Sorts 256 int32 keys in ascending
 * order while tracking original indices as values. The key-value pair
 * tracking doubles live register count (keys + values + partners + flags).
 *
 * Uses a standard bitonic merge network: log2(256)=8 major stages,
 * each with decreasing comparison distances. Every comparison-swap
 * step requires BAR.SYNC and involves direction-dependent branching.
 *
 * Complexity dimensions: shared_memory, control_flow_divergence, register_pressure
 *
 * Usage: kernel <input.bin>
 *   input.bin: N little-endian int32 values followed by int32 N trailer
 */

#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <algorithm>
#include "../common_host.cuh"

__global__ void bitonic_sort_kv(const int *data, int *keys_out, int *vals_out, int n) {
    __shared__ int s_keys[256];
    __shared__ int s_vals[256];
    int tid = threadIdx.x;

    // Load keys; values are original indices
    s_keys[tid] = (tid < n) ? data[tid] : 0x7FFFFFFF;
    s_vals[tid] = tid;
    __syncthreads();

    // Bitonic sort network: 8 major stages for 256 elements
    for (int k = 2; k <= 256; k <<= 1) {
        for (int j = k >> 1; j > 0; j >>= 1) {
            int partner = tid ^ j;
            int my_key = s_keys[tid];
            int my_val = s_vals[tid];
            int partner_key = s_keys[partner];
            int partner_val = s_vals[partner];
            __syncthreads();

            // Direction: ascending if bit log2(k) of tid is 0
            bool ascending = ((tid & k) == 0);
            // Lower thread of the pair (tid & j == 0) takes min in ascending
            bool lower = ((tid & j) == 0);
            bool want_min = (lower == ascending);

            if (want_min) {
                // Keep the smaller key
                if (my_key > partner_key) {
                    s_keys[tid] = partner_key;
                    s_vals[tid] = partner_val;
                } else {
                    s_keys[tid] = my_key;
                    s_vals[tid] = my_val;
                }
            } else {
                // Keep the larger key
                if (my_key < partner_key) {
                    s_keys[tid] = partner_key;
                    s_vals[tid] = partner_val;
                } else {
                    s_keys[tid] = my_key;
                    s_vals[tid] = my_val;
                }
            }
            __syncthreads();
        }
    }

    // Write sorted keys and corresponding original indices
    if (tid < n) {
        keys_out[tid] = s_keys[tid];
        vals_out[tid] = s_vals[tid];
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

    // Binary format: N int32 values + int32 N trailer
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

    // Host reference: sort with index tracking
    std::pair<int, int> *pairs = new std::pair<int, int>[N];
    for (int i = 0; i < N; i++) {
        pairs[i] = {h_data[i], i};
    }
    std::sort(pairs, pairs + N, [](const auto &a, const auto &b) {
        return a.first < b.first;
    });
    int *h_expected_keys = (int *)malloc(N * sizeof(int));
    int *h_expected_vals = (int *)malloc(N * sizeof(int));
    for (int i = 0; i < N; i++) {
        h_expected_keys[i] = pairs[i].first;
        h_expected_vals[i] = pairs[i].second;
    }

    int *d_data, *d_keys, *d_vals;
    int *h_keys = (int *)malloc(N * sizeof(int));
    int *h_vals = (int *)malloc(N * sizeof(int));
    cudaMalloc(&d_data, N * sizeof(int));
    cudaMalloc(&d_keys, N * sizeof(int));
    cudaMalloc(&d_vals, N * sizeof(int));
    cudaMemcpy(d_data, h_data, N * sizeof(int), cudaMemcpyHostToDevice);

    bitonic_sort_kv<<<1, 256>>>(d_data, d_keys, d_vals, N);
    cudaDeviceSynchronize();

    cudaMemcpy(h_keys, d_keys, N * sizeof(int), cudaMemcpyDeviceToHost);
    capture_output(h_keys, N * sizeof(int));
    cudaMemcpy(h_vals, d_vals, N * sizeof(int), cudaMemcpyDeviceToHost);
    capture_output(h_vals, N * sizeof(int));

    bool pass = (memcmp(h_keys, h_expected_keys, N * sizeof(int)) == 0);
    // Note: values may differ for equal keys (stable vs unstable sort)
    // so we only check keys for correctness
    printf("Bitonic sort: [%d, %d, %d, ...] last=%d — %s\n",
           h_keys[0], h_keys[1], h_keys[2], h_keys[N - 1],
           pass ? "PASS" : "FAIL");

    if (!pass) {
        for (int i = 0; i < N; i++) {
            if (h_keys[i] != h_expected_keys[i]) {
                printf("First mismatch at [%d]: got %d, expected %d\n",
                       i, h_keys[i], h_expected_keys[i]);
                break;
            }
        }
    }

    free(h_data);
    free(h_expected_keys);
    free(h_expected_vals);
    free(h_keys);
    free(h_vals);
    delete[] pairs;
    cudaFree(d_data);
    cudaFree(d_keys);
    cudaFree(d_vals);

    return pass ? 0 : 1;
}
