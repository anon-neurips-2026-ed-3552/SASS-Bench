/**
 * Inclusive prefix scan: warp-level SHFL.UP scan + shared-memory cross-warp scan.
 *
 * 256 threads (8 warps), single CTA.
 * Phase 1: Warp-level inclusive scan via __shfl_up_sync (5 steps per warp).
 * Phase 2: Last lane of each warp writes partial sum to shared memory.
 * Phase 3: Warp 0 scans the 8 warp sums via __shfl_up_sync.
 * Phase 4: Each thread adds its predecessor warp's prefix.
 *
 * Complexity dimensions: shared_memory, warp_primitives, multi_warp_coordination
 *
 * Usage: kernel <input.bin>
 *   input.bin: N little-endian int32 values followed by int32 N trailer
 */

#include <cstdio>
#include <cstdlib>
#include <cstring>
#include "../common_host.cuh"

__global__ void inclusive_scan(const int *input, int *output, int n) {
    __shared__ int warp_sums[8];
    int tid = threadIdx.x;
    int warp_id = tid >> 5;     // tid / 32
    int lane_id = tid & 31;    // tid % 32

    // Load input
    int val = (tid < n) ? input[tid] : 0;

    // Phase 1: Warp-level inclusive scan via SHFL.UP
    int recv;
    recv = __shfl_up_sync(0xffffffff, val, 1);
    if (lane_id >= 1) val += recv;
    recv = __shfl_up_sync(0xffffffff, val, 2);
    if (lane_id >= 2) val += recv;
    recv = __shfl_up_sync(0xffffffff, val, 4);
    if (lane_id >= 4) val += recv;
    recv = __shfl_up_sync(0xffffffff, val, 8);
    if (lane_id >= 8) val += recv;
    recv = __shfl_up_sync(0xffffffff, val, 16);
    if (lane_id >= 16) val += recv;

    // Phase 2: Last lane writes warp total to shared memory
    if (lane_id == 31) {
        warp_sums[warp_id] = val;
    }
    __syncthreads();

    // Phase 3: Warp 0 scans the 8 warp sums
    if (warp_id == 0 && lane_id < 8) {
        int ws = warp_sums[lane_id];
        int r;
        r = __shfl_up_sync(0xff, ws, 1);
        if (lane_id >= 1) ws += r;
        r = __shfl_up_sync(0xff, ws, 2);
        if (lane_id >= 2) ws += r;
        r = __shfl_up_sync(0xff, ws, 4);
        if (lane_id >= 4) ws += r;
        warp_sums[lane_id] = ws;
    }
    __syncthreads();

    // Phase 4: Add predecessor warp's prefix
    if (warp_id > 0) {
        val += warp_sums[warp_id - 1];
    }

    // Write output
    if (tid < n) {
        output[tid] = val;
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

    int *h_input = (int *)malloc(N * sizeof(int));
    fread(h_input, sizeof(int), N, f);
    fclose(f);

    // Host reference: inclusive prefix sum
    int *h_expected = (int *)malloc(N * sizeof(int));
    h_expected[0] = h_input[0];
    for (int i = 1; i < N; i++) {
        h_expected[i] = h_expected[i - 1] + h_input[i];
    }

    int *d_input, *d_output;
    int *h_output = (int *)malloc(N * sizeof(int));
    cudaMalloc(&d_input, N * sizeof(int));
    cudaMalloc(&d_output, N * sizeof(int));
    cudaMemcpy(d_input, h_input, N * sizeof(int), cudaMemcpyHostToDevice);
    cudaMemset(d_output, 0, N * sizeof(int));

    inclusive_scan<<<1, 256>>>(d_input, d_output, N);
    cudaDeviceSynchronize();

    cudaMemcpy(h_output, d_output, N * sizeof(int), cudaMemcpyDeviceToHost);
    capture_output(h_output, N * sizeof(int));

    bool pass = (memcmp(h_output, h_expected, N * sizeof(int)) == 0);
    printf("Prefix scan: first=[%d,%d,%d,%d] last=%d — %s\n",
           h_output[0], h_output[1], h_output[2], h_output[3],
           h_output[N - 1], pass ? "PASS" : "FAIL");

    if (!pass) {
        for (int i = 0; i < N; i++) {
            if (h_output[i] != h_expected[i]) {
                printf("First mismatch at [%d]: got %d, expected %d\n",
                       i, h_output[i], h_expected[i]);
                break;
            }
        }
    }

    free(h_input);
    free(h_expected);
    free(h_output);
    cudaFree(d_input);
    cudaFree(d_output);

    return pass ? 0 : 1;
}
