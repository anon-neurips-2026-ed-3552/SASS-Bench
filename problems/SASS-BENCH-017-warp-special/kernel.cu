/**
 * Warp-specialized producer-consumer with repeated barrier phases.
 *
 * 160 threads (5 warps), single CTA.
 * - Warp 0 (producer): loads one 128-element tile from global memory into
 *   shared memory, then synchronizes with the consumer warps.
 * - Warps 1-4 (consumers): wait for the tile, reduce their 32-element
 *   slice, then wait again so the producer can safely overwrite the tile.
 * The sequence repeats for two tiles, creating two distinct barrier phases.
 *
 * Tests: repeated block barrier phases, warp-role specialization, and
 *        warp divergence via warp_id-based branching.
 *
 * Complexity dimensions: shared_memory, multi_warp_coordination,
 *                        control_flow_divergence
 *
 * Usage: kernel <input.bin>
 *   input.bin: 256 int32 values + int32 N trailer
 */

#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <cuda/barrier>
#include <cooperative_groups.h>
#include "../common_host.cuh"

namespace cg = cooperative_groups;

__global__ void warp_specialized(const int *data, int *output, int n) {
    __shared__ int tile[128];
    __shared__ cuda::barrier<cuda::thread_scope_block> bar;

    int tid = threadIdx.x;
    int warp_id = tid >> 5;
    int lane_id = tid & 31;

    if (tid == 0) {
        init(&bar, blockDim.x);
    }
    __syncthreads();

    int acc = 0;
    constexpr int TILE_ELEMS = 128;

    for (int tile_idx = 0; tile_idx < 2; tile_idx++) {
        int tile_base = tile_idx * TILE_ELEMS;

        if (warp_id == 0) {
            for (int i = lane_id; i < TILE_ELEMS && tile_base + i < n; i += 32) {
                tile[i] = data[tile_base + i];
            }
        }

        bar.arrive_and_wait();

        if (warp_id > 0 && warp_id < 5) {
            int slice_start = (warp_id - 1) * 32;
            int val = tile[slice_start + lane_id];

            val += __shfl_xor_sync(0xffffffff, val, 16);
            val += __shfl_xor_sync(0xffffffff, val, 8);
            val += __shfl_xor_sync(0xffffffff, val, 4);
            val += __shfl_xor_sync(0xffffffff, val, 2);
            val += __shfl_xor_sync(0xffffffff, val, 1);

            if (lane_id == 0) {
                acc += val;
            }
        }

        bar.arrive_and_wait();
    }

    if (warp_id > 0 && warp_id < 5 && lane_id == 0) {
        output[warp_id - 1] = acc;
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

    // Host reference: 4 consumer warps accumulate their slice across 2 tiles
    int h_expected[4] = {0};
    for (int tile_idx = 0; tile_idx < 2; tile_idx++) {
        int tile_base = tile_idx * 128;
        for (int w = 0; w < 4; w++) {
            for (int i = 0; i < 32; i++) {
                int idx = tile_base + w * 32 + i;
                if (idx < N) h_expected[w] += h_data[idx];
            }
        }
    }

    int *d_data, *d_output;
    int h_output[4] = {0};
    cudaMalloc(&d_data, N * sizeof(int));
    cudaMalloc(&d_output, 4 * sizeof(int));
    cudaMemcpy(d_data, h_data, N * sizeof(int), cudaMemcpyHostToDevice);
    cudaMemset(d_output, 0, 4 * sizeof(int));

    warp_specialized<<<1, 160>>>(d_data, d_output, N);
    cudaDeviceSynchronize();

    cudaMemcpy(h_output, d_output, 4 * sizeof(int), cudaMemcpyDeviceToHost);
    capture_output(h_output, 4 * sizeof(int));

    bool pass = (memcmp(h_output, h_expected, 4 * sizeof(int)) == 0);
    printf("Warp-specialized: [%d,%d,%d,%d] — %s\n",
           h_output[0], h_output[1], h_output[2], h_output[3],
           pass ? "PASS" : "FAIL");

    free(h_data);
    cudaFree(d_data); cudaFree(d_output);
    return pass ? 0 : 1;
}
