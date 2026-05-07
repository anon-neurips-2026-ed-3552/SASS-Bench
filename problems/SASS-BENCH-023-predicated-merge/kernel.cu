/**
 * Single-warp predicated multi-path merge.
 *
 * Each lane loads one int32 and takes one of three data-dependent paths:
 *   1. negative inputs
 *   2. non-negative even inputs
 *   3. non-negative odd inputs
 *
 * The path-local result then flows into a common post-merge stage that uses
 * __shfl_xor_sync lane exchange plus lane-dependent integer arithmetic.
 *
 * Complexity dimensions: control_flow_divergence, warp_primitives, bit_manipulation
 *
 * Usage: kernel <input.bin>
 *   input.bin: 32 int32 values followed by int32 N
 */

#include <cstdio>
#include <cstdlib>
#include <cstring>
#include "../common_host.cuh"

__device__ __forceinline__ int clamp_high(int x, int limit, int delta) {
    return (x > limit) ? (x - delta) : x;
}

__device__ __forceinline__ int clamp_low(int x, int limit, int delta) {
    return (x < limit) ? (x + delta) : x;
}

__global__ void predicated_merge(const int *input, int *output, int n) {
    int lane = threadIdx.x;
    if (lane >= n) {
        return;
    }

    int x = input[lane];
    int v;

    if (x < 0) {
        int masked = (x ^ 0x5A5A5A5A) & 0x3FF;
        v = masked - lane * 7;
    } else if ((x & 1) == 0) {
        v = x * 3 + lane;
        v = clamp_high(v, 900, 257);
    } else {
        v = -x + (lane << 3) + 17;
        v = clamp_low(v, -300, 111);
    }

    int peer = __shfl_xor_sync(0xFFFFFFFFu, v, 1);
    int merged = v + peer + ((lane & 3) << 4);
    if (lane & 1) {
        merged ^= 0x55;
    } else {
        merged += 0x33;
    }

    output[lane] = merged;
}

static int host_clamp_high(int x, int limit, int delta) {
    return (x > limit) ? (x - delta) : x;
}

static int host_clamp_low(int x, int limit, int delta) {
    return (x < limit) ? (x + delta) : x;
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
    int n = (int)(fsize / sizeof(int)) - 1;
    int *h_input = (int *)malloc(n * sizeof(int));
    fread(h_input, sizeof(int), n, f);
    int n_check = 0;
    fread(&n_check, sizeof(int), 1, f);
    fclose(f);

    if (n_check != n || n != 32) {
        fprintf(stderr, "N mismatch: %d vs %d\n", n, n_check);
        free(h_input);
        return 1;
    }

    int h_expected[32] = {0};
    int path_counts[3] = {0, 0, 0};
    for (int lane = 0; lane < n; lane++) {
        int x = h_input[lane];
        int v = 0;
        if (x < 0) {
            int masked = (x ^ 0x5A5A5A5A) & 0x3FF;
            v = masked - lane * 7;
            path_counts[0]++;
        } else if ((x & 1) == 0) {
            v = x * 3 + lane;
            v = host_clamp_high(v, 900, 257);
            path_counts[1]++;
        } else {
            v = -x + (lane << 3) + 17;
            v = host_clamp_low(v, -300, 111);
            path_counts[2]++;
        }

        int peer_lane = lane ^ 1;
        int peer_x = h_input[peer_lane];
        int peer_v = 0;
        if (peer_x < 0) {
            int masked = (peer_x ^ 0x5A5A5A5A) & 0x3FF;
            peer_v = masked - peer_lane * 7;
        } else if ((peer_x & 1) == 0) {
            peer_v = peer_x * 3 + peer_lane;
            peer_v = host_clamp_high(peer_v, 900, 257);
        } else {
            peer_v = -peer_x + (peer_lane << 3) + 17;
            peer_v = host_clamp_low(peer_v, -300, 111);
        }

        int merged = v + peer_v + ((lane & 3) << 4);
        if (lane & 1) {
            merged ^= 0x55;
        } else {
            merged += 0x33;
        }
        h_expected[lane] = merged;
    }

    int *d_input = nullptr;
    int *d_output = nullptr;
    int h_output[32] = {0};
    cudaMalloc(&d_input, n * sizeof(int));
    cudaMalloc(&d_output, n * sizeof(int));
    cudaMemcpy(d_input, h_input, n * sizeof(int), cudaMemcpyHostToDevice);
    cudaMemset(d_output, 0, n * sizeof(int));

    predicated_merge<<<1, 32>>>(d_input, d_output, n);
    cudaDeviceSynchronize();
    cudaMemcpy(h_output, d_output, n * sizeof(int), cudaMemcpyDeviceToHost);
    capture_output(h_output, n * sizeof(int));

    bool pass = (memcmp(h_output, h_expected, n * sizeof(int)) == 0);
    printf(
        "Paths neg/even/odd = %d/%d/%d, output match: %s — %s\n",
        path_counts[0], path_counts[1], path_counts[2],
        pass ? "yes" : "no",
        pass ? "PASS" : "FAIL");
    if (!pass) {
        for (int i = 0; i < n; i++) {
            if (h_output[i] != h_expected[i]) {
                printf("First mismatch at lane %d: got %d expected %d input=%d\n",
                       i, h_output[i], h_expected[i], h_input[i]);
                break;
            }
        }
    }

    free(h_input);
    cudaFree(d_input);
    cudaFree(d_output);
    return pass ? 0 : 1;
}
