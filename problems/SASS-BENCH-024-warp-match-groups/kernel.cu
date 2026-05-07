/**
 * Warp match-any grouped signatures.
 *
 * Each lane loads a key and value. Lanes with identical keys form a group via
 * __match_any_sync. Every lane computes the same group signature:
 *   group_sum(values in my key-group) + group_size * 17 + leader_lane
 *
 * This exercises MATCH, VOTE-derived leader selection, and warp-lane data flow
 * without falling back to full-warp homogeneous reduction.
 *
 * Usage: kernel <input.bin>
 *   input.bin: 32 int32 keys + 32 int32 values + int32 n
 */

#include <cstdio>
#include <cstdlib>
#include <cstring>
#include "../common_host.cuh"

__global__ void warp_match_groups(const int *data, int *output, int n) {
    int lane = threadIdx.x;
    if (lane >= n) {
        return;
    }

    const int *keys = data;
    const int *values = data + n;
    int key = keys[lane];
    int val = values[lane];
    unsigned full = __activemask();
    unsigned group = __match_any_sync(full, key);
    int leader = __ffs(group) - 1;
    int group_size = __popc(group);

    int sum = 0;
    for (int src = 0; src < 32; src++) {
        int src_val = __shfl_sync(full, val, src);
        if ((group >> src) & 1u) {
            sum += src_val;
        }
    }

    int signature = sum + group_size * 17 + leader;
    output[lane] = signature;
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

    int trailer = 0;
    fseek(f, fsize - (long)sizeof(int), SEEK_SET);
    fread(&trailer, sizeof(int), 1, f);
    fseek(f, 0, SEEK_SET);
    if (trailer != 32) {
        fprintf(stderr, "Unexpected N trailer: %d\n", trailer);
        fclose(f);
        return 1;
    }

    int h_keys[32] = {0};
    int h_values[32] = {0};
    fread(h_keys, sizeof(int), 32, f);
    fread(h_values, sizeof(int), 32, f);
    fclose(f);

    int h_expected[32] = {0};
    for (int lane = 0; lane < 32; lane++) {
        int key = h_keys[lane];
        int sum = 0;
        int group_size = 0;
        int leader = 31;
        for (int src = 0; src < 32; src++) {
            if (h_keys[src] == key) {
                sum += h_values[src];
                group_size++;
                if (src < leader) {
                    leader = src;
                }
            }
        }
        h_expected[lane] = sum + group_size * 17 + leader;
    }

    int h_data[64] = {0};
    memcpy(h_data, h_keys, sizeof(h_keys));
    memcpy(h_data + 32, h_values, sizeof(h_values));

    int *d_data = nullptr;
    int *d_output = nullptr;
    int h_output[32] = {0};
    cudaMalloc(&d_data, sizeof(h_data));
    cudaMalloc(&d_output, sizeof(h_output));
    cudaMemcpy(d_data, h_data, sizeof(h_data), cudaMemcpyHostToDevice);
    cudaMemset(d_output, 0, sizeof(h_output));

    warp_match_groups<<<1, 32>>>(d_data, d_output, 32);
    cudaDeviceSynchronize();
    cudaMemcpy(h_output, d_output, sizeof(h_output), cudaMemcpyDeviceToHost);
    capture_output(h_output, sizeof(h_output));

    bool pass = memcmp(h_output, h_expected, sizeof(h_output)) == 0;
    printf("Grouped signatures match: %s — %s\n",
           pass ? "yes" : "no",
           pass ? "PASS" : "FAIL");
    if (!pass) {
        for (int i = 0; i < 32; i++) {
            if (h_output[i] != h_expected[i]) {
                printf("First mismatch at lane %d: got %d expected %d key=%d value=%d\n",
                       i, h_output[i], h_expected[i], h_keys[i], h_values[i]);
                break;
            }
        }
    }

    cudaFree(d_data);
    cudaFree(d_output);
    return pass ? 0 : 1;
}
