/**
 * Two-hop pointer chase with indirect gather and scatter.
 *
 * Data layout inside the single input buffer:
 *   next_idx[64] | payload[64] | scatter_map[64] | queries[32]
 *
 * Each lane:
 *   query = queries[lane]
 *   hop1  = next_idx[query]
 *   hop2  = next_idx[hop1]
 *   val   = payload[hop2]
 *   dst   = scatter_map[hop1]
 *   sig   = val + hop1 * 7 - hop2 * 3 + lane
 *   output[dst] = sig
 *
 * The destination mapping is constructed so the 32 active lanes write to
 * distinct output locations, making the scatter deterministic.
 *
 * Usage: kernel <input.bin>
 *   input.bin: 64 next_idx + 64 payload + 64 scatter_map + 32 queries + int32 n
 */

#include <cstdio>
#include <cstdlib>
#include <cstring>
#include "../common_host.cuh"

constexpr int N_NEXT = 64;
constexpr int N_PAYLOAD = 64;
constexpr int N_SCATTER = 64;
constexpr int N_QUERIES = 32;
constexpr int N_TOTAL = N_NEXT + N_PAYLOAD + N_SCATTER + N_QUERIES;

__global__ void pointer_chase_scatter(const int *data, int *output, int n) {
    int lane = threadIdx.x;
    if (lane >= n) {
        return;
    }

    const int *next_idx = data;
    const int *payload = data + N_NEXT;
    const int *scatter_map = payload + N_PAYLOAD;
    const int *queries = scatter_map + N_SCATTER;

    int query = queries[lane];
    int hop1 = next_idx[query];
    int hop2 = next_idx[hop1];
    int val = payload[hop2];
    int dst = scatter_map[hop1];
    int signature = val + hop1 * 7 - hop2 * 3 + lane;
    output[dst] = signature;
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
    if (n != N_TOTAL) {
        fprintf(stderr, "Unexpected payload length %d\n", n);
        fclose(f);
        return 1;
    }

    int h_data[N_TOTAL] = {0};
    fread(h_data, sizeof(int), N_TOTAL, f);
    int trailer = 0;
    fread(&trailer, sizeof(int), 1, f);
    fclose(f);
    if (trailer != N_QUERIES) {
        fprintf(stderr, "Unexpected trailer %d\n", trailer);
        return 1;
    }

    const int *next_idx = h_data;
    const int *payload = h_data + N_NEXT;
    const int *scatter_map = payload + N_PAYLOAD;
    const int *queries = scatter_map + N_SCATTER;

    int h_expected[N_QUERIES] = {0};
    for (int lane = 0; lane < N_QUERIES; lane++) {
        int query = queries[lane];
        int hop1 = next_idx[query];
        int hop2 = next_idx[hop1];
        int val = payload[hop2];
        int dst = scatter_map[hop1];
        int signature = val + hop1 * 7 - hop2 * 3 + lane;
        h_expected[dst] = signature;
    }

    int *d_data = nullptr;
    int *d_output = nullptr;
    int h_output[N_QUERIES] = {0};
    cudaMalloc(&d_data, sizeof(h_data));
    cudaMalloc(&d_output, sizeof(h_output));
    cudaMemcpy(d_data, h_data, sizeof(h_data), cudaMemcpyHostToDevice);
    cudaMemset(d_output, 0, sizeof(h_output));

    pointer_chase_scatter<<<1, 32>>>(d_data, d_output, N_QUERIES);
    cudaDeviceSynchronize();
    cudaMemcpy(h_output, d_output, sizeof(h_output), cudaMemcpyDeviceToHost);
    capture_output(h_output, sizeof(h_output));

    bool pass = memcmp(h_output, h_expected, sizeof(h_output)) == 0;
    printf("Pointer chase scatter match: %s — %s\n",
           pass ? "yes" : "no",
           pass ? "PASS" : "FAIL");
    if (!pass) {
        for (int i = 0; i < N_QUERIES; i++) {
            if (h_output[i] != h_expected[i]) {
                printf("First mismatch at output[%d]: got %d expected %d\n",
                       i, h_output[i], h_expected[i]);
                break;
            }
        }
    }

    cudaFree(d_data);
    cudaFree(d_output);
    return pass ? 0 : 1;
}
