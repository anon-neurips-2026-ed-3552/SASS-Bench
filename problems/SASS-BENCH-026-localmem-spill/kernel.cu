/**
 * Local-memory spill/fill pipeline with dynamic local indexing.
 *
 * A single warp fills a volatile per-thread local array, then revisits it via
 * data-dependent indices. The volatile array and indirect indexing are intended
 * to force real local-memory stores and reloads (STL/LDL) into the SASS.
 *
 * Usage: kernel <input.bin>
 *   input.bin: 32 int32 values followed by int32 N
 */

#include <cstdio>
#include <cstdlib>
#include <cstring>
#include "../common_host.cuh"

__global__ void localmem_spill(const int *input, int *output, int n) {
    int lane = threadIdx.x;
    if (lane >= n) {
        return;
    }

    int x = input[lane];
    volatile int scratch[40];

    #pragma unroll
    for (int i = 0; i < 40; i++) {
        scratch[i] = x + i * 13 - lane * 5;
    }

    int idx0 = (x ^ lane) & 31;
    int idx1 = (idx0 + 7) & 31;
    int idx2 = (idx0 + 19) & 31;

    int a = scratch[idx0];
    int b = scratch[idx1];
    scratch[32 + (lane & 7)] = a - b + lane;
    int c = scratch[idx2];
    int d = scratch[32 + (lane & 7)];

    output[lane] = a + c - d + ((lane & 3) << 4);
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
    if (n != 32) {
        fprintf(stderr, "Unexpected input length %d\n", n);
        fclose(f);
        return 1;
    }

    int h_input[32] = {0};
    fread(h_input, sizeof(int), 32, f);
    int trailer = 0;
    fread(&trailer, sizeof(int), 1, f);
    fclose(f);
    if (trailer != 32) {
        fprintf(stderr, "Unexpected trailer %d\n", trailer);
        return 1;
    }

    int h_expected[32] = {0};
    for (int lane = 0; lane < 32; lane++) {
        int x = h_input[lane];
        int scratch[40] = {0};
        for (int i = 0; i < 40; i++) {
            scratch[i] = x + i * 13 - lane * 5;
        }
        int idx0 = (x ^ lane) & 31;
        int idx1 = (idx0 + 7) & 31;
        int idx2 = (idx0 + 19) & 31;
        int a = scratch[idx0];
        int b = scratch[idx1];
        scratch[32 + (lane & 7)] = a - b + lane;
        int c = scratch[idx2];
        int d = scratch[32 + (lane & 7)];
        h_expected[lane] = a + c - d + ((lane & 3) << 4);
    }

    int *d_input = nullptr;
    int *d_output = nullptr;
    int h_output[32] = {0};
    cudaMalloc(&d_input, sizeof(h_input));
    cudaMalloc(&d_output, sizeof(h_output));
    cudaMemcpy(d_input, h_input, sizeof(h_input), cudaMemcpyHostToDevice);
    cudaMemset(d_output, 0, sizeof(h_output));

    localmem_spill<<<1, 32>>>(d_input, d_output, 32);
    cudaDeviceSynchronize();
    cudaMemcpy(h_output, d_output, sizeof(h_output), cudaMemcpyDeviceToHost);
    capture_output(h_output, sizeof(h_output));

    bool pass = memcmp(h_output, h_expected, sizeof(h_output)) == 0;
    printf("Localmem spill output match: %s — %s\n",
           pass ? "yes" : "no",
           pass ? "PASS" : "FAIL");
    if (!pass) {
        for (int i = 0; i < 32; i++) {
            if (h_output[i] != h_expected[i]) {
                printf("First mismatch at lane %d: got %d expected %d input=%d\n",
                       i, h_output[i], h_expected[i], h_input[i]);
                break;
            }
        }
    }

    cudaFree(d_input);
    cudaFree(d_output);
    return pass ? 0 : 1;
}
