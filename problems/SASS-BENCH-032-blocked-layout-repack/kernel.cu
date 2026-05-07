/**
 * Blocked-layout repack from a row-major 8x8 logical tile.
 *
 * Each lane reads two positions from a logical 8x8 row-major tile:
 * 1. the row-major value for its (row, col)
 * 2. a value addressed through a 2x4 block-major repacked layout
 * It then combines them into a per-lane signature.
 *
 * Usage: kernel <input.bin>
 *   input.bin: 64 int32 values followed by int32 n trailer
 */

#include <cstdio>
#include <cstdlib>
#include <cstring>
#include "../common_host.cuh"

constexpr int ROWS = 8;
constexpr int COLS = 8;
constexpr int TILE = ROWS * COLS;
constexpr int BLOCK_ROWS = 2;
constexpr int BLOCK_COLS = 4;

__device__ __host__ __forceinline__ int blocked_index(int row, int col) {
    int block_row = row / BLOCK_ROWS;
    int block_col = col / BLOCK_COLS;
    int in_block_row = row % BLOCK_ROWS;
    int in_block_col = col % BLOCK_COLS;
    int blocks_per_row = COLS / BLOCK_COLS;
    return (((block_row * blocks_per_row) + block_col) * (BLOCK_ROWS * BLOCK_COLS))
           + (in_block_row * BLOCK_COLS)
           + in_block_col;
}

__global__ void blocked_layout_repack(const int *input, int *output, int n) {
    int tid = threadIdx.x;
    if (tid >= 32 || n != TILE) {
        return;
    }

    int row = tid >> 2;
    int col = (tid & 3) * 2;
    int row_major_idx = row * COLS + col;

    int v0 = input[row_major_idx];

    int remap_row = (row + 3) & 7;
    int remap_col = col ^ ((row & 1) ? 3 : 1);
    int block_idx = blocked_index(remap_row, remap_col);
    int v1 = input[block_idx];

    int signature = v0 * 3 + v1 * 5 + row * 17 - col * 11;
    output[tid] = signature;
}

static void reference(const int *input, int *output) {
    for (int tid = 0; tid < 32; tid++) {
        int row = tid >> 2;
        int col = (tid & 3) * 2;
        int row_major_idx = row * COLS + col;
        int v0 = input[row_major_idx];

        int remap_row = (row + 3) & 7;
        int remap_col = col ^ ((row & 1) ? 3 : 1);
        int block_idx = blocked_index(remap_row, remap_col);
        int v1 = input[block_idx];

        output[tid] = v0 * 3 + v1 * 5 + row * 17 - col * 11;
    }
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
    if (n != TILE) {
        fprintf(stderr, "Unexpected input length %d\n", n);
        fclose(f);
        return 1;
    }

    int h_input[TILE] = {0};
    fread(h_input, sizeof(int), TILE, f);
    int trailer = 0;
    fread(&trailer, sizeof(int), 1, f);
    fclose(f);
    if (trailer != TILE) {
        fprintf(stderr, "Unexpected trailer %d\n", trailer);
        return 1;
    }

    int h_expected[32] = {0};
    reference(h_input, h_expected);

    int *d_input = nullptr;
    int *d_output = nullptr;
    int h_output[32] = {0};
    cudaMalloc(&d_input, sizeof(h_input));
    cudaMalloc(&d_output, sizeof(h_output));
    cudaMemcpy(d_input, h_input, sizeof(h_input), cudaMemcpyHostToDevice);
    cudaMemset(d_output, 0, sizeof(h_output));

    blocked_layout_repack<<<1, 32>>>(d_input, d_output, TILE);
    cudaDeviceSynchronize();
    cudaMemcpy(h_output, d_output, sizeof(h_output), cudaMemcpyDeviceToHost);
    capture_output(h_output, sizeof(h_output));

    bool pass = memcmp(h_output, h_expected, sizeof(h_output)) == 0;
    printf("Blocked layout repack output match: %s — %s\n", pass ? "yes" : "no", pass ? "PASS" : "FAIL");
    if (!pass) {
        for (int i = 0; i < 32; i++) {
            if (h_output[i] != h_expected[i]) {
                printf("First mismatch at output[%d]: got %d expected %d\n", i, h_output[i], h_expected[i]);
                break;
            }
        }
    }

    cudaFree(d_input);
    cudaFree(d_output);
    return pass ? 0 : 1;
}
