/**
 * Bitwise population count with warp butterfly reduction.
 *
 * 32 threads (single warp). Each thread computes the popcount of its
 * uint32 input using the SWAR bit-manipulation technique, which forces
 * the compiler to emit LOP3.LUT instructions. Threads with zero input
 * contribute 0 (control-flow divergence). A warp butterfly reduction
 * sums all contributions. Thread 0 writes the total.
 *
 * Complexity dimensions: register_pressure, control_flow_divergence
 *
 * Usage: kernel <input.bin>
 *   input.bin: N little-endian uint32 values followed by int32 N trailer
 */

#include <cstdio>
#include <cstdlib>
#include "../common_host.cuh"

// SWAR popcount — forces LOP3.LUT instructions in SASS
__device__ int popcount_swar(unsigned int x) {
    x = x - ((x >> 1) & 0x55555555);
    x = (x & 0x33333333) + ((x >> 2) & 0x33333333);
    x = (x + (x >> 4)) & 0x0F0F0F0F;
    x = x + (x >> 8);
    x = x + (x >> 16);
    return x & 0x3F;
}

__global__ void popcount_reduce(const unsigned int *data, int *result, int n) {
    int tid = threadIdx.x;

    unsigned int val = (tid < n) ? data[tid] : 0;
    int bits = popcount_swar(val);

    // Divergent path: threads with zero input skip reduction contribution
    // (adds control_flow_divergence dimension)
    int contribute = (val != 0) ? bits : 0;

    // Warp butterfly reduction
    contribute += __shfl_xor_sync(0xffffffff, contribute, 16);
    contribute += __shfl_xor_sync(0xffffffff, contribute, 8);
    contribute += __shfl_xor_sync(0xffffffff, contribute, 4);
    contribute += __shfl_xor_sync(0xffffffff, contribute, 2);
    contribute += __shfl_xor_sync(0xffffffff, contribute, 1);

    if (tid == 0) {
        *result = contribute;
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

    // Binary format: N uint32 values + int32 N trailer
    // Last 4 bytes are the trailer (N as int32)
    int N_trailer;
    fseek(f, fsize - sizeof(int), SEEK_SET);
    fread(&N_trailer, sizeof(int), 1, f);
    fseek(f, 0, SEEK_SET);

    int N = (int)((fsize - sizeof(int)) / sizeof(unsigned int));
    if (N_trailer != N) {
        fprintf(stderr, "N mismatch: file has %d elements but trailer says %d\n", N, N_trailer);
        return 1;
    }

    unsigned int *h_data = (unsigned int *)malloc(N * sizeof(unsigned int));
    fread(h_data, sizeof(unsigned int), N, f);
    fclose(f);

    // Host reference: sum of popcount via __builtin_popcount
    int expected = 0;
    for (int i = 0; i < N; i++) {
        if (h_data[i] != 0) {
            expected += __builtin_popcount(h_data[i]);
        }
    }

    int h_result = 0;
    unsigned int *d_data;
    int *d_result;
    cudaMalloc(&d_data, N * sizeof(unsigned int));
    cudaMalloc(&d_result, sizeof(int));
    cudaMemcpy(d_data, h_data, N * sizeof(unsigned int), cudaMemcpyHostToDevice);
    cudaMemcpy(d_result, &h_result, sizeof(int), cudaMemcpyHostToDevice);

    popcount_reduce<<<1, 32>>>(d_data, d_result, N);
    cudaDeviceSynchronize();

    cudaMemcpy(&h_result, d_result, sizeof(int), cudaMemcpyDeviceToHost);
    capture_output(&h_result, sizeof(int));

    printf("Result: %d (expected %d) — %s\n",
           h_result, expected,
           h_result == expected ? "PASS" : "FAIL");

    free(h_data);
    cudaFree(d_data);
    cudaFree(d_result);

    return (h_result == expected) ? 0 : 1;
}
