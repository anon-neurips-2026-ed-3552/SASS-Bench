/**
 * Warp-level butterfly reduction using SHFL.BFLY.
 *
 * Launched with a single warp (32 threads). Each thread loads one int,
 * then performs a butterfly reduction to compute the sum. Thread 0
 * writes the final result.
 *
 * Usage: warp_reduce_sum <input.bin>
 *   input.bin: N little-endian int32 values followed by 4-byte int32 N
 */

#include <cstdio>
#include <cstdlib>
#include "../common_host.cuh"

__global__ void warp_reduce_sum(const int *input, int *output, int n) {
    int tid = threadIdx.x;
    int val = (tid < n) ? input[tid] : 0;

    // Butterfly reduction via __shfl_xor_sync
    val += __shfl_xor_sync(0xffffffff, val, 16);
    val += __shfl_xor_sync(0xffffffff, val, 8);
    val += __shfl_xor_sync(0xffffffff, val, 4);
    val += __shfl_xor_sync(0xffffffff, val, 2);
    val += __shfl_xor_sync(0xffffffff, val, 1);

    if (tid == 0) {
        output[0] = val;
    }
}

int main(int argc, char **argv) {
    if (argc < 2) {
        fprintf(stderr, "Usage: %s <input.bin>\n", argv[0]);
        return 1;
    }

    // Read input from binary file
    FILE *f = fopen(argv[1], "rb");
    if (!f) { fprintf(stderr, "Cannot open %s\n", argv[1]); return 1; }

    // Read all data, last int32 is N
    fseek(f, 0, SEEK_END);
    long fsize = ftell(f);
    fseek(f, 0, SEEK_SET);

    int N = (int)(fsize / sizeof(int)) - 1;  // last element is N itself
    int *h_input = (int *)malloc(N * sizeof(int));
    fread(h_input, sizeof(int), N, f);

    int n_check;
    fread(&n_check, sizeof(int), 1, f);
    fclose(f);

    if (n_check != N) {
        fprintf(stderr, "N mismatch: file has %d elements but trailer says %d\n", N, n_check);
        return 1;
    }

    // Compute expected sum on host
    long long expected = 0;
    for (int i = 0; i < N; i++) expected += h_input[i];

    int h_output[1] = {0};
    int *d_input, *d_output;
    cudaMalloc(&d_input, N * sizeof(int));
    cudaMalloc(&d_output, sizeof(int));
    cudaMemcpy(d_input, h_input, N * sizeof(int), cudaMemcpyHostToDevice);
    cudaMemcpy(d_output, h_output, sizeof(int), cudaMemcpyHostToDevice);

    warp_reduce_sum<<<1, 32>>>(d_input, d_output, N);
    cudaDeviceSynchronize();

    cudaMemcpy(h_output, d_output, sizeof(int), cudaMemcpyDeviceToHost);
    capture_output(h_output, sizeof(int));

    printf("Result: %d (expected %lld) — %s\n",
           h_output[0], expected,
           h_output[0] == (int)expected ? "PASS" : "FAIL");

    free(h_input);
    cudaFree(d_input);
    cudaFree(d_output);

    return (h_output[0] == (int)expected) ? 0 : 1;
}
