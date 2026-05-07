/**
 * Block-level sum reduction using shared memory and __syncthreads().
 *
 * Launched with a single CTA of 256 threads (8 warps). Each thread loads
 * one int from global memory into shared memory. A tree reduction with
 * barriers at each level computes the total sum. Thread 0 writes the result.
 *
 * Complexity dimensions: shared_memory, multi_warp_coordination
 *
 * Usage: block_reduce_sum <input.bin>
 *   input.bin: N little-endian int32 values followed by 4-byte int32 N
 */

#include <cstdio>
#include <cstdlib>
#include "../common_host.cuh"

__global__ void block_reduce_sum(const int *input, int *output, int n) {
    __shared__ int sdata[256];
    int tid = threadIdx.x;

    // Load from global memory into shared memory
    sdata[tid] = (tid < n) ? input[tid] : 0;
    __syncthreads();

    // Tree reduction in shared memory
    for (int s = blockDim.x / 2; s > 0; s >>= 1) {
        if (tid < s) {
            sdata[tid] += sdata[tid + s];
        }
        __syncthreads();
    }

    // Thread 0 writes the final result
    if (tid == 0) {
        output[0] = sdata[0];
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

    int N = (int)(fsize / sizeof(int)) - 1;
    int *h_input = (int *)malloc(N * sizeof(int));
    fread(h_input, sizeof(int), N, f);

    int n_check;
    fread(&n_check, sizeof(int), 1, f);
    fclose(f);

    if (n_check != N) {
        fprintf(stderr, "N mismatch: file has %d elements but trailer says %d\n", N, n_check);
        return 1;
    }

    // Host-side reference
    long long expected = 0;
    for (int i = 0; i < N; i++) expected += h_input[i];

    int h_output[1] = {0};
    int *d_input, *d_output;
    cudaMalloc(&d_input, N * sizeof(int));
    cudaMalloc(&d_output, sizeof(int));
    cudaMemcpy(d_input, h_input, N * sizeof(int), cudaMemcpyHostToDevice);
    cudaMemcpy(d_output, h_output, sizeof(int), cudaMemcpyHostToDevice);

    block_reduce_sum<<<1, 256>>>(d_input, d_output, N);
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
