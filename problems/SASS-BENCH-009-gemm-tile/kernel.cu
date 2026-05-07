/**
 * Tiled matrix multiply with FP64 accumulation.
 *
 * 256 threads (8 warps), single CTA.  Computes C = A × B where
 * A is M×K, B is K×N, C is M×N (all M=N=16, K=32).
 * Input data pointer packs A and B contiguously: first M*K float32
 * for A (row-major), then K*N float32 for B (row-major).
 *
 * Thread tid computes C[row][col] where row = tid/16, col = tid%16.
 * Two tile passes (tile_k = 16): each loads a 16×16 tile of A and B
 * into shared memory, then accumulates in FP64 via F2F + DFMA.
 *
 * Complexity dimensions: shared_memory, register_pressure, mixed_precision
 *
 * Usage: kernel <input.bin>
 *   input.bin: M*K + K*N little-endian float32 values
 *              followed by int32 M, int32 N, int32 K trailer
 */

#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <cmath>
#include "../common_host.cuh"

__global__ void gemm_tile(const float *data, double *C, int M, int N, int K) {
    __shared__ float s_A[16][16];
    __shared__ float s_B[16][16];

    int tid = threadIdx.x;
    int row = tid >> 4;     // tid / 16
    int col = tid & 15;    // tid % 16

    const float *A = data;
    const float *B = data + M * K;

    double acc = 0.0;

    // Two tile passes: t=0 and t=16
    for (int t = 0; t < K; t += 16) {
        // Load A tile: A[row][t + col]
        s_A[row][col] = A[row * K + t + col];
        // Load B tile: B[t + row][col]
        s_B[row][col] = B[(t + row) * N + col];
        __syncthreads();

        // Accumulate in FP64: 16 multiply-add iterations
        for (int k = 0; k < 16; k++) {
            acc += (double)s_A[row][k] * (double)s_B[k][col];
        }
        __syncthreads();
    }

    C[row * N + col] = acc;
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

    // Binary format: M*K + K*N float32 values + int32 M + int32 N + int32 K
    int trailer[3];
    fseek(f, fsize - 3 * sizeof(int), SEEK_SET);
    fread(trailer, sizeof(int), 3, f);
    int M = trailer[0];
    int N = trailer[1];
    int K = trailer[2];
    fseek(f, 0, SEEK_SET);

    int total_floats = M * K + K * N;
    float *h_data = (float *)malloc(total_floats * sizeof(float));
    fread(h_data, sizeof(float), total_floats, f);
    fclose(f);

    // Host reference: FP64 matmul (exact for integer-valued floats)
    double *h_expected = (double *)malloc(M * N * sizeof(double));
    for (int i = 0; i < M; i++) {
        for (int j = 0; j < N; j++) {
            double sum = 0.0;
            for (int k = 0; k < K; k++) {
                sum += (double)h_data[i * K + k] * (double)h_data[M * K + k * N + j];
            }
            h_expected[i * N + j] = sum;
        }
    }

    float *d_data;
    double *d_C;
    double *h_C = (double *)malloc(M * N * sizeof(double));
    cudaMalloc(&d_data, total_floats * sizeof(float));
    cudaMalloc(&d_C, M * N * sizeof(double));
    cudaMemcpy(d_data, h_data, total_floats * sizeof(float), cudaMemcpyHostToDevice);
    cudaMemset(d_C, 0, M * N * sizeof(double));

    gemm_tile<<<1, 256>>>(d_data, d_C, M, N, K);
    cudaDeviceSynchronize();

    cudaMemcpy(h_C, d_C, M * N * sizeof(double), cudaMemcpyDeviceToHost);
    capture_output(h_C, M * N * sizeof(double));

    bool pass = (memcmp(h_C, h_expected, M * N * sizeof(double)) == 0);
    printf("GEMM C[0][0]=%.1f C[0][1]=%.1f C[15][15]=%.1f — %s\n",
           h_C[0], h_C[1], h_C[M * N - 1], pass ? "PASS" : "FAIL");

    if (!pass) {
        for (int i = 0; i < M * N; i++) {
            if (h_C[i] != h_expected[i]) {
                printf("First mismatch at [%d][%d]: got %.15g, expected %.15g\n",
                       i / N, i % N, h_C[i], h_expected[i]);
                break;
            }
        }
    }

    free(h_data);
    free(h_expected);
    free(h_C);
    cudaFree(d_data);
    cudaFree(d_C);

    return pass ? 0 : 1;
}
