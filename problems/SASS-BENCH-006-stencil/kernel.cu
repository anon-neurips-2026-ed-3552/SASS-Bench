/**
 * Register-spilling 1D Jacobi stencil with halo loading.
 *
 * 256 threads (single block) compute a 5-point weighted stencil over
 * a 1D float array with zero-padded boundaries. The kernel uses many
 * simultaneously-live scalar float variables to create high register
 * pressure, forcing the compiler to spill to local memory (LDL/STL).
 *
 * Complexity dimensions: register_pressure, shared_memory
 *
 * Usage: kernel <input.bin>
 *   input.bin: N little-endian float32 values + int32 N trailer
 */

#include <cmath>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include "../common_host.cuh"

__global__ __launch_bounds__(256, 1)
void stencil_1d(const float *in, float *out, int n) {
    __shared__ float tile[260];  // 256 + 4 halo cells
    int tid = threadIdx.x;
    int gid = tid + 2;  // offset for halo

    // Load center values into shared memory
    tile[gid] = in[tid];
    // Left halo: zero-padded
    if (tid < 2) tile[tid] = 0.0f;
    // Right halo: zero-padded
    if (tid >= n - 2) tile[gid + 2] = 0.0f;
    __syncthreads();

    // Load 5 neighbor values from shared memory
    float v0 = tile[gid - 2];
    float v1 = tile[gid - 1];
    float v2 = tile[gid];
    float v3 = tile[gid + 1];
    float v4 = tile[gid + 2];

    // --- Pass 1: weighted stencil with distinct coefficients ---
    float c0 = 0.375f;
    float c1 = 0.25f;
    float c2 = 0.125f;
    float c3 = 0.0625f;
    float c4 = 0.03125f;

    float r1 = c0 * v2 + c1 * (v1 + v3) + c2 * (v0 + v4);

    // --- Pass 2: alternate weighting ---
    float c5 = 0.15625f;
    float c6 = 0.09375f;
    float c7 = 0.046875f;

    float r2 = c3 * v0 + c4 * v1 + c0 * v2 + c4 * v3 + c3 * v4;

    // --- Pass 3: combine passes with cross-terms ---
    float r3 = r1 * c1 + r2 * c2 + v2 * c0;

    // --- Pass 4: more cross-terms to keep r1, r2, v0-v4 all live ---
    float r4 = r1 * c5 + r2 * c6 + v0 * c7 + v4 * c7;

    // --- Pass 5: deep combination forcing all previous results live ---
    float r5 = r3 * c0 + r4 * c1 + r1 * c3 + r2 * c4;

    // --- Pass 6: yet another combination with original values ---
    float r6 = v1 * c5 + v3 * c6 + r5 * c2 + r3 * c7;

    // --- Pass 7: final blend requiring everything ---
    float r7 = r5 * c0 + r6 * c1 + r4 * c2 + r3 * c3 + r2 * c4
             + r1 * c5 + v2 * c6 + v0 * c7 + v4 * c7;

    out[tid] = r7;
}

/* Host reference: exact same computation as the kernel */
static void host_stencil(const float *in, float *out, int n) {
    // Build tile with halos (same as shared memory layout)
    float tile[260];
    for (int i = 0; i < 2; i++) tile[i] = 0.0f;
    for (int i = 0; i < n; i++) tile[i + 2] = in[i];
    for (int i = 0; i < 2; i++) tile[n + 2 + i] = 0.0f;

    for (int tid = 0; tid < n; tid++) {
        int gid = tid + 2;

        float v0 = tile[gid - 2];
        float v1 = tile[gid - 1];
        float v2 = tile[gid];
        float v3 = tile[gid + 1];
        float v4 = tile[gid + 2];

        float c0 = 0.375f;
        float c1 = 0.25f;
        float c2 = 0.125f;
        float c3 = 0.0625f;
        float c4 = 0.03125f;
        float c5 = 0.15625f;
        float c6 = 0.09375f;
        float c7 = 0.046875f;

        float r1 = c0 * v2 + c1 * (v1 + v3) + c2 * (v0 + v4);
        float r2 = c3 * v0 + c4 * v1 + c0 * v2 + c4 * v3 + c3 * v4;
        float r3 = r1 * c1 + r2 * c2 + v2 * c0;
        float r4 = r1 * c5 + r2 * c6 + v0 * c7 + v4 * c7;
        float r5 = r3 * c0 + r4 * c1 + r1 * c3 + r2 * c4;
        float r6 = v1 * c5 + v3 * c6 + r5 * c2 + r3 * c7;
        float r7 = r5 * c0 + r6 * c1 + r4 * c2 + r3 * c3 + r2 * c4
                 + r1 * c5 + v2 * c6 + v0 * c7 + v4 * c7;

        out[tid] = r7;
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

    // Binary format: N float32 values + int32 N trailer
    // Read trailer (last 4 bytes)
    int N;
    fseek(f, fsize - (long)sizeof(int), SEEK_SET);
    fread(&N, sizeof(int), 1, f);
    fseek(f, 0, SEEK_SET);

    float *h_input = (float *)malloc(N * sizeof(float));
    fread(h_input, sizeof(float), N, f);
    fclose(f);

    // Host reference computation
    float *h_expected = (float *)malloc(N * sizeof(float));
    host_stencil(h_input, h_expected, N);

    // Device computation
    float *d_input, *d_output;
    float *h_output = (float *)malloc(N * sizeof(float));
    cudaMalloc(&d_input, N * sizeof(float));
    cudaMalloc(&d_output, N * sizeof(float));
    cudaMemcpy(d_input, h_input, N * sizeof(float), cudaMemcpyHostToDevice);
    cudaMemset(d_output, 0, N * sizeof(float));

    stencil_1d<<<1, 256>>>(d_input, d_output, N);
    cudaDeviceSynchronize();

    cudaError_t err = cudaGetLastError();
    if (err != cudaSuccess) {
        fprintf(stderr, "CUDA error: %s\n", cudaGetErrorString(err));
        free(h_input); free(h_expected); free(h_output);
        cudaFree(d_input); cudaFree(d_output);
        return 1;
    }

    cudaMemcpy(h_output, d_output, N * sizeof(float), cudaMemcpyDeviceToHost);
    capture_output(h_output, N * sizeof(float));

    // Compare results
    bool pass = true;
    for (int i = 0; i < N; i++) {
        if (h_output[i] != h_expected[i]) {
            pass = false;
            break;
        }
    }

    printf("Stencil output[0..3]: [%.6f, %.6f, %.6f, %.6f] — %s\n",
           h_output[0], h_output[1], h_output[2], h_output[3],
           pass ? "PASS" : "FAIL");

    if (!pass) {
        printf("First mismatches:\n");
        int shown = 0;
        for (int i = 0; i < N && shown < 5; i++) {
            if (h_output[i] != h_expected[i]) {
                printf("  [%d] got=%.6f expected=%.6f\n", i, h_output[i], h_expected[i]);
                shown++;
            }
        }
    }

    free(h_input);
    free(h_expected);
    free(h_output);
    cudaFree(d_input);
    cudaFree(d_output);

    return pass ? 0 : 1;
}
