/**
 * Tiny RMSNorm over a single 128-element vector.
 *
 * The kernel computes:
 *   inv_rms = rsqrt(sum(x_i^2) / N + eps)
 *   y_i = x_i * inv_rms * weight_i
 *
 * Usage: kernel <input.bin>
 *   input.bin: 256 float32 values (x then weight) followed by int32 n trailer
 */

#include <cmath>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include "../common_host.cuh"

constexpr int N = 128;
constexpr float EPS = 1e-5f;

__global__ void rmsnorm_tiny(const float *x, const float *weight, int *output, int n) {
    __shared__ float partial[128];
    __shared__ float inv_rms;

    int tid = threadIdx.x;
    if (tid >= n) {
        return;
    }

    float v = x[tid];
    partial[tid] = v * v;
    __syncthreads();

    for (int stride = blockDim.x >> 1; stride > 0; stride >>= 1) {
        if (tid < stride) {
            partial[tid] += partial[tid + stride];
        }
        __syncthreads();
    }

    if (tid == 0) {
        inv_rms = rsqrtf(partial[0] / n + EPS);
    }
    __syncthreads();

    float y = v * inv_rms * weight[tid];
    output[tid] = __float2int_rn(y * 1024.0f);
}

static void reference(const float *x, const float *weight, int *output) {
    float sumsq = 0.0f;
    for (int i = 0; i < N; i++) {
        sumsq += x[i] * x[i];
    }
    float inv_rms = 1.0f / sqrtf(sumsq / N + EPS);
    for (int i = 0; i < N; i++) {
        output[i] = (int)lrintf(x[i] * inv_rms * weight[i] * 1024.0f);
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
    int nvals = (int)(fsize / sizeof(float)) - 1;
    if (nvals != N * 2) {
        fprintf(stderr, "Unexpected input length %d\n", nvals);
        fclose(f);
        return 1;
    }

    float h_buf[N * 2] = {0.0f};
    fread(h_buf, sizeof(float), N * 2, f);
    int trailer = 0;
    fread(&trailer, sizeof(int), 1, f);
    fclose(f);
    if (trailer != N) {
        fprintf(stderr, "Unexpected trailer %d\n", trailer);
        return 1;
    }

    float *h_x = h_buf;
    float *h_w = h_buf + N;
    int h_expected[N] = {0};
    reference(h_x, h_w, h_expected);

    float *d_x = nullptr;
    float *d_w = nullptr;
    int *d_out = nullptr;
    int h_out[N] = {0};
    cudaMalloc(&d_x, sizeof(float) * N);
    cudaMalloc(&d_w, sizeof(float) * N);
    cudaMalloc(&d_out, sizeof(int) * N);
    cudaMemcpy(d_x, h_x, sizeof(float) * N, cudaMemcpyHostToDevice);
    cudaMemcpy(d_w, h_w, sizeof(float) * N, cudaMemcpyHostToDevice);
    cudaMemset(d_out, 0, sizeof(int) * N);

    rmsnorm_tiny<<<1, N>>>(d_x, d_w, d_out, N);
    cudaDeviceSynchronize();
    cudaMemcpy(h_out, d_out, sizeof(int) * N, cudaMemcpyDeviceToHost);
    capture_output(h_out, sizeof(int) * N);

    bool pass = memcmp(h_out, h_expected, sizeof(h_out)) == 0;
    printf("RMSNorm tiny output match: %s — %s\n", pass ? "yes" : "no", pass ? "PASS" : "FAIL");
    if (!pass) {
        for (int i = 0; i < N; i++) {
            if (h_out[i] != h_expected[i]) {
                printf("First mismatch at output[%d]: got %d expected %d\n", i, h_out[i], h_expected[i]);
                break;
            }
        }
    }

    cudaFree(d_x);
    cudaFree(d_w);
    cudaFree(d_out);
    return pass ? 0 : 1;
}
