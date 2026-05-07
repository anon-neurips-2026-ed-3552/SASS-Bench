#include <cmath>
#include <cstdio>
#include <cstdlib>
#include <vector>

#include <cuda_runtime.h>
#include "../common_host.cuh"

namespace {
constexpr int kN = 128;
constexpr float kEps = 1.0e-5f;

__global__ void layernorm_residual_tiny_kernel(const float *input, int *output, int n) {
    __shared__ float reduce[kN];
    __shared__ float mean_shared;
    __shared__ float inv_std_shared;

    int tid = static_cast<int>(threadIdx.x);
    const float *residual = input;
    const float *main = input + n;
    const float *gamma = input + 2 * n;
    const float *beta = input + 3 * n;

    float x = residual[tid] + main[tid];
    reduce[tid] = x;
    __syncthreads();

    for (int offset = n >> 1; offset > 0; offset >>= 1) {
        if (tid < offset) {
            reduce[tid] += reduce[tid + offset];
        }
        __syncthreads();
    }

    if (tid == 0) {
        mean_shared = reduce[0] / static_cast<float>(n);
    }
    __syncthreads();

    float centered = x - mean_shared;
    reduce[tid] = centered * centered;
    __syncthreads();

    for (int offset = n >> 1; offset > 0; offset >>= 1) {
        if (tid < offset) {
            reduce[tid] += reduce[tid + offset];
        }
        __syncthreads();
    }

    if (tid == 0) {
        float var = reduce[0] / static_cast<float>(n);
        inv_std_shared = rsqrtf(var + kEps);
    }
    __syncthreads();

    float y = centered * inv_std_shared;
    y = y * gamma[tid] + beta[tid];
    output[tid] = __float2int_rn(y * 1024.0f);
}
}  // namespace

int main(int argc, char **argv) {
    if (argc < 2) {
        std::fprintf(stderr, "Usage: %s <input.bin>\n", argv[0]);
        return 1;
    }

    FILE *f = std::fopen(argv[1], "rb");
    if (!f) {
        std::fprintf(stderr, "Cannot open %s\n", argv[1]);
        return 1;
    }

    std::fseek(f, 0, SEEK_END);
    long fsize = std::ftell(f);
    std::fseek(f, 0, SEEK_SET);
    int n_values = static_cast<int>(fsize / sizeof(float)) - 1;
    std::vector<float> h_input(n_values);
    std::fread(h_input.data(), sizeof(float), n_values, f);
    int n_check = 0;
    std::fread(&n_check, sizeof(int), 1, f);
    std::fclose(f);

    if (n_values != kN * 4 || n_check != kN) {
        std::fprintf(stderr, "Input shape mismatch: values=%d trailer=%d\n", n_values, n_check);
        return 1;
    }

    const float *residual = h_input.data();
    const float *main = h_input.data() + kN;
    const float *gamma = h_input.data() + 2 * kN;
    const float *beta = h_input.data() + 3 * kN;

    std::vector<float> x(kN);
    for (int i = 0; i < kN; ++i) {
        x[i] = residual[i] + main[i];
    }
    float sum = 0.0f;
    for (float v : x) {
        sum += v;
    }
    float mean = sum / static_cast<float>(kN);
    float sq_sum = 0.0f;
    for (float v : x) {
        float d = v - mean;
        sq_sum += d * d;
    }
    float inv_std = 1.0f / std::sqrt(sq_sum / static_cast<float>(kN) + kEps);

    std::vector<int> expected(kN);
    for (int i = 0; i < kN; ++i) {
        float y = ((x[i] - mean) * inv_std) * gamma[i] + beta[i];
        expected[i] = static_cast<int>(std::lrint(y * 1024.0f));
    }

    float *d_input = nullptr;
    int *d_output = nullptr;
    cudaMalloc(&d_input, h_input.size() * sizeof(float));
    cudaMalloc(&d_output, expected.size() * sizeof(int));
    cudaMemcpy(d_input, h_input.data(), h_input.size() * sizeof(float), cudaMemcpyHostToDevice);

    layernorm_residual_tiny_kernel<<<1, kN>>>(d_input, d_output, kN);
    cudaDeviceSynchronize();

    std::vector<int> h_output(kN);
    cudaMemcpy(h_output.data(), d_output, h_output.size() * sizeof(int), cudaMemcpyDeviceToHost);
    capture_output(h_output.data(), h_output.size() * sizeof(int));

    bool ok = true;
    for (int i = 0; i < kN; ++i) {
        if (h_output[i] != expected[i]) {
            ok = false;
            std::fprintf(stderr, "Mismatch at %d: got %d expected %d\n", i, h_output[i], expected[i]);
            break;
        }
    }

    std::printf("%s\n", ok ? "PASS" : "FAIL");

    cudaFree(d_input);
    cudaFree(d_output);
    return ok ? 0 : 1;
}
