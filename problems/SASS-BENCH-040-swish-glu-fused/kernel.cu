#include <cmath>
#include <cstdio>
#include <cstdlib>
#include <vector>

#include <cuda_runtime.h>
#include "../common_host.cuh"

namespace {
constexpr int kN = 64;
constexpr float kLog2e = 1.4426950408889634f;

__device__ __forceinline__ float sigmoid_approx(float x) {
    float t = exp2f(-x * kLog2e);
    return 1.0f / (1.0f + t);
}

__global__ void swish_glu_fused_kernel(const float *input, int *output, int n) {
    int tid = static_cast<int>(threadIdx.x);
    if (tid >= n) {
        return;
    }

    const float *gate = input;
    const float *up = input + n;
    const float *bias = input + 2 * n;

    float g = gate[tid];
    float sig = sigmoid_approx(g);
    float swish = g * sig;

    float branch = (tid & 1) ? (bias[tid] + 0.125f) : (bias[tid] - 0.0625f);
    float up_adj = up[tid] + branch;
    float y = swish * up_adj + static_cast<float>((tid & 3) - 1) * 0.125f;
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

    if (n_values != kN * 3 || n_check != kN) {
        std::fprintf(stderr, "Input shape mismatch: values=%d trailer=%d\n", n_values, n_check);
        return 1;
    }

    const float *gate = h_input.data();
    const float *up = h_input.data() + kN;
    const float *bias = h_input.data() + 2 * kN;

    std::vector<int> expected(kN);
    for (int i = 0; i < kN; ++i) {
        float sig = 1.0f / (1.0f + std::exp(-gate[i]));
        float swish = gate[i] * sig;
        float branch = (i & 1) ? (bias[i] + 0.125f) : (bias[i] - 0.0625f);
        float y = swish * (up[i] + branch) + static_cast<float>((i & 3) - 1) * 0.125f;
        expected[i] = static_cast<int>(std::lrint(y * 1024.0f));
    }

    float *d_input = nullptr;
    int *d_output = nullptr;
    cudaMalloc(&d_input, h_input.size() * sizeof(float));
    cudaMalloc(&d_output, expected.size() * sizeof(int));
    cudaMemcpy(d_input, h_input.data(), h_input.size() * sizeof(float), cudaMemcpyHostToDevice);

    swish_glu_fused_kernel<<<1, kN>>>(d_input, d_output, kN);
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
