#include <cmath>
#include <cstdint>
#include <cstdio>
#include <cstdlib>
#include <vector>

#include <cuda_runtime.h>
#include "../common_host.cuh"

namespace {
constexpr int kElems = 32;
constexpr int kGroup = 8;
constexpr int kGroups = kElems / kGroup;
constexpr float kEps = 1.0e-4f;
constexpr int kN = kElems;

__device__ __forceinline__ int clamp_u4(int x) {
    return max(0, min(15, x));
}

__global__ void groupwise_quant_pack_kernel(const float *input, uint32_t *output, int n) {
    int gid = static_cast<int>(threadIdx.x);
    if (gid >= kGroups) {
        return;
    }

    const float *acc = input;
    uint32_t word = 0;
    float mn = acc[gid * kGroup];
    float mx = mn;

#pragma unroll
    for (int j = 0; j < kGroup; ++j) {
        int idx = gid * kGroup + j;
        float v = acc[idx];
        mn = fminf(mn, v);
        mx = fmaxf(mx, v);
    }

    float inv_scale = 15.0f / (mx - mn + kEps);
    float zero = -mn * inv_scale;

#pragma unroll
    for (int j = 0; j < kGroup; ++j) {
        int idx = gid * kGroup + j;
        float scaled = acc[idx] * inv_scale + zero;
        int q = clamp_u4(__float2int_rn(scaled));
        word |= static_cast<uint32_t>(q & 0xF) << (j * 4);
    }

    output[gid] = word;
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

    if (n_values != kN || n_check != kN) {
        std::fprintf(stderr, "Input shape mismatch: values=%d trailer=%d expected=%d\n", n_values, n_check, kN);
        return 1;
    }

    const float *acc = h_input.data();
    std::vector<uint32_t> expected(kGroups);
    for (int gid = 0; gid < kGroups; ++gid) {
        float mn = acc[gid * kGroup];
        float mx = mn;
        for (int j = 0; j < kGroup; ++j) {
            float v = acc[gid * kGroup + j];
            mn = std::fmin(mn, v);
            mx = std::fmax(mx, v);
        }
        float inv_scale = 15.0f / (mx - mn + kEps);
        float zero = -mn * inv_scale;
        uint32_t word = 0;
        for (int j = 0; j < kGroup; ++j) {
            int idx = gid * kGroup + j;
            float scaled = acc[idx] * inv_scale + zero;
            int q = static_cast<int>(std::lrint(scaled));
            q = q < 0 ? 0 : (q > 15 ? 15 : q);
            word |= static_cast<uint32_t>(q & 0xF) << (j * 4);
        }
        expected[gid] = word;
    }

    float *d_input = nullptr;
    uint32_t *d_output = nullptr;
    cudaMalloc(&d_input, h_input.size() * sizeof(float));
    cudaMalloc(&d_output, expected.size() * sizeof(uint32_t));
    cudaMemcpy(d_input, h_input.data(), h_input.size() * sizeof(float), cudaMemcpyHostToDevice);

    groupwise_quant_pack_kernel<<<1, kGroups>>>(d_input, d_output, kN);
    cudaDeviceSynchronize();

    std::vector<uint32_t> h_output(kGroups);
    cudaMemcpy(h_output.data(), d_output, h_output.size() * sizeof(uint32_t), cudaMemcpyDeviceToHost);
    capture_output(h_output.data(), h_output.size() * sizeof(uint32_t));

    bool ok = true;
    for (int i = 0; i < kGroups; ++i) {
        if (h_output[i] != expected[i]) {
            ok = false;
            std::fprintf(stderr, "Mismatch at %d: got %u expected %u\n", i, h_output[i], expected[i]);
            break;
        }
    }

    std::printf("%s\n", ok ? "PASS" : "FAIL");

    cudaFree(d_input);
    cudaFree(d_output);
    return ok ? 0 : 1;
}
