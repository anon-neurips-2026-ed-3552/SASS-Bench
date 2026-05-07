#include <cmath>
#include <cstdint>
#include <cstdio>
#include <cstdlib>
#include <vector>

#include <cuda_runtime.h>
#include "../common_host.cuh"

namespace {
constexpr int kLanes = 32;
constexpr int kGroup = 4;
constexpr int kScales = kLanes / kGroup;
constexpr int kN = kLanes * 2 + kScales;

__device__ __forceinline__ int clamp_nibble(int x) {
    return max(-8, min(7, x));
}

__global__ void pack_scale_epilogue_kernel(const float *input, uint32_t *output, int n) {
    int gid = static_cast<int>(threadIdx.x);
    if (gid >= kScales) {
        return;
    }

    const float *acc = input;
    const float *bias = input + kLanes;
    const float *scales = input + 2 * kLanes;

    float scale = scales[gid];
    uint32_t word = 0;
#pragma unroll
    for (int j = 0; j < kGroup; ++j) {
        int lane = gid * kGroup + j;
        float y = acc[lane] * scale + bias[lane];
        int q = clamp_nibble(__float2int_rn(y * 4.0f));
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
    const float *bias = h_input.data() + kLanes;
    const float *scales = h_input.data() + 2 * kLanes;

    std::vector<uint32_t> expected(kScales);
    for (int gid = 0; gid < kScales; ++gid) {
        uint32_t word = 0;
        for (int j = 0; j < kGroup; ++j) {
            int lane = gid * kGroup + j;
            float y = acc[lane] * scales[gid] + bias[lane];
            int q = static_cast<int>(std::lrint(y * 4.0f));
            q = q < -8 ? -8 : (q > 7 ? 7 : q);
            word |= static_cast<uint32_t>(q & 0xF) << (j * 4);
        }
        expected[gid] = word;
    }

    float *d_input = nullptr;
    uint32_t *d_output = nullptr;
    cudaMalloc(&d_input, h_input.size() * sizeof(float));
    cudaMalloc(&d_output, expected.size() * sizeof(uint32_t));
    cudaMemcpy(d_input, h_input.data(), h_input.size() * sizeof(float), cudaMemcpyHostToDevice);

    pack_scale_epilogue_kernel<<<1, kScales>>>(d_input, d_output, kN);
    cudaDeviceSynchronize();

    std::vector<uint32_t> h_output(kScales);
    cudaMemcpy(h_output.data(), d_output, h_output.size() * sizeof(uint32_t), cudaMemcpyDeviceToHost);
    capture_output(h_output.data(), h_output.size() * sizeof(uint32_t));

    bool ok = true;
    for (int i = 0; i < kScales; ++i) {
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
