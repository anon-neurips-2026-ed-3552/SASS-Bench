#include <cmath>
#include <cstdint>
#include <cstdio>
#include <cstdlib>
#include <vector>

#include <cuda_runtime.h>
#include "../common_host.cuh"

namespace {
constexpr int kLanes = 32;
constexpr int kN = kLanes * 4;

__device__ __forceinline__ int clamp_int8(int x) {
    return max(-128, min(127, x));
}

__global__ void quant_epilogue_tiny_kernel(const float *input, uint8_t *output, int n) {
    int lane = static_cast<int>(threadIdx.x);
    if (lane >= kLanes) {
        return;
    }

    const float *acc = input;
    const float *scale = input + kLanes;
    const float *bias = input + 2 * kLanes;

    float y = acc[lane] * scale[lane] + bias[lane];
    int q = __float2int_rn(y * 16.0f);
    q = clamp_int8(q);
    output[lane] = static_cast<uint8_t>(q & 0xFF);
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
    const float *scale = h_input.data() + kLanes;
    const float *bias = h_input.data() + 2 * kLanes;

    std::vector<uint8_t> expected(kLanes);
    for (int i = 0; i < kLanes; ++i) {
        float y = acc[i] * scale[i] + bias[i];
        int q = static_cast<int>(std::lrint(y * 16.0f));
        q = q < -128 ? -128 : (q > 127 ? 127 : q);
        expected[i] = static_cast<uint8_t>(q & 0xFF);
    }

    float *d_input = nullptr;
    uint8_t *d_output = nullptr;
    cudaMalloc(&d_input, h_input.size() * sizeof(float));
    cudaMalloc(&d_output, expected.size() * sizeof(uint8_t));
    cudaMemcpy(d_input, h_input.data(), h_input.size() * sizeof(float), cudaMemcpyHostToDevice);

    quant_epilogue_tiny_kernel<<<1, 32>>>(d_input, d_output, kN);
    cudaDeviceSynchronize();

    std::vector<uint8_t> h_output(kLanes);
    cudaMemcpy(h_output.data(), d_output, h_output.size() * sizeof(uint8_t), cudaMemcpyDeviceToHost);
    capture_output(h_output.data(), h_output.size() * sizeof(uint8_t));

    bool ok = true;
    for (int i = 0; i < kLanes; ++i) {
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
