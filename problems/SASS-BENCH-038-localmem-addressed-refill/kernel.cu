#include <cstdio>
#include <cstdlib>
#include <vector>

#include <cuda_runtime.h>
#include "../common_host.cuh"

namespace {
constexpr int kLanes = 32;
constexpr int kSlots = 8;
constexpr int kN = kLanes * 2;

__global__ void localmem_addressed_refill_kernel(const int *input, int *output, int n) {
    int lane = static_cast<int>(threadIdx.x);
    if (lane >= kLanes) {
        return;
    }

    int base = input[lane];
    int mix = input[kLanes + lane];

    volatile int spill[kSlots];
#pragma unroll
    for (int s = 0; s < kSlots; ++s) {
        spill[s] = base + s * ((lane & 3) + 5) - (mix & 7);
    }

    int idx0 = (mix ^ lane) & 7;
    int idx1 = ((mix >> 2) + (lane & 3) + 1) & 7;
    int a = spill[idx0];
    int b = spill[idx1];
    output[lane] = a * 3 - b + lane;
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
    int n_values = static_cast<int>(fsize / sizeof(int)) - 1;
    std::vector<int> h_input(n_values);
    std::fread(h_input.data(), sizeof(int), n_values, f);
    int n_check = 0;
    std::fread(&n_check, sizeof(int), 1, f);
    std::fclose(f);

    if (n_values != kN || n_check != kN) {
        std::fprintf(stderr, "Input shape mismatch: values=%d trailer=%d expected=%d\n", n_values, n_check, kN);
        return 1;
    }

    std::vector<int> expected(kLanes);
    for (int lane = 0; lane < kLanes; ++lane) {
        int base = h_input[lane];
        int mix = h_input[kLanes + lane];
        int spill[kSlots];
        for (int s = 0; s < kSlots; ++s) {
            spill[s] = base + s * ((lane & 3) + 5) - (mix & 7);
        }
        int idx0 = (mix ^ lane) & 7;
        int idx1 = ((mix >> 2) + (lane & 3) + 1) & 7;
        int a = spill[idx0];
        int b = spill[idx1];
        expected[lane] = a * 3 - b + lane;
    }

    int *d_input = nullptr;
    int *d_output = nullptr;
    cudaMalloc(&d_input, h_input.size() * sizeof(int));
    cudaMalloc(&d_output, expected.size() * sizeof(int));
    cudaMemcpy(d_input, h_input.data(), h_input.size() * sizeof(int), cudaMemcpyHostToDevice);

    localmem_addressed_refill_kernel<<<1, 32>>>(d_input, d_output, kN);
    cudaDeviceSynchronize();

    std::vector<int> h_output(kLanes);
    cudaMemcpy(h_output.data(), d_output, h_output.size() * sizeof(int), cudaMemcpyDeviceToHost);
    capture_output(h_output.data(), h_output.size() * sizeof(int));

    bool ok = true;
    for (int i = 0; i < kLanes; ++i) {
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
