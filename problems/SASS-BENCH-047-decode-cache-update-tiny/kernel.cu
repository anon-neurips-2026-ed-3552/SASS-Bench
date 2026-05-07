#include <cstdio>
#include <cstdlib>
#include <vector>

#include <cuda_runtime.h>
#include "../common_host.cuh"

namespace {
constexpr int kLanes = 32;
constexpr int kDim = 4;
constexpr int kLogicalPages = 8;
constexpr int kPhysicalPages = 8;
constexpr int kPageSize = 4;
constexpr int kStride = kDim * 2;
constexpr int kCacheSize = kPhysicalPages * kPageSize * kStride;
constexpr int kN = kLanes + kLogicalPages + kLanes * kDim + kLanes * kDim + kCacheSize;

__global__ void decode_cache_update_tiny_kernel(const int *input, int *output, int n) {
    int lane = static_cast<int>(threadIdx.x);
    if (lane >= kLanes) {
        return;
    }

    const int *tokens = input;
    const int *page_table = input + kLanes;
    const int *k_in = page_table + kLogicalPages;
    const int *v_in = k_in + kLanes * kDim;
    int token = tokens[lane];
    int logical_page = token >> 2;
    int slot = token & 3;
    int phys = page_table[logical_page];
    int base = ((phys << 2) + slot) * kStride;
    int lane_base = lane * kDim;

#pragma unroll
    for (int d = 0; d < kDim; ++d) {
        int k_val = k_in[lane_base + d] + ((slot + 1) << d) - logical_page;
        int v_val = v_in[lane_base + d] - ((phys + 1) * (d + 1)) + (lane & 3);
        output[base + d] = k_val;
        output[base + kDim + d] = v_val;
    }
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

    const int *tokens = h_input.data();
    const int *page_table = h_input.data() + kLanes;
    const int *k_in = h_input.data() + kLanes + kLogicalPages;
    const int *v_in = k_in + kLanes * kDim;
    const int *cache_init = v_in + kLanes * kDim;

    std::vector<int> expected(cache_init, cache_init + kCacheSize);
    for (int lane = 0; lane < kLanes; ++lane) {
        int token = tokens[lane];
        int logical_page = token / kPageSize;
        int slot = token % kPageSize;
        int phys = page_table[logical_page];
        int base = (phys * kPageSize + slot) * kStride;
        int lane_base = lane * kDim;
        for (int d = 0; d < kDim; ++d) {
            int k_val = k_in[lane_base + d] + ((slot + 1) << d) - logical_page;
            int v_val = v_in[lane_base + d] - ((phys + 1) * (d + 1)) + (lane & 3);
            expected[base + d] = k_val;
            expected[base + kDim + d] = v_val;
        }
    }

    int *d_input = nullptr;
    int *d_output = nullptr;
    cudaMalloc(&d_input, h_input.size() * sizeof(int));
    cudaMalloc(&d_output, expected.size() * sizeof(int));
    cudaMemcpy(d_input, h_input.data(), h_input.size() * sizeof(int), cudaMemcpyHostToDevice);
    cudaMemcpy(d_output, cache_init, expected.size() * sizeof(int), cudaMemcpyHostToDevice);

    decode_cache_update_tiny_kernel<<<1, kLanes>>>(d_input, d_output, kN);
    cudaDeviceSynchronize();

    std::vector<int> h_output(expected.size());
    cudaMemcpy(h_output.data(), d_output, h_output.size() * sizeof(int), cudaMemcpyDeviceToHost);
    capture_output(h_output.data(), h_output.size() * sizeof(int));

    bool ok = true;
    for (int i = 0; i < static_cast<int>(expected.size()); ++i) {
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
