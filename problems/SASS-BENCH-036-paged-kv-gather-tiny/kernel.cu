#include <cstdio>
#include <cstdlib>
#include <vector>

#include <cuda_runtime.h>
#include "../common_host.cuh"

namespace {
constexpr int kRequests = 32;
constexpr int kLogicalPages = 8;
constexpr int kPhysicalPages = 8;
constexpr int kPageSize = 4;
constexpr int kKvStride = 8;
constexpr int kN = kRequests + kLogicalPages + kPhysicalPages * kPageSize * kKvStride;

__global__ void paged_kv_gather_tiny_kernel(const int *input, int *output, int n) {
    int lane = static_cast<int>(threadIdx.x);
    if (lane >= kRequests) {
        return;
    }

    const int *queries = input;
    const int *page_table = input + kRequests;
    const int *cache = input + kRequests + kLogicalPages;

    int token = queries[lane];
    int logical_page = token >> 2;
    int slot = token & 3;
    int phys = page_table[logical_page];
    int base = ((phys << 2) + slot) * kKvStride;
    int k0 = cache[base + 0];
    int k1 = cache[base + 1];
    int v2 = cache[base + 6];
    int v3 = cache[base + 7];
    output[lane] = k0 + (k1 << 1) - v2 + (v3 * 3) + lane;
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

    const int *queries = h_input.data();
    const int *page_table = h_input.data() + kRequests;
    const int *cache = h_input.data() + kRequests + kLogicalPages;

    std::vector<int> expected(kRequests);
    for (int lane = 0; lane < kRequests; ++lane) {
        int token = queries[lane];
        int logical_page = token / kPageSize;
        int slot = token % kPageSize;
        int phys = page_table[logical_page];
        int base = (phys * kPageSize + slot) * kKvStride;
        int k0 = cache[base + 0];
        int k1 = cache[base + 1];
        int v2 = cache[base + 6];
        int v3 = cache[base + 7];
        expected[lane] = k0 + 2 * k1 - v2 + 3 * v3 + lane;
    }

    int *d_input = nullptr;
    int *d_output = nullptr;
    cudaMalloc(&d_input, h_input.size() * sizeof(int));
    cudaMalloc(&d_output, expected.size() * sizeof(int));
    cudaMemcpy(d_input, h_input.data(), h_input.size() * sizeof(int), cudaMemcpyHostToDevice);

    paged_kv_gather_tiny_kernel<<<1, 32>>>(d_input, d_output, kN);
    cudaDeviceSynchronize();

    std::vector<int> h_output(kRequests);
    cudaMemcpy(h_output.data(), d_output, h_output.size() * sizeof(int), cudaMemcpyDeviceToHost);
    capture_output(h_output.data(), h_output.size() * sizeof(int));

    bool ok = true;
    for (int i = 0; i < kRequests; ++i) {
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
