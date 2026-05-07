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
constexpr int kN = kLanes + kLanes + kLogicalPages + kLanes * kDim + kLanes * kDim;

__global__ void cache_publish_consume_tiny_kernel(
    const int *input, int *cache, int *ready, int *output, int n
) {
    int tid = static_cast<int>(threadIdx.x);
    int cta = static_cast<int>(blockIdx.x);
    if (tid >= kLanes) {
        return;
    }

    const int *produce_tokens = input;
    const int *consume_tokens = input + kLanes;
    const int *page_table = consume_tokens + kLanes;
    const int *k_in = page_table + kLogicalPages;
    const int *v_in = k_in + kLanes * kDim;

    if (cta == 1) {
        int token = produce_tokens[tid];
        int logical_page = token >> 2;
        int slot = token & 3;
        int phys = page_table[logical_page];
        int base = ((phys << 2) + slot) * kStride;
        int lane_base = tid * kDim;

#pragma unroll
        for (int d = 0; d < kDim; ++d) {
            int k_val = k_in[lane_base + d] + (logical_page << d) - (slot * (d + 1));
            int v_val = v_in[lane_base + d] - (phys * (d + 2)) + ((tid & 3) << d);
            cache[base + d] = k_val;
            cache[base + kDim + d] = v_val;
        }
        __threadfence();
        if (tid == 0) {
            atomicExch(ready, 1);
        }
        return;
    }

    if (tid == 0) {
        while (atomicAdd(ready, 0) == 0) {
        }
    }
    __syncthreads();

    int token = consume_tokens[tid];
    int logical_page = token >> 2;
    int slot = token & 3;
    int phys = page_table[logical_page];
    int base = ((phys << 2) + slot) * kStride;

    int k0 = cache[base + 0];
    int k1 = cache[base + 1];
    int v2 = cache[base + 6];
    int v3 = cache[base + 7];
    output[tid] = k0 + 2 * k1 - v2 + 3 * v3 + logical_page - phys;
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

    const int *produce_tokens = h_input.data();
    const int *consume_tokens = h_input.data() + kLanes;
    const int *page_table = h_input.data() + 2 * kLanes;
    const int *k_in = h_input.data() + 2 * kLanes + kLogicalPages;
    const int *v_in = k_in + kLanes * kDim;

    std::vector<int> cache_ref(kCacheSize, -9999);
    for (int tid = 0; tid < kLanes; ++tid) {
        int token = produce_tokens[tid];
        int logical_page = token / kPageSize;
        int slot = token % kPageSize;
        int phys = page_table[logical_page];
        int base = (phys * kPageSize + slot) * kStride;
        int lane_base = tid * kDim;
        for (int d = 0; d < kDim; ++d) {
            int k_val = k_in[lane_base + d] + (logical_page << d) - (slot * (d + 1));
            int v_val = v_in[lane_base + d] - (phys * (d + 2)) + ((tid & 3) << d);
            cache_ref[base + d] = k_val;
            cache_ref[base + kDim + d] = v_val;
        }
    }

    std::vector<int> expected(kLanes);
    for (int tid = 0; tid < kLanes; ++tid) {
        int token = consume_tokens[tid];
        int logical_page = token / kPageSize;
        int slot = token % kPageSize;
        int phys = page_table[logical_page];
        int base = (phys * kPageSize + slot) * kStride;
        int k0 = cache_ref[base + 0];
        int k1 = cache_ref[base + 1];
        int v2 = cache_ref[base + 6];
        int v3 = cache_ref[base + 7];
        expected[tid] = k0 + 2 * k1 - v2 + 3 * v3 + logical_page - phys;
    }

    int *d_input = nullptr;
    int *d_cache = nullptr;
    int *d_ready = nullptr;
    int *d_output = nullptr;
    cudaMalloc(&d_input, h_input.size() * sizeof(int));
    cudaMalloc(&d_cache, cache_ref.size() * sizeof(int));
    cudaMalloc(&d_ready, sizeof(int));
    cudaMalloc(&d_output, expected.size() * sizeof(int));
    cudaMemcpy(d_input, h_input.data(), h_input.size() * sizeof(int), cudaMemcpyHostToDevice);
    cudaMemset(d_cache, 0xA5, cache_ref.size() * sizeof(int));
    cudaMemset(d_ready, 0, sizeof(int));
    cudaMemset(d_output, 0, expected.size() * sizeof(int));

    cache_publish_consume_tiny_kernel<<<2, kLanes>>>(d_input, d_cache, d_ready, d_output, kN);
    cudaDeviceSynchronize();

    std::vector<int> h_output(expected.size());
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
    cudaFree(d_cache);
    cudaFree(d_ready);
    cudaFree(d_output);
    return ok ? 0 : 1;
}
