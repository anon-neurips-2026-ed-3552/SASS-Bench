#include <cmath>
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
constexpr int kKvStride = kDim;
constexpr int kN = kDim + kLanes + kLogicalPages + kPhysicalPages * kPageSize * kKvStride;
constexpr float kScale = 0.25f;
constexpr float kLog2e = 1.4426950408889634f;

__global__ void paged_online_softmax_tiny_kernel(const float *input, int *output, int n) {
    int lane = static_cast<int>(threadIdx.x);
    if (lane >= kLanes) {
        return;
    }

    const float *query = input;
    const float *token_buf = input + kDim;
    const float *page_table_buf = token_buf + kLanes;
    const float *cache = page_table_buf + kLogicalPages;

    int token = __float2int_rn(token_buf[lane]);
    int logical_page = token >> 2;
    int slot = token & 3;
    int phys = __float2int_rn(page_table_buf[logical_page]);
    int base = ((phys << 2) + slot) * kKvStride;

    float score = 0.0f;
#pragma unroll
    for (int dim = 0; dim < kDim; ++dim) {
        score += query[dim] * cache[base + dim];
    }
    score *= kScale;

    float max_score = score;
    for (int offset = 16; offset > 0; offset >>= 1) {
        float other = __shfl_down_sync(0xFFFFFFFFu, max_score, offset);
        max_score = fmaxf(max_score, other);
    }
    max_score = __shfl_sync(0xFFFFFFFFu, max_score, 0);

    float exp_score = exp2f((score - max_score) * kLog2e);
    float denom = exp_score;
    for (int offset = 16; offset > 0; offset >>= 1) {
        denom += __shfl_down_sync(0xFFFFFFFFu, denom, offset);
    }
    denom = __shfl_sync(0xFFFFFFFFu, denom, 0);

    float prob = exp_score / denom;
    output[lane] = __float2int_rn(prob * 4096.0f);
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

    const float *query = h_input.data();
    const float *token_buf = h_input.data() + kDim;
    const float *page_table_buf = token_buf + kLanes;
    const float *cache = page_table_buf + kLogicalPages;

    std::vector<float> scores(kLanes);
    for (int lane = 0; lane < kLanes; ++lane) {
        int token = static_cast<int>(std::lrint(token_buf[lane]));
        int logical_page = token / kPageSize;
        int slot = token % kPageSize;
        int phys = static_cast<int>(std::lrint(page_table_buf[logical_page]));
        int base = (phys * kPageSize + slot) * kKvStride;
        float score = 0.0f;
        for (int dim = 0; dim < kDim; ++dim) {
            score += query[dim] * cache[base + dim];
        }
        scores[lane] = score * kScale;
    }
    float max_score = scores[0];
    for (int lane = 1; lane < kLanes; ++lane) {
        max_score = std::fmax(max_score, scores[lane]);
    }
    std::vector<float> exps(kLanes);
    float denom = 0.0f;
    for (int lane = 0; lane < kLanes; ++lane) {
        exps[lane] = std::exp2((scores[lane] - max_score) * kLog2e);
        denom += exps[lane];
    }
    std::vector<int> expected(kLanes);
    for (int lane = 0; lane < kLanes; ++lane) {
        expected[lane] = static_cast<int>(std::lrint((exps[lane] / denom) * 4096.0f));
    }

    float *d_input = nullptr;
    int *d_output = nullptr;
    cudaMalloc(&d_input, h_input.size() * sizeof(float));
    cudaMalloc(&d_output, expected.size() * sizeof(int));
    cudaMemcpy(d_input, h_input.data(), h_input.size() * sizeof(float), cudaMemcpyHostToDevice);

    paged_online_softmax_tiny_kernel<<<1, 32>>>(d_input, d_output, kN);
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
