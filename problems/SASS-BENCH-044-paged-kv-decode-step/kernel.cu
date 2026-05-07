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
constexpr int kStride = kDim;
constexpr int kN = kDim + kLanes + kLanes + kLogicalPages + kPhysicalPages * kPageSize * kStride * 2;
constexpr float kScale = 0.25f;
constexpr float kLog2e = 1.4426950408889634f;

__device__ __forceinline__ float warp_reduce_max(float x) {
    for (int offset = 16; offset > 0; offset >>= 1) {
        float other = __shfl_down_sync(0xFFFFFFFFu, x, offset);
        x = fmaxf(x, other);
    }
    return __shfl_sync(0xFFFFFFFFu, x, 0);
}

__device__ __forceinline__ float warp_reduce_sum(float x) {
    for (int offset = 16; offset > 0; offset >>= 1) {
        x += __shfl_down_sync(0xFFFFFFFFu, x, offset);
    }
    return __shfl_sync(0xFFFFFFFFu, x, 0);
}

__global__ void paged_kv_decode_step_kernel(const float *input, int *output, int n) {
    int lane = static_cast<int>(threadIdx.x);
    if (lane >= kLanes) {
        return;
    }

    const float *query = input;
    const float *token_buf0 = input + kDim;
    const float *token_buf1 = token_buf0 + kLanes;
    const float *page_table_buf = token_buf1 + kLanes;
    const float *keys = page_table_buf + kLogicalPages;
    const float *vals = keys + kPhysicalPages * kPageSize * kStride;

    float running_max = -INFINITY;
    float running_denom = 0.0f;
    float running_ctx[kDim] = {0.0f, 0.0f, 0.0f, 0.0f};

    for (int phase = 0; phase < 2; ++phase) {
        const float *token_buf = phase == 0 ? token_buf0 : token_buf1;
        int token = __float2int_rn(token_buf[lane]);
        int logical_page = token >> 2;
        int slot = token & 3;
        int phys = __float2int_rn(page_table_buf[logical_page]);
        int base = ((phys << 2) + slot) * kStride;

        float score = 0.0f;
#pragma unroll
        for (int d = 0; d < kDim; ++d) {
            score += query[d] * keys[base + d];
        }
        score *= kScale;

        float phase_max = warp_reduce_max(score);
        float new_max = fmaxf(running_max, phase_max);
        float carry = running_denom == 0.0f ? 0.0f : exp2f((running_max - new_max) * kLog2e);
        float weight = exp2f((score - new_max) * kLog2e);
        float phase_sum = warp_reduce_sum(weight);

        float next_ctx[kDim];
#pragma unroll
        for (int d = 0; d < kDim; ++d) {
            float phase_ctx = warp_reduce_sum(weight * vals[base + d]);
            next_ctx[d] = running_ctx[d] * carry + phase_ctx;
        }

        running_denom = running_denom * carry + phase_sum;
        running_max = new_max;
#pragma unroll
        for (int d = 0; d < kDim; ++d) {
            running_ctx[d] = next_ctx[d];
        }
    }

    if (lane == 0) {
#pragma unroll
        for (int d = 0; d < kDim; ++d) {
            float out = running_ctx[d] / running_denom;
            output[d] = __float2int_rn(out * 1024.0f);
        }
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
    const float *token_buf0 = h_input.data() + kDim;
    const float *token_buf1 = token_buf0 + kLanes;
    const float *page_table_buf = token_buf1 + kLanes;
    const float *keys = page_table_buf + kLogicalPages;
    const float *vals = keys + kPhysicalPages * kPageSize * kStride;

    float running_max = -INFINITY;
    float running_denom = 0.0f;
    float running_ctx[kDim] = {0.0f, 0.0f, 0.0f, 0.0f};

    for (int phase = 0; phase < 2; ++phase) {
        const float *token_buf = phase == 0 ? token_buf0 : token_buf1;
        std::vector<float> scores(kLanes);
        std::vector<int> bases(kLanes);
        for (int lane = 0; lane < kLanes; ++lane) {
            int token = static_cast<int>(std::lrint(token_buf[lane]));
            int logical_page = token / kPageSize;
            int slot = token % kPageSize;
            int phys = static_cast<int>(std::lrint(page_table_buf[logical_page]));
            int base = (phys * kPageSize + slot) * kStride;
            bases[lane] = base;
            float score = 0.0f;
            for (int d = 0; d < kDim; ++d) {
                score += query[d] * keys[base + d];
            }
            scores[lane] = score * kScale;
        }

        float phase_max = scores[0];
        for (int lane = 1; lane < kLanes; ++lane) {
            phase_max = std::fmax(phase_max, scores[lane]);
        }
        float new_max = std::fmax(running_max, phase_max);
        float carry = running_denom == 0.0f ? 0.0f : std::exp2((running_max - new_max) * kLog2e);

        float phase_sum = 0.0f;
        float phase_ctx[kDim] = {0.0f, 0.0f, 0.0f, 0.0f};
        for (int lane = 0; lane < kLanes; ++lane) {
            float weight = std::exp2((scores[lane] - new_max) * kLog2e);
            phase_sum += weight;
            for (int d = 0; d < kDim; ++d) {
                phase_ctx[d] += weight * vals[bases[lane] + d];
            }
        }

        running_denom = running_denom * carry + phase_sum;
        for (int d = 0; d < kDim; ++d) {
            running_ctx[d] = running_ctx[d] * carry + phase_ctx[d];
        }
        running_max = new_max;
    }

    std::vector<int> expected(kDim);
    for (int d = 0; d < kDim; ++d) {
        expected[d] = static_cast<int>(std::lrint((running_ctx[d] / running_denom) * 1024.0f));
    }

    float *d_input = nullptr;
    int *d_output = nullptr;
    cudaMalloc(&d_input, h_input.size() * sizeof(float));
    cudaMalloc(&d_output, expected.size() * sizeof(int));
    cudaMemcpy(d_input, h_input.data(), h_input.size() * sizeof(float), cudaMemcpyHostToDevice);

    paged_kv_decode_step_kernel<<<1, 32>>>(d_input, d_output, kN);
    cudaDeviceSynchronize();

    std::vector<int> h_output(kDim);
    cudaMemcpy(h_output.data(), d_output, h_output.size() * sizeof(int), cudaMemcpyDeviceToHost);
    capture_output(h_output.data(), h_output.size() * sizeof(int));

    bool ok = true;
    for (int i = 0; i < kDim; ++i) {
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
