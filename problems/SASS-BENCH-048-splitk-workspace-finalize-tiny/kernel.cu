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
constexpr int kSlices = 2;
constexpr int kTermsPerSlice = 2;
constexpr int kThreads = 32;
constexpr int kN = kSlices * kTermsPerSlice * kElems * 2 + kGroups + kGroups;

__device__ __forceinline__ int clamp_u4(int x) {
    return max(0, min(15, x));
}

__global__ void splitk_workspace_finalize_tiny(
    const float *input, float *workspace, int *ready, uint32_t *output, int n
) {
    int tid = static_cast<int>(threadIdx.x);
    int cta = static_cast<int>(blockIdx.x);

    const float *lhs = input;
    const float *rhs = input + kSlices * kTermsPerSlice * kElems;
    const float *inv_scales = rhs + kSlices * kTermsPerSlice * kElems;
    const float *zero_points = inv_scales + kGroups;

    if (cta < kSlices) {
        if (tid < kElems) {
            int base = (cta * kTermsPerSlice * kElems) + tid;
            float acc = lhs[base] * rhs[base];
            acc = fmaf(lhs[base + kElems], rhs[base + kElems], acc);
            workspace[cta * kElems + tid] = acc;
        }
        __threadfence();
        if (tid == 0) {
            atomicExch(&ready[cta], 1);
        }
        return;
    }

    if (tid == 0) {
        while (atomicAdd(&ready[0], 0) == 0 || atomicAdd(&ready[1], 0) == 0) {
        }
    }
    __syncthreads();

    if (tid < kGroups) {
        float inv_scale = inv_scales[tid];
        float zero = zero_points[tid];
        uint32_t word = 0;
#pragma unroll
        for (int j = 0; j < kGroup; ++j) {
            int idx = tid * kGroup + j;
            float total = workspace[idx] + workspace[kElems + idx];
            int q = clamp_u4(__float2int_rn(total * inv_scale + zero));
            word |= static_cast<uint32_t>(q & 0xF) << (j * 4);
        }
        output[tid] = word;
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

    const float *lhs = h_input.data();
    const float *rhs = h_input.data() + kSlices * kTermsPerSlice * kElems;
    const float *inv_scales = rhs + kSlices * kTermsPerSlice * kElems;
    const float *zero_points = inv_scales + kGroups;

    std::vector<float> workspace_ref(kSlices * kElems);
    for (int s = 0; s < kSlices; ++s) {
        for (int i = 0; i < kElems; ++i) {
            int base = s * kTermsPerSlice * kElems + i;
            float acc = lhs[base] * rhs[base];
            acc = std::fma(lhs[base + kElems], rhs[base + kElems], acc);
            workspace_ref[s * kElems + i] = acc;
        }
    }

    std::vector<uint32_t> expected(kGroups);
    for (int g = 0; g < kGroups; ++g) {
        uint32_t word = 0;
        for (int j = 0; j < kGroup; ++j) {
            int idx = g * kGroup + j;
            float total = workspace_ref[idx] + workspace_ref[kElems + idx];
            int q = static_cast<int>(std::lrint(total * inv_scales[g] + zero_points[g]));
            q = q < 0 ? 0 : (q > 15 ? 15 : q);
            word |= static_cast<uint32_t>(q & 0xF) << (j * 4);
        }
        expected[g] = word;
    }

    float *d_input = nullptr;
    float *d_workspace = nullptr;
    int *d_ready = nullptr;
    uint32_t *d_output = nullptr;
    cudaMalloc(&d_input, h_input.size() * sizeof(float));
    cudaMalloc(&d_workspace, workspace_ref.size() * sizeof(float));
    cudaMalloc(&d_ready, kSlices * sizeof(int));
    cudaMalloc(&d_output, expected.size() * sizeof(uint32_t));
    cudaMemcpy(d_input, h_input.data(), h_input.size() * sizeof(float), cudaMemcpyHostToDevice);
    cudaMemset(d_workspace, 0, workspace_ref.size() * sizeof(float));
    cudaMemset(d_ready, 0, kSlices * sizeof(int));
    cudaMemset(d_output, 0, expected.size() * sizeof(uint32_t));

    splitk_workspace_finalize_tiny<<<3, kThreads>>>(d_input, d_workspace, d_ready, d_output, kN);
    cudaDeviceSynchronize();

    std::vector<uint32_t> h_output(expected.size());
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
    cudaFree(d_workspace);
    cudaFree(d_ready);
    cudaFree(d_output);
    return ok ? 0 : 1;
}
