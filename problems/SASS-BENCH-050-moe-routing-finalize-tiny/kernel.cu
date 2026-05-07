#include <cuda_runtime.h>

#include <cmath>
#include <cstdio>
#include <cstdlib>
#include <vector>
#include "../common_host.cuh"

namespace {

constexpr int kProducerCtas = 2;
constexpr int kTokensPerCta = 32;
constexpr int kExperts = 4;
constexpr int kTotalTokens = kProducerCtas * kTokensPerCta;
constexpr int kInputInts = kTotalTokens * 2;
constexpr int kOutputInts = kExperts * 2;

__global__ void moe_routing_finalize_tiny_kernel(
    const int *input, int *workspace, int *counts, int *ready, int *output, int n) {
    int tid = threadIdx.x;
    int cta = blockIdx.x;
    const int *expert_ids = input;
    const int *scores = input + kTotalTokens;

    if (cta < kProducerCtas) {
        int token = cta * kTokensPerCta + tid;
        if (token < n / 2) {
            int expert = expert_ids[token] & (kExperts - 1);
            int score = scores[token];
            int biased = score + 2048 + ((tid & 3) << 5);
            int clipped = biased < 0 ? 0 : (biased > 4095 ? 4095 : biased);
            int packed = (expert << 28) | (clipped << 16) | token;
            workspace[token] = packed;
            atomicAdd(&counts[expert], 1);
        }
        __syncthreads();
        if (tid == 0) {
            __threadfence();
            atomicExch(&ready[cta], 1);
        }
        return;
    }

    if (tid < kProducerCtas) {
        while (atomicAdd(&ready[tid], 0) == 0) {
        }
    }
    __syncthreads();

    if (tid < kExperts) {
        int count = counts[tid];
        int prefix = 0;
        #pragma unroll
        for (int i = 0; i < tid; ++i) {
            prefix += counts[i];
        }
        output[tid] = count;
        output[tid + kExperts] = prefix;
    }
}

void check(cudaError_t err, const char *what) {
    if (err != cudaSuccess) {
        std::fprintf(stderr, "%s failed: %s\n", what, cudaGetErrorString(err));
        std::exit(1);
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
    int n = static_cast<int>(fsize / sizeof(int)) - 1;
    if (n != kInputInts) {
        std::fprintf(stderr, "Unexpected input size: %d\n", n);
        return 1;
    }

    std::vector<int> h_input(n);
    if (std::fread(h_input.data(), sizeof(int), n, f) != static_cast<size_t>(n)) {
        std::fprintf(stderr, "Failed to read input payload\n");
        return 1;
    }
    int n_check = 0;
    if (std::fread(&n_check, sizeof(int), 1, f) != 1) {
        std::fprintf(stderr, "Failed to read trailer\n");
        return 1;
    }
    std::fclose(f);
    if (n_check != n) {
        std::fprintf(stderr, "N mismatch: %d vs %d\n", n_check, n);
        return 1;
    }

    std::vector<int> expected(kOutputInts, 0);
    for (int token = 0; token < kTotalTokens; ++token) {
        int expert = h_input[token] & (kExperts - 1);
        expected[expert] += 1;
    }
    for (int expert = 1; expert < kExperts; ++expert) {
        expected[kExperts + expert] = expected[kExperts + expert - 1] + expected[expert - 1];
    }

    int *d_input = nullptr;
    int *d_workspace = nullptr;
    int *d_counts = nullptr;
    int *d_ready = nullptr;
    int *d_output = nullptr;
    check(cudaMalloc(&d_input, n * sizeof(int)), "cudaMalloc(d_input)");
    check(cudaMalloc(&d_workspace, kTotalTokens * sizeof(int)), "cudaMalloc(d_workspace)");
    check(cudaMalloc(&d_counts, kExperts * sizeof(int)), "cudaMalloc(d_counts)");
    check(cudaMalloc(&d_ready, kProducerCtas * sizeof(int)), "cudaMalloc(d_ready)");
    check(cudaMalloc(&d_output, kOutputInts * sizeof(int)), "cudaMalloc(d_output)");

    check(cudaMemcpy(d_input, h_input.data(), n * sizeof(int), cudaMemcpyHostToDevice),
          "cudaMemcpy(d_input)");
    check(cudaMemset(d_workspace, 0, kTotalTokens * sizeof(int)), "cudaMemset(d_workspace)");
    check(cudaMemset(d_counts, 0, kExperts * sizeof(int)), "cudaMemset(d_counts)");
    check(cudaMemset(d_ready, 0, kProducerCtas * sizeof(int)), "cudaMemset(d_ready)");
    check(cudaMemset(d_output, 0, kOutputInts * sizeof(int)), "cudaMemset(d_output)");

    moe_routing_finalize_tiny_kernel<<<3, 32>>>(d_input, d_workspace, d_counts, d_ready, d_output, n);
    check(cudaGetLastError(), "kernel launch");
    check(cudaDeviceSynchronize(), "cudaDeviceSynchronize");

    std::vector<int> h_output(kOutputInts, 0);
    check(cudaMemcpy(h_output.data(), d_output, kOutputInts * sizeof(int), cudaMemcpyDeviceToHost),
          "cudaMemcpy(d_output)");
    capture_output(h_output.data(), kOutputInts * sizeof(int));

    bool ok = true;
    for (int i = 0; i < kOutputInts; ++i) {
        if (h_output[i] != expected[i]) {
            ok = false;
            std::fprintf(stderr, "Mismatch at %d: got %d expected %d\n", i, h_output[i], expected[i]);
        }
    }

    std::printf("%s\n", ok ? "PASS" : "FAIL");

    cudaFree(d_input);
    cudaFree(d_workspace);
    cudaFree(d_counts);
    cudaFree(d_ready);
    cudaFree(d_output);
    return ok ? 0 : 1;
}
