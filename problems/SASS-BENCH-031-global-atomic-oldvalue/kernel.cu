/**
 * Deterministic global atomic contention plus old-value semantics.
 *
 * Phase A: each CTA performs contended atomicAdd operations into its own
 * dedicated global 4-counter slice. Those totals are deterministic even though
 * the updates contend within the CTA.
 *
 * Phase B: CTA 0 publishes shared counters first, then CTA 1 waits on a ready
 * flag and performs atomicAdd on the same four counters. The returned old value
 * for CTA 1 is therefore deterministic and becomes part of the output.
 *
 * Usage: kernel <input.bin>
 *   input.bin: 64 int32 values followed by int32 n trailer
 */

#include <cstdio>
#include <cstdlib>
#include <cstring>
#include "../common_host.cuh"

constexpr int CTAS = 2;
constexpr int LANES = 32;
constexpr int BUCKETS = 4;
constexpr int N = CTAS * LANES;

__global__ void global_atomic_oldvalue(
    const int *data, int *phase_totals, int *counters, int *ready, int *output, int n
) {
    int tid = threadIdx.x;
    int cta = blockIdx.x;
    int idx = cta * LANES + tid;
    if (cta >= CTAS || tid >= LANES || idx >= n) {
        return;
    }

    int v = data[idx];
    int bucket = ((tid >> 1) ^ cta) & 3;
    int delta0 = ((v ^ (tid * 17 + cta * 29)) & 31) + 1;
    atomicAdd(&phase_totals[cta * BUCKETS + bucket], delta0);

    __syncthreads();

    if (tid >= BUCKETS) {
        return;
    }

    int local_total = phase_totals[cta * BUCKETS + tid];
    int delta1 = local_total + (cta == 0 ? (tid + 1) * 7 : (tid + 1) * 11);

    if (cta == 1 && tid == 0) {
        while (atomicAdd(ready, 0) == 0) {
        }
    }
    __syncthreads();

    int old = atomicAdd(&counters[tid], delta1);
    int signature = old ^ (delta1 << 1) ^ (cta == 0 ? 0x1234 : 0x4321) ^ (tid * 9);
    output[cta * BUCKETS + tid] = signature;

    __syncthreads();

    if (cta == 0 && tid == 0) {
        __threadfence();
        atomicExch(ready, 1);
    }

    if (cta == 1) {
        __syncthreads();
        output[CTAS * BUCKETS + tid] = counters[tid];
    }
}

static void reference(
    const int *data, int *phase_totals, int *counters, int *output
) {
    memset(phase_totals, 0, sizeof(int) * CTAS * BUCKETS);
    memset(counters, 0, sizeof(int) * BUCKETS);
    memset(output, 0, sizeof(int) * (CTAS * BUCKETS + BUCKETS));

    for (int cta = 0; cta < CTAS; cta++) {
        for (int tid = 0; tid < LANES; tid++) {
            int idx = cta * LANES + tid;
            int v = data[idx];
            int bucket = ((tid >> 1) ^ cta) & 3;
            int delta0 = ((v ^ (tid * 17 + cta * 29)) & 31) + 1;
            phase_totals[cta * BUCKETS + bucket] += delta0;
        }
    }

    for (int tid = 0; tid < BUCKETS; tid++) {
        int delta1 = phase_totals[tid] + (tid + 1) * 7;
        int old = counters[tid];
        counters[tid] += delta1;
        output[tid] = old ^ (delta1 << 1) ^ 0x1234 ^ (tid * 9);
    }
    for (int tid = 0; tid < BUCKETS; tid++) {
        int delta1 = phase_totals[BUCKETS + tid] + (tid + 1) * 11;
        int old = counters[tid];
        counters[tid] += delta1;
        output[BUCKETS + tid] = old ^ (delta1 << 1) ^ 0x4321 ^ (tid * 9);
        output[CTAS * BUCKETS + tid] = counters[tid];
    }
}

int main(int argc, char **argv) {
    if (argc < 2) {
        fprintf(stderr, "Usage: %s <input.bin>\n", argv[0]);
        return 1;
    }

    FILE *f = fopen(argv[1], "rb");
    if (!f) {
        fprintf(stderr, "Cannot open %s\n", argv[1]);
        return 1;
    }

    fseek(f, 0, SEEK_END);
    long fsize = ftell(f);
    fseek(f, 0, SEEK_SET);
    int n = (int)(fsize / sizeof(int)) - 1;
    if (n != N) {
        fprintf(stderr, "Unexpected input length %d\n", n);
        fclose(f);
        return 1;
    }

    int h_data[N] = {0};
    fread(h_data, sizeof(int), N, f);
    int trailer = 0;
    fread(&trailer, sizeof(int), 1, f);
    fclose(f);
    if (trailer != N) {
        fprintf(stderr, "Unexpected trailer %d\n", trailer);
        return 1;
    }

    int h_expected_phase[CTAS * BUCKETS] = {0};
    int h_expected_counters[BUCKETS] = {0};
    int h_expected_output[CTAS * BUCKETS + BUCKETS] = {0};
    reference(h_data, h_expected_phase, h_expected_counters, h_expected_output);

    int *d_data = nullptr;
    int *d_phase = nullptr;
    int *d_counters = nullptr;
    int *d_ready = nullptr;
    int *d_output = nullptr;
    int h_output[CTAS * BUCKETS + BUCKETS] = {0};
    cudaMalloc(&d_data, sizeof(h_data));
    cudaMalloc(&d_phase, sizeof(h_expected_phase));
    cudaMalloc(&d_counters, sizeof(h_expected_counters));
    cudaMalloc(&d_ready, sizeof(int));
    cudaMalloc(&d_output, sizeof(h_output));
    cudaMemcpy(d_data, h_data, sizeof(h_data), cudaMemcpyHostToDevice);
    cudaMemset(d_phase, 0, sizeof(h_expected_phase));
    cudaMemset(d_counters, 0, sizeof(h_expected_counters));
    cudaMemset(d_ready, 0, sizeof(int));
    cudaMemset(d_output, 0, sizeof(h_output));

    global_atomic_oldvalue<<<CTAS, LANES>>>(d_data, d_phase, d_counters, d_ready, d_output, N);
    cudaDeviceSynchronize();
    cudaMemcpy(h_output, d_output, sizeof(h_output), cudaMemcpyDeviceToHost);
    capture_output(h_output, sizeof(h_output));

    bool pass = memcmp(h_output, h_expected_output, sizeof(h_output)) == 0;
    printf("Global atomic old-value output match: %s — %s\n", pass ? "yes" : "no", pass ? "PASS" : "FAIL");
    if (!pass) {
        for (int i = 0; i < CTAS * BUCKETS + BUCKETS; i++) {
            if (h_output[i] != h_expected_output[i]) {
                printf("First mismatch at output[%d]: got %d expected %d\n", i, h_output[i], h_expected_output[i]);
                break;
            }
        }
    }

    cudaFree(d_data);
    cudaFree(d_phase);
    cudaFree(d_counters);
    cudaFree(d_ready);
    cudaFree(d_output);
    return pass ? 0 : 1;
}
