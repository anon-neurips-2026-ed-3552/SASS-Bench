/**
 * Multi-CTA publish/poll with aliased output positions.
 *
 * CTA 1 publishes a 32-element transformed tile into mailbox[] and then sets a
 * ready flag. CTA 0 polls the flag, consumes mailbox[], mixes it with its own
 * local input tile, and writes the result into output at a permutation defined
 * by alias_map[].
 *
 * Usage: kernel <input.bin>
 *   input.bin: 64 data + 32 alias_map + int32 n
 */

#include <cstdio>
#include <cstdlib>
#include <cstring>
#include "../common_host.cuh"

constexpr int PER_CTA = 32;
constexpr int N_DATA = 64;
constexpr int N_ALIAS = 32;

__global__ void publish_poll_alias(
    const int *data, const int *alias_map, int *mailbox, int *output, int *ready, int n
) {
    int tid = threadIdx.x;
    int cta = blockIdx.x;
    int data_idx = cta * PER_CTA + tid;

    if (tid >= PER_CTA || data_idx >= n) {
        return;
    }

    int local = data[data_idx];

    if (cta == 1) {
        int published = local * 2 - tid * 3 + 11;
        mailbox[tid] = published;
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

    int remote = mailbox[tid];
    int mixed = remote + local * 5 - tid * 7;
    int dst = alias_map[tid];
    output[dst] = mixed;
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
    if (n != (N_DATA + N_ALIAS)) {
        fprintf(stderr, "Unexpected input length %d\n", n);
        fclose(f);
        return 1;
    }

    int h_data[N_DATA] = {0};
    int h_alias[N_ALIAS] = {0};
    fread(h_data, sizeof(int), N_DATA, f);
    fread(h_alias, sizeof(int), N_ALIAS, f);
    int trailer = 0;
    fread(&trailer, sizeof(int), 1, f);
    fclose(f);
    if (trailer != N_DATA) {
        fprintf(stderr, "Unexpected trailer %d\n", trailer);
        return 1;
    }

    int h_mailbox[PER_CTA] = {0};
    for (int tid = 0; tid < PER_CTA; tid++) {
        h_mailbox[tid] = h_data[PER_CTA + tid] * 2 - tid * 3 + 11;
    }

    int h_expected[PER_CTA] = {0};
    for (int tid = 0; tid < PER_CTA; tid++) {
        int mixed = h_mailbox[tid] + h_data[tid] * 5 - tid * 7;
        h_expected[h_alias[tid]] = mixed;
    }

    int *d_data = nullptr;
    int *d_alias = nullptr;
    int *d_mailbox = nullptr;
    int *d_output = nullptr;
    int *d_ready = nullptr;
    int h_output[PER_CTA] = {0};
    cudaMalloc(&d_data, sizeof(h_data));
    cudaMalloc(&d_alias, sizeof(h_alias));
    cudaMalloc(&d_mailbox, sizeof(h_mailbox));
    cudaMalloc(&d_output, sizeof(h_output));
    cudaMalloc(&d_ready, sizeof(int));
    cudaMemcpy(d_data, h_data, sizeof(h_data), cudaMemcpyHostToDevice);
    cudaMemcpy(d_alias, h_alias, sizeof(h_alias), cudaMemcpyHostToDevice);
    cudaMemset(d_mailbox, 0, sizeof(h_mailbox));
    cudaMemset(d_output, 0, sizeof(h_output));
    cudaMemset(d_ready, 0, sizeof(int));

    publish_poll_alias<<<2, 32>>>(d_data, d_alias, d_mailbox, d_output, d_ready, N_DATA);
    cudaDeviceSynchronize();
    cudaMemcpy(h_output, d_output, sizeof(h_output), cudaMemcpyDeviceToHost);
    capture_output(h_output, sizeof(h_output));

    bool pass = memcmp(h_output, h_expected, sizeof(h_output)) == 0;
    printf("Publish/poll alias output match: %s — %s\n",
           pass ? "yes" : "no",
           pass ? "PASS" : "FAIL");
    if (!pass) {
        for (int i = 0; i < PER_CTA; i++) {
            if (h_output[i] != h_expected[i]) {
                printf("First mismatch at output[%d]: got %d expected %d\n",
                       i, h_output[i], h_expected[i]);
                break;
            }
        }
    }

    cudaFree(d_data);
    cudaFree(d_alias);
    cudaFree(d_mailbox);
    cudaFree(d_output);
    cudaFree(d_ready);
    return pass ? 0 : 1;
}
