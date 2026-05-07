/**
 * Sparse gather-reduce: indirect memory access + warp reduction.
 *
 * 256 threads (8 warps), single CTA. Each thread reads an index
 * from an index array, gathers a value from a data array at that
 * index (indirect/gather access), then performs a warp-level sum
 * reduction via SHFL.XOR. Warp 0 thread 0 writes the global total.
 *
 * The gather pattern tests indirect memory addressing (LDG with
 * computed addresses) — a fundamentally different pattern from
 * sequential or strided access.
 *
 * Complexity dimensions: warp_primitives, register_pressure
 *
 * Usage: kernel <input.bin>
 *   input.bin: 1024 int32 data values + 256 int32 indices
 *              + int32 n_data + int32 n_indices
 */

#include <cstdio>
#include <cstdlib>
#include "../common_host.cuh"

__global__ void sparse_gather_reduce(const int *data, int *partial_sums,
                                     int *total, int n_data, int n_indices) {
    int tid = threadIdx.x;
    int warp_id = tid >> 5;
    int lane_id = tid & 31;

    // Data layout: first n_data elements are the data array,
    // next n_indices elements are the index array.
    // Gather: indirect load via index array
    int val = 0;
    if (tid < n_indices) {
        int idx = data[n_data + tid];  // read index from second half
        if (idx >= 0 && idx < n_data) {
            val = data[idx];           // gather from first half
        }
    }

    // Warp-level butterfly reduction via SHFL.XOR
    val += __shfl_xor_sync(0xffffffff, val, 16);
    val += __shfl_xor_sync(0xffffffff, val, 8);
    val += __shfl_xor_sync(0xffffffff, val, 4);
    val += __shfl_xor_sync(0xffffffff, val, 2);
    val += __shfl_xor_sync(0xffffffff, val, 1);

    // Lane 0 of each warp writes partial sum
    if (lane_id == 0) {
        partial_sums[warp_id] = val;
    }
    __syncthreads();

    // Warp 0 reduces the 8 partial sums
    if (warp_id == 0 && lane_id < 8) {
        int ps = partial_sums[lane_id];
        ps += __shfl_xor_sync(0xff, ps, 4);
        ps += __shfl_xor_sync(0xff, ps, 2);
        ps += __shfl_xor_sync(0xff, ps, 1);
        if (lane_id == 0) {
            *total = ps;
        }
    }
}

int main(int argc, char **argv) {
    if (argc < 2) {
        fprintf(stderr, "Usage: %s <input.bin>\n", argv[0]);
        return 1;
    }

    FILE *f = fopen(argv[1], "rb");
    if (!f) { fprintf(stderr, "Cannot open %s\n", argv[1]); return 1; }
    fseek(f, 0, SEEK_END);
    long fsize = ftell(f);
    fseek(f, 0, SEEK_SET);

    // Binary format: n_data int32 + n_indices int32 + int32 n_data + int32 n_indices
    int trailer[2];
    fseek(f, fsize - 2 * sizeof(int), SEEK_SET);
    fread(trailer, sizeof(int), 2, f);
    int n_data = trailer[0];
    int n_indices = trailer[1];
    fseek(f, 0, SEEK_SET);

    int *h_data = (int *)malloc(n_data * sizeof(int));
    int *h_indices = (int *)malloc(n_indices * sizeof(int));
    fread(h_data, sizeof(int), n_data, f);
    fread(h_indices, sizeof(int), n_indices, f);
    fclose(f);

    // Host reference: gather + sum
    long long expected = 0;
    for (int i = 0; i < n_indices; i++) {
        int idx = h_indices[i];
        if (idx >= 0 && idx < n_data) {
            expected += h_data[idx];
        }
    }

    int total_elems = n_data + n_indices;
    int *h_all = (int *)malloc(total_elems * sizeof(int));
    memcpy(h_all, h_data, n_data * sizeof(int));
    memcpy(h_all + n_data, h_indices, n_indices * sizeof(int));

    int *d_all, *d_partial, *d_total;
    int h_total = 0;
    cudaMalloc(&d_all, total_elems * sizeof(int));
    cudaMalloc(&d_partial, 8 * sizeof(int));
    cudaMalloc(&d_total, sizeof(int));
    cudaMemcpy(d_all, h_all, total_elems * sizeof(int), cudaMemcpyHostToDevice);
    cudaMemset(d_partial, 0, 8 * sizeof(int));
    cudaMemset(d_total, 0, sizeof(int));

    sparse_gather_reduce<<<1, 256>>>(d_all, d_partial, d_total,
                                      n_data, n_indices);
    cudaDeviceSynchronize();

    cudaMemcpy(&h_total, d_total, sizeof(int), cudaMemcpyDeviceToHost);
    capture_output(&h_total, sizeof(int));

    bool pass = (h_total == (int)expected);
    printf("Sparse gather: total=%d (expected %lld) — %s\n",
           h_total, expected, pass ? "PASS" : "FAIL");

    free(h_data); free(h_indices); free(h_all);
    cudaFree(d_all); cudaFree(d_partial); cudaFree(d_total);
    return pass ? 0 : 1;
}
