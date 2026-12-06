// task: Prepare AC coefficients for RLE encoding (run/level pairs, int)
// injection_type: war_data_race

#include <cuda_runtime.h>

// args:   in_data: input data array of AC coefficients (int)
// bounds: in_data is at least 1 element long
// launch: threads per block = 256, blocks per grid = ceil(n / 256)

__device__ void prepare_rle_pairs(int* out_run, int* out_level, const int* in_data, int n) {
    const int tid = threadIdx.x;
    const int bid = blockIdx.x;
    const int tid_global = bid * blockDim.x + tid;

    __shared__ int shared_data[256];

    if (tid < n % 256) {
        shared_data[tid] = in_data[tid_global];
    } else {
        shared_data[tid] = 0;
    }

    int run = 1;
    int level = shared_data[0];

    for (int i = tid + 1; i < n % 256; ++i) {
        if (shared_data[i] == level) {
            ++run;
        } else {
            out_run[tid_global / 256 * blockDim.x + tid] = run; // Race condition here
            out_level[tid_global / 256 * blockDim.x + tid] = level;
            run = 1;
            level = shared_data[i];
        }
    }

    if (tid == n % 256 - 1) {
        out_run[tid_global / 256 * blockDim.x + tid] = run;
        out_level[tid_global / 256 * blockDim.x + tid] = level;
    }
}

extern "C" __global__ void kernel_entry(int* out_run, int* out_level, const int* in_data, int n) {
    prepare_rle_pairs(out_run, out_level, in_data, n);
}
