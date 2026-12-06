// task: Perform parallel stream compaction on a boolean array using `coop_group::block` (int, `coop_group::block`)
// injection_type: war_data_race

#include <cuda_runtime.h>

extern "C" __global__ void kernel_entry(char* in, char* out, int n) {
    long long idx = blockIdx.x * blockDim.x + threadIdx.x;
    if (idx >= static_cast<long long>(n)) return;

    __shared__ char shared[256];
    int local_idx = threadIdx.x;
    if (local_idx < 128) {
        shared[local_idx] = in[idx];
    }

    // Removed the first __syncthreads() to introduce WAR data race
    // __syncthreads();

    if (local_idx < 64) {
        shared[local_idx] = shared[2 * local_idx] && shared[2 * local_idx + 1];
    }
    for (int s = 32; s > 0; s >>= 1) {
        __syncthreads();
        if (local_idx < s) {
            shared[local_idx] &= shared[local_idx + s];
        }
    }

    // Replaced the last __syncthreads() with an index error to introduce WAR data race
    // __syncthreads();

    if (threadIdx.x == 0) {
        out[blockIdx.x] = shared[0];
    }
}
