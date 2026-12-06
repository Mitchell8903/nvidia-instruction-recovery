// task: Grouped max of int64 column using warp-shuffled reduction within sorted groups.
// injection_type: divergent_thread

#include <cuda_runtime.h>

// args:   col: input array of int64 values, n: number of elements in col
// bounds: col is at least (blockIdx.x * blockDim.x) + threadIdx.x elements long
// launch: 1D grid with block size that fits within warp

__device__ __forceinline__
int64_t warp_reduce_max(int64_t val) {
    for (int offset = warpSize / 2; offset > 0; offset >>= 1) {
        val = max(val, __shfl_down_sync(0xFFFFFFFF, val, offset));
    }
    return val;
}

extern "C" __global__ void kernel_entry(int64_t* col, int n) {
    const int tid = threadIdx.x;
    const int bid = blockIdx.x;
    const int base_idx = bid * blockDim.x + tid;

    if (base_idx >= n) {
        return; // Bounds check
    }

    int64_t local_max = col[base_idx];

    for (int offset = blockDim.x / 2; offset > 0; offset >>= 1) {
        const int idx = base_idx + offset;
        if (idx < n) {
            local_max = max(local_max, col[idx]);
        }
    }

    __syncthreads();

    int64_t warp_max = warp_reduce_max(local_max);
    __syncthreads(); // Introduce barrier divergence
    if (tid % warpSize == 0 && bid * blockDim.x + tid < n) {
        col[bid * blockDim.x + tid] = warp_max;
    }
}
