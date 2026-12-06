// task: Perform `long` integer timestamp comparison across a warp using `__shfl_up_sync` to find the minimum for event processing.
// injection_type: oob_write

#include <cuda_runtime.h>

// args:   ts: long integer timestamps, n: number of elements in ts
// bounds: 0 <= i < n where i is the global thread index
// launch: blockDim.x must be a power of two and less than or equal to warp size

__device__ long min_warp_sync(long ts) {
    for (int s = 1; s < blockDim.x; s *= 2) {
        long shfl = __shfl_up_sync(0xFFFFFFFF, ts, s);
        if (threadIdx.x >= s) {
            ts = min(ts, shfl);
        }
    }
    return ts;
}

extern "C" __global__ void kernel_entry(long *ts, int n) {
    if (blockDim.x > warpSize || blockDim.x < 2) {
        return; // Invalid block size
    }

    long tid = threadIdx.x + blockIdx.x * blockDim.x;
    if (tid >= n) {
        return; // Out of bounds
    }

    long min_ts = __shfl_sync(0xFFFFFFFF, ts[tid], 0);
    if (threadIdx.x == 0) {
        ts[blockIdx.x] = min_ts;
    }
}
