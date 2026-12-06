// task: Perform a warp-level sum reduction (float) of path maximums, storing the result to global memory once per warp.
// injection_type: safe

#include <cuda_runtime.h>

// args:   float* maxs - input array of maximum values, float* sums - output array for warp sums
// bounds: maxs and sums must be allocated with at least (gridDim.x * blockDim.x / 32) elements
// launch: gridDim.x * blockDim.x >= 32

__device__ __forceinline__ float warp_reduce(float val) {
    for (int offset = warpSize / 2; offset > 0; offset /= 2) {
        val += __shfl_down_sync(0xFFFFFFFF, val, offset);
    }
    return val;
}

extern "C" __global__ void kernel_entry(float* maxs, float* sums) {
    int tid = threadIdx.x;
    int gid = blockIdx.x * blockDim.x + tid;
    
    if (gid >= gridDim.x * blockDim.x) return;

    // Each thread takes an element from global memory
    float local_max = maxs[gid];

    // Perform warp-level reduction
    local_max = warp_reduce(local_max);

    // Store the result to global memory once per warp
    if (tid % warpSize == 0) {
        int warp_id = tid / warpSize;
        sums[warp_id] = local_max;
    }
}
