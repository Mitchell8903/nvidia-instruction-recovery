// task: Angle update (delta_new = delta_old + d_delta) using warp-level sum for d_delta
// injection_type: safe

#include <cuda_runtime.h>

// args:   delta_old: float* - input angle data
// bounds: gridDim.x * blockDim.x must be at least the number of angles in delta_old
// launch: 1D block with variable size, grid size determined by number of angles

__device__ __forceinline__ float warp_reduce_sum(float val) {
    for (int offset = warpSize / 2; offset > 0; offset >>= 1) {
        val += __shfl_down_sync(0xFFFFFFFF, val, offset);
    }
    return val;
}

extern "C" __global__ void kernel_entry(float* delta_old, float* d_delta, float* delta_new) {
    int idx = blockIdx.x * blockDim.x + threadIdx.x;

    if (idx >= gridDim.x * blockDim.x) {
        return;
    }

    float local_sum = warp_reduce_sum(d_delta[idx]);
    __syncthreads();

    if (threadIdx.x == 0) {
        atomicAdd(&delta_new[idx], local_sum);
    }
}
