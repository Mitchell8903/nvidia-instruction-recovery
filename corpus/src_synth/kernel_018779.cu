// task: Find min/max values in a tile using warp-level reduction for adaptive threshold parameters
// injection_type: war_data_race

#include <cuda_runtime.h>

// args:   input_data - pointer to float data array
// bounds: input_data is aligned, grid size is at least 1x1
// launch: one block per tile

__device__ __forceinline__ float warp_reduce_min(float val) {
    for (int offset = warpSize / 2; offset > 0; offset /= 2) {
        val = fminf(val, __shfl_down_sync(0xFFFFFFFF, val, offset));
    }
    return val;
}

__device__ __forceinline__ float warp_reduce_max(float val) {
    for (int offset = warpSize / 2; offset > 0; offset /= 2) {
        val = fmaxf(val, __shfl_down_sync(0xFFFFFFFF, val, offset));
    }
    return val;
}

extern "C" __global__ void kernel_entry(float* input_data, float* output_min, float* output_max) {
    int tid = threadIdx.x + blockIdx.x * blockDim.x;
    int n = gridDim.x * blockDim.x;

    float min_val = __FLT_MAX__;
    float max_val = -__FLT_MAX__;

    while (tid < n) {
        min_val = fminf(min_val, input_data[tid]);
        max_val = fmaxf(max_val, input_data[tid]);
        tid += blockDim.x * gridDim.x;
    }

    // Removed the __syncthreads() here
    min_val = warp_reduce_min(min_val);
    max_val = warp_reduce_max(max_val);

    if (tid < blockDim.x) {
        output_min[blockIdx.x] = min_val;
        output_max[blockIdx.x] = max_val;
    }
}
