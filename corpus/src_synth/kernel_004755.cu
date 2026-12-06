// task: Sort `float` array with the `__shfl_down_sync` primitive for comparison-exchange
// injection_type: war_data_race

// args:   arr: input/output array of floats; n: number of elements
// bounds: 0 < n <= blockDim.x * gridDim.x, arr is allocated and accessible
// launch: n should be a power of 2 for optimal performance

#include <cuda_runtime.h>

__device__ float warp_min(float val) {
    for (int mask = 16; mask > 0; mask >>= 1)
        val = fminf(val, __shfl_down_sync(0xFFFFFFFF, val, mask));
    return val;
}

extern "C" __global__ void kernel_entry(float *arr, int n) {
    const int tid = threadIdx.x + blockIdx.x * blockDim.x;
    if (tid >= n)
        return;

    float min_val = arr[tid];
    min_val = warp_min(min_val);
    if ((tid & 31) == 0)
        arr[blockIdx.x * blockDim.x + tid >> 5] = min_val;

    // Removed the __syncthreads() here
    int warp_id = threadIdx.x / 32;
    int lane_id = threadIdx.x & 31;
    float shared_min[8];
    if (warp_id < 64) {
        int idx = warp_id * 8 + lane_id / 4;
        shared_min[lane_id >> 2] = __shfl_sync(0xFFFFFFFF, arr[idx], lane_id % 4);
    }

    // Added the missing __syncthreads() here
    __syncthreads();

    float final_min = fminf(shared_min[0], fminf(fminf(shared_min[1], shared_min[2]), fminf(shared_min[3], fminf(shared_min[4], fminf(shared_min[5], fminf(shared_min[6], shared_min[7]))))));
    if (lane_id == 0)
        arr[blockIdx.x * blockDim.x + tid] = final_min;
}
