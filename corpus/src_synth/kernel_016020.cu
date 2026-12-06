// task: Find mean atmospheric pressure at 500 hPa level using warp-level average (float).
// injection_type: war_data_race

#include <cuda_runtime.h>

// args:   press: float array of atmospheric pressures, height: float array of corresponding heights in hPa, n: total number of pressure measurements
// bounds: press and height arrays are at least n elements long
// launch: 1D grid-stride loop over pressure and height arrays

__device__ float warpReduce(float val) {
    for (int s = warpSize / 2; s > 0; s >>= 1) {
        val += __shfl_down_sync(0xFFFFFFFF, val, s);
    }
    return val;
}

extern "C" __global__ void kernel_entry(const float* press, const float* height, int n, float* mean_pressure) {
    const int idx = blockIdx.x * blockDim.x + threadIdx.x;
    if (idx >= n) return;

    // Find the index of the first measurement at or below 500 hPa
    int i = idx;
    while (i < n && height[i] > 500.0f) {
        i++;
    }

    float sum = 0.0f;
    int count = 0;
    for (; i < n; i += blockDim.x * gridDim.x) {
        if (height[i] <= 500.0f) {
            sum += press[i];
            count++;
        }
    }

    // Warp-reduce to get the sum and count for this warp
    float warp_sum = __shfl_sync(0xFFFFFFFF, sum, 31); // Assuming max 32 threads per block
    int warp_count = __shfl_sync(0xFFFFFFFF, count, 31);

    if (threadIdx.x % warpSize == 0) {
        mean_pressure[0] = warp_sum / warp_count; // Removed __atomic_add_fetch and replaced with direct assignment
    }
}
