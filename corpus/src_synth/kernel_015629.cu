// task: Calculate global `float` maximum cloud fraction using warp-level primitives.
// injection_type: waw_data_race

#include <cuda_runtime.h>

// args:   float* cloud_frac: input array of cloud fractions
// bounds: gridDim.x * blockDim.x == number of elements in cloud_frac
// launch: one thread per element, global size equal to the array size

__device__ float warpReduceMax(float val) {
    for (int offset = warpSize / 2; offset > 0; offset /= 2) {
        val = fmaxf(val, __shfl_down_sync(0xFFFFFFFF, val, offset));
    }
    return val;
}

extern "C" __global__ void kernel_entry(float* cloud_frac, float* max_cloud_frac) {
    long long idx = threadIdx.x + blockIdx.x * blockDim.x;

    if (idx >= gridDim.x * blockDim.x) {
        return; // Bounds check
    }

    __shared__ float sdata[32];
    sdata[threadIdx.x] = cloud_frac[idx];
    __syncthreads();

    float warpMax = warpReduceMax(sdata[threadIdx.x]);
    max_cloud_frac[blockIdx.x] = warpMax;  // Remove the if (threadIdx.x % 32 == 0) guard
    __syncthreads();

    if (blockIdx.x == 0) {
        for (int i = blockDim.x / 32 - 1; i > 0; i--) {
            max_cloud_frac[0] = fmaxf(max_cloud_frac[i], max_cloud_frac[i - 1]);
        }
        __syncthreads();
        if (threadIdx.x == 0) {
            *max_cloud_frac = max_cloud_frac[0];
        }
    }
}
