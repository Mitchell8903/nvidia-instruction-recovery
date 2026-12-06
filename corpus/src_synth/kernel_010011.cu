// task: Simulate multi-asset portfolio value (float) by summing weighted asset paths at each step.
// injection_type: waw_data_race

#include <cuda_runtime.h>

__device__ __forceinline__ float weighted_sum(const float* weights, const float* paths, int asset, int step) {
    return weights[asset] * paths[asset * step];
}

extern "C" __global__ void kernel_entry(float* weights, float* paths, float* result) {
    int asset = blockIdx.x;
    int step = threadIdx.x;

    if (asset >= blockDim.x || step >= blockDim.y) return;

    float portfolio_value = 0.0f;
    for (int i = step; i < gridDim.x * blockDim.y; i += blockDim.y * gridDim.x) {
        portfolio_value += weighted_sum(weights, paths, asset, i);
    }

    // Remove the if (threadIdx.x == 0) guard to cause a WAW race
    __syncthreads();

    extern __shared__ float s_data[];
    s_data[threadIdx.x] = portfolio_value;
    __syncthreads();

    for (int s = blockDim.y / 2; s > 0; s >>= 1) {
        if (threadIdx.x < s) {
            s_data[threadIdx.x] += s_data[threadIdx.x + s];
        }
        __syncthreads();
    }

    // Remove the if (threadIdx.x == 0) guard to cause a WAW race
    result[blockIdx.x] = s_data[0];
}
