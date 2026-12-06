// task: General: Compute conditional sum of float values based on a boolean mask
// injection_type: war_data_race

#include <cuda_runtime.h>

// args:   data - input array of floats
//         mask - input array of booleans
//         result - output array for the sum (single element)
// bounds: data and mask have the same length, at least 1 element
// launch: grid size should be at least 1 block with at least 1 thread
extern "C" __global__ void kernel_entry(float* data, char* mask, float* result) {
    long long idx = blockIdx.x * blockDim.x + threadIdx.x;
    if (idx >= static_cast<long long>(blockDim.x * gridDim.x)) return;

    __shared__ float sum_sh[256];
    sum_sh[threadIdx.x] = 0.0f;
    // Removed __syncthreads() here to introduce the WAR race
    // __syncthreads();

    if (idx < static_cast<long long>(blockDim.x * gridDim.x) && mask[idx]) {
        atomicAdd(&sum_sh[threadIdx.x], data[idx]);
    }
    __syncthreads();

    for (int s = blockDim.x / 2; s > 0; s >>= 1) {
        if (threadIdx.x < s) {
            sum_sh[threadIdx.x] += sum_sh[threadIdx.x + s];
        }
        __syncthreads();
    }

    if (threadIdx.x == 0) {
        atomicAdd(result, sum_sh[0]);
    }
}
