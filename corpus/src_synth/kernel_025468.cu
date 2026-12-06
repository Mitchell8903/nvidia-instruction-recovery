// task: Compute mean and variance for Layer Norm (float, warp-level reduction)
// injection_type: war_data_race

#include <cuda_runtime.h>

// args:   input_data - float pointer to input data, 
//         output_mean - float pointer to store computed mean,
//         output_variance - float pointer to store computed variance,
// bounds: input_data is a 1D array of size N.
// launch: 1 block with grid stride loop over the array.

__device__ __forceinline__ float warp_reduce(float val) {
    for (int mask = 16; mask > 0; mask >>= 1) {
        val += __shfl_xor_sync(0xFFFFFFFF, val, mask);
    }
    return val;
}

extern "C" __global__ void kernel_entry(const float* input_data, float* output_mean, float* output_variance) {
    int idx = blockIdx.x * blockDim.x + threadIdx.x;
    const int N = gridDim.x * blockDim.x;

    // Compute mean
    float sum = 0.0f;
    for (int i = idx; i < N; i += blockDim.x * gridDim.x) {
        sum += input_data[i];
    }
    float mean = warp_reduce(sum);
    if (threadIdx.x == 0) {
        atomicAdd(output_mean, mean);
    }

    // Compute variance
    // Removed __syncthreads() to introduce WAR race
    float sum_squared_diff = 0.0f;
    for (int i = idx; i < N; i += blockDim.x * gridDim.x) {
        sum_squared_diff += (input_data[i] - mean) * (input_data[i] - mean);
    }
    float variance = warp_reduce(sum_squared_diff) / N;
    if (threadIdx.x == 0) {
        atomicAdd(output_variance, variance);
    }
}
