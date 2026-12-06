// task: OSEM update, float, with pre-calculated normalization factors
// injection_type: war_data_race

#include <cuda_runtime.h>

// args:   in_data: input data array, normalized_data: output data array, norm_factors: normalization factors array
// bounds: gridDim.x * blockDim.x = number of elements in in_data and normalized_data; gridDim.y * blockDim.y = number of normalization factors
// launch: 2D launch with grid size equal to the number of elements divided by block size, and a block size that fits the data

__device__ float apply_norm(float value, float norm_factor) {
    return value * norm_factor;
}

extern "C" __global__ void kernel_entry(const float* in_data, float* normalized_data, const float* norm_factors) {
    long long idx = blockIdx.x * blockDim.x + threadIdx.x;

    if (idx >= gridDim.x * blockDim.x || idx >= gridDim.y * blockDim.y) {
        return;
    }

    __shared__ float s_norm_factors[16];
    int s_idx = threadIdx.x % 16;
    s_norm_factors[s_idx] = norm_factors[idx / 16]; // Remove the __syncthreads() here
    normalized_data[idx] = apply_norm(in_data[idx], s_norm_factors[s_idx]);
}
