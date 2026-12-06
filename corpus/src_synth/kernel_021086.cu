// task: Compute statistics (mean, std dev) of observed states for normalization (float, double for variance)
// injection_type: divergent_thread

#include <cuda_runtime.h>

// args:   input_data: float* - input data array
// bounds: input_size > 0, block_size > 0, grid_size * block_size >= input_size
// launch: grid_size * block_size >= input_size

__device__ __forceinline__ float mean(const float* data, int size) {
    float sum = 0.0f;
    for (int i = threadIdx.x; i < size; i += blockDim.x) {
        sum += data[i];
    }
    return sum / size;
}

__device__ __forceinline__ float variance(const float* data, int size, float mean_val) {
    float var = 0.0f;
    for (int i = threadIdx.x; i < size; i += blockDim.x) {
        var += (data[i] - mean_val) * (data[i] - mean_val);
    }
    return var / size;
}

extern "C" __global__ void kernel_entry(float* input_data, float* output_mean, float* output_stddev, int input_size) {
    __shared__ float shared_data[256];
    int tid = threadIdx.x;
    int idx = blockIdx.x * blockDim.x + threadIdx.x;

    // Load data into shared memory
    if (idx < input_size) {
        shared_data[tid] = input_data[idx];
    } else {
        shared_data[tid] = 0.0f; // Padding with zero if out of bounds
    }
    __syncthreads();

    float mean_val = mean(shared_data, blockDim.x);
    float var_val = variance(shared_data, blockDim.x, mean_val);

    // Reduce mean and variance across blocks
    if (tid == 0) {
        atomicAdd(output_mean, mean_val);
        atomicAdd(output_stddev, var_val);
    }

    if (tid < 128) { __syncthreads(); } // Injected divergence: __syncthreads() inside a branch that depends on threadIdx.x
}
