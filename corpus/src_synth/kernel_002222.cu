// task: Compute 1D batched R2C float FFT with zero-mean input normalization
// injection_type: safe

#include <cuda_runtime.h>

// args:   input: Pointer to device array of complex inputs, size is [batch_size * length]
// bounds: batch_size and length must be positive integers
// launch: grid stride loop with dynamic parallelism recommended for large datasets

__device__ float compute_mean(float* data, int length) {
    __shared__ float mean[128];
    if (threadIdx.x < 128) {
        mean[threadIdx.x] = 0.0f;
    }
    __syncthreads();

    int index = blockIdx.x * blockDim.x + threadIdx.x;
    while (index < length) {
        mean[threadIdx.x] += data[index];
        index += gridDim.x * blockDim.x;
    }

    for (int s = blockDim.x / 2; s > 0; s >>= 1) {
        __syncthreads();
        if (threadIdx.x < s) {
            mean[threadIdx.x] += mean[threadIdx.x + s];
        }
    }

    __syncthreads();
    float total_mean = mean[0] / length;
    return total_mean;
}

extern "C" __global__ void kernel_entry(float* input, float* output, int batch_size, int length) {
    const int batch_idx = blockIdx.x / (length / blockDim.y);
    const int local_idx = blockIdx.x % (length / blockDim.y) * blockDim.y + threadIdx.y;

    if (local_idx >= length) return;

    __shared__ float shared_input[128];

    int global_index = batch_idx * length + local_idx;
    shared_input[threadIdx.y] = input[global_index];
    __syncthreads();

    float mean = compute_mean(shared_input, blockDim.y);
    for (int i = threadIdx.y; i < blockDim.y; ++i) {
        shared_input[i] -= mean;
    }
    __syncthreads();

    // Perform R2C FFT here
    // This is a placeholder for the actual FFT computation
    output[global_index] = shared_input[threadIdx.y];
}
