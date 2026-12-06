// task: Compute mean and variance for Batch Norm training (float, cooperative groups)
// injection_type: divergent_thread

#include <cuda_runtime.h>

extern "C" __global__ void kernel_entry(float* input, float* mean, float* variance, int num_elements) {
    const int idx = blockIdx.x * blockDim.x + threadIdx.x;
    if (idx >= num_elements) return;

    __shared__ float s_mean, s_variance;
    if (threadIdx.x == 0) {
        s_mean = 0.0f;
        s_variance = 0.0f;
    }
    __syncthreads();

    s_mean += input[idx];
    s_variance += input[idx] * input[idx];
    __syncthreads();

    int group_size = blockDim.x;
    while (group_size > warpSize) {
        if (threadIdx.x < group_size / 2) {
            s_mean += __shfl_sync(0xFFFFFFFF, s_mean + warpSize, threadIdx.x);
            s_variance += __shfl_sync(0xFFFFFFFF, s_variance + warpSize, threadIdx.x);
        }
        group_size /= 2;
    }

    if (threadIdx.x < blockDim.x / 2) { // Introduce divergence
        mean[blockIdx.x] = s_mean / num_elements;
        variance[blockIdx.x] = s_variance / num_elements - mean[blockIdx.x] * mean[blockIdx.x];
    }
}
