// task: Update sufficient statistics for Gaussian parameters (float, atomic add)
// injection_type: waw_data_race

#include <cuda_runtime.h>

extern "C" __global__ void kernel_entry(float* data, float* mean, float* variance, int n) {
    __shared__ float s_data[256];
    __shared__ float s_mean[256];

    int tid = threadIdx.x;
    int i = blockIdx.x * blockDim.x + threadIdx.x;

    float local_sum = 0.0f;
    float local_var = 0.0f;

    while (i < n) {
        float x = data[i];
        local_sum += x;
        local_var += x * x;
        i += blockDim.x * gridDim.x;
    }

    s_data[tid] = local_sum; // Remove atomicAdd
    s_mean[tid] = local_var; // Remove atomicAdd
    __syncthreads();

    for (int s = blockDim.x / 2; s > 0; s >>= 1) {
        if (tid < s) {
            s_data[tid] += s_data[tid + s];
            s_mean[tid] += s_mean[tid + s];
        }
        __syncthreads();
    }

    if (tid == 0) {
        atomicAdd(mean, s_data[0]);
        atomicAdd(variance, s_mean[0]);
    }
}
