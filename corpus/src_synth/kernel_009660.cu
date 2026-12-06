// task: Calculate the coefficient of variation for protein quantification (float, std dev / mean)
// injection_type: divergent_thread

#include <cuda_runtime.h>

__device__ float calculate_mean(float* data, int n) {
    float sum = 0.0f;
    for (int i = blockIdx.x * blockDim.x + threadIdx.x; i < n; i += blockDim.x * gridDim.x) {
        sum += data[i];
    }
    __shared__ float s_sum[256];
    s_sum[threadIdx.x] = sum / n;
    for (unsigned int s = blockDim.x / 2; s > 0; s >>= 1) {
        if (threadIdx.x < s) {
            s_sum[threadIdx.x] += s_sum[threadIdx.x + s];
        }
        __syncthreads();
    }
    return s_sum[0];
}

__device__ float calculate_std_dev(float* data, float mean, int n) {
    float sum = 0.0f;
    for (int i = blockIdx.x * blockDim.x + threadIdx.x; i < n; i += blockDim.x * gridDim.x) {
        float diff = data[i] - mean;
        sum += diff * diff;
    }
    __shared__ float s_sum[256];
    s_sum[threadIdx.x] = sum / (n - 1);
    for (unsigned int s = blockDim.x / 2; s > 0; s >>= 1) {
        if (threadIdx.x < s) {
            s_sum[threadIdx.x] += s_sum[threadIdx.x + s];
        }
        __syncthreads();
    }
    return sqrtf(s_sum[0]);
}

extern "C" __global__ void kernel_entry(float* data, float* result, int n) {
    if (threadIdx.x == 0) {
        float mean = calculate_mean(data, n);
        if (mean != 0.0f) {
            float std_dev = calculate_std_dev(data, mean, n);
            *result = std_dev / mean;
        } else {
            *result = 0.0f;
        }
    }
}
