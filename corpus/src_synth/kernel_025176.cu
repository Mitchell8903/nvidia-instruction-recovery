// task: General: Normalize float data points to unit variance
// injection_type: war_data_race

#include <cuda_runtime.h>

__device__ float compute_mean(float* data, int count) {
    float sum = 0;
    for (int i = 0; i < count; ++i) {
        sum += data[i];
    }
    return sum / count;
}

__device__ void compute_variance(float* data, float mean, float* variance, int count) {
    *variance = 0;
    for (int i = 0; i < count; ++i) {
        float diff = data[i] - mean;
        *variance += diff * diff;
    }
    *variance /= count;
}

extern "C" __global__ void kernel_entry(float* data, float* normalized_data, int count) {
    long long idx = blockIdx.x * blockDim.x + threadIdx.x;
    
    if (idx < count) {
        float mean = compute_mean(data, count);
        // Missing __syncthreads() here
        float variance = 0.0f;
        compute_variance(data, mean, &variance, count);

        normalized_data[idx] = (data[idx] - mean) / sqrt(variance);
    }
}
