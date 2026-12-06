// task: General: Compute skewness of a float distribution
// injection_type: war_data_race

#include <cuda_runtime.h>

extern "C" __global__ void kernel_entry(float* data, float* mean, float* skewness) {
    const int idx = blockIdx.x * blockDim.x + threadIdx.x;
    
    // Bounds check for global memory access
    if (idx >= gridDim.x * blockDim.x) return;

    float x = data[idx];
    __shared__ float shared_data[256];

    // Load data into shared memory with bounds check
    if (threadIdx.x < 256 && idx + threadIdx.x < gridDim.x * blockDim.x) {
        shared_data[threadIdx.x] = data[idx + threadIdx.x];
    }
    
    float sum = 0.0f, sum2 = 0.0f, sum3 = 0.0f;
    for (int i = threadIdx.x; i < 256; i += blockDim.x) {
        sum += shared_data[i];
        sum2 += shared_data[i] * shared_data[i];
        sum3 += shared_data[i] * shared_data[i] * shared_data[i];
    }

    // Removed __syncthreads() here to introduce WAR race
    float total_sum = 0.0f, total_sum2 = 0.0f, total_sum3 = 0.0f;
    for (int i = 0; i < blockDim.x; ++i) {
        total_sum += sum;
        total_sum2 += sum2;
        total_sum3 += sum3;
    }
    
    __syncthreads();

    float global_mean = total_sum / (gridDim.x * blockDim.x);
    float global_sum2 = total_sum2 / (gridDim.x * blockDim.x);
    float global_sum3 = total_sum3 / (gridDim.x * blockDim.x);

    *mean = global_mean;
    *skewness = (global_sum3 - 3.0f * global_mean * global_sum2 + 2.0f * global_mean * global_mean * global_mean) /
                 pow(global_sum2 - global_mean * global_mean, 1.5f);
}
