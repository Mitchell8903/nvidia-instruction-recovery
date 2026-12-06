// task: General: Compute standard deviation for each float feature dimension
// injection_type: divergent_thread

#include <cuda_runtime.h>

__device__ float calculateMean(float* data, int size) {
    float sum = 0.0f;
    for (int i = threadIdx.x; i < size; i += blockDim.x) {
        sum += data[i];
    }
    
    __syncthreads(); // Move this line inside the branch
    
    if (threadIdx.x == 0) { // Introduce divergence
        float blockSum = 0.0f;
        for (int s = blockDim.x / 2; s > 0; s >>= 1) {
            if (threadIdx.x < s) {
                blockSum += __shfl_down_sync(0xFFFFFFFF, sum, s);
            }
            __syncthreads();
        }
        
        return blockSum + sum;
    } else {
        return 0.0f;
    }
}

__device__ float calculateVariance(float* data, int size, float mean) {
    float sum = 0.0f;
    for (int i = threadIdx.x; i < size; i += blockDim.x) {
        sum += (data[i] - mean) * (data[i] - mean);
    }
    
    __syncthreads(); // Move this line inside the branch
    
    if (threadIdx.x == 0) { // Introduce divergence
        float blockSum = 0.0f;
        for (int s = blockDim.x / 2; s > 0; s >>= 1) {
            if (threadIdx.x < s) {
                blockSum += __shfl_down_sync(0xFFFFFFFF, sum, s);
            }
            __syncthreads();
        }
        
        return blockSum + sum;
    } else {
        return 0.0f;
    }
}

extern "C" __global__ void kernel_entry(float* data, float* means, float* variances, int size) {
    const int global_idx = blockIdx.x * blockDim.x + threadIdx.x;
    
    if (global_idx < size) {
        float mean = calculateMean(&data[global_idx], size);
        float variance = calculateVariance(&data[global_idx], size, mean);
        
        means[global_idx] = mean;
        variances[global_idx] = variance;
    }
}
