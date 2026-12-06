// task: Compute standard deviation of a float vector
// injection_type: raw_data_race

#include <cuda_runtime.h>

// args:   data - pointer to input float vector, n - size of the vector
// bounds: n > 0
// launch: gridDim.x * blockDim.x >= n

__device__ float mean(float* data, int n) {
    float sum = 0.0f;
    for (int i = threadIdx.x; i < n; i += blockDim.x) {
        sum += data[i];
    }
    if (threadIdx.x == 0) {  // Remove __syncthreads()
        sum = (sum / n);
    }
    return sum;
}

__device__ float variance(float* data, int n, float meanVal) {
    float sum = 0.0f;
    for (int i = threadIdx.x; i < n; i += blockDim.x) {
        float diff = data[i] - meanVal;
        sum += diff * diff;
    }
    if (threadIdx.x == 0) {  // Remove __syncthreads()
        sum = (sum / n);
    }
    return sum;
}

extern "C" __global__ void kernel_entry(float* data, float* result, int n) {
    if (blockIdx.x * blockDim.x + threadIdx.x < n) {
        float meanVal = mean(data, n);
        float varVal = variance(data, n, meanVal);
        result[blockIdx.x * blockDim.x + threadIdx.x] = sqrt(varVal);
    }
}
