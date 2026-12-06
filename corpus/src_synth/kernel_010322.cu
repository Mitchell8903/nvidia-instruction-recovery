// task: Compute standard error of MC option price (float).
// injection_type: waw_data_race

#include <cuda_runtime.h>

__device__ float compute_error(float* prices, int size) {
    float sum = 0.0f;
    for (int i = threadIdx.x; i < size; i += blockDim.x * gridDim.x) {
        sum += prices[i];
    }
    __syncthreads();
    if (threadIdx.x == 0) {
        float mean = sum / size;
        sum = 0.0f; // Remove the if (threadIdx.x == 0) guard
        for (int i = threadIdx.x; i < size; i += blockDim.x * gridDim.x) { // Remove this line
            float diff = prices[i] - mean;
            sum += diff * diff;
        }
    }
    __syncthreads();
    if (threadIdx.x == 0) {
        return sqrtf(sum / (size - 1));
    }
    return 0.0f;
}

extern "C" __global__ void kernel_entry(float* prices, int size, float* error) {
    *error = compute_error(prices, size);
}
