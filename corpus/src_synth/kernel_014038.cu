// task: Float 1D Vector Variance computation
// injection_type: waw_data_race

#include <cuda_runtime.h>

__device__ float calculate_variance(float mean, const float* data, int size) {
    float sum_of_squares = 0.0f;
    for (int i = threadIdx.x; i < size; i += blockDim.x * gridDim.x) {
        float diff = data[i] - mean;
        sum_of_squares += diff * diff;
    }
    return sum_of_squares / size;
}

extern "C" __global__ void kernel_entry(const float* data, int size, float* result) {
    float sum = 0.0f;
    for (int i = threadIdx.x; i < size; i += blockDim.x * gridDim.x) {
        sum += data[i];
    }
    __syncthreads();

    // Remove the if (threadIdx.x == 0) guard
    float mean = sum / size;
    result[0] = calculate_variance(mean, data, size);
}
