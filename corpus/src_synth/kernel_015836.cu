// task: Calculate global `float` mean surface air temperature.
// injection_type: safe

#include <cuda_runtime.h>

__device__ float calculate_mean(float* data, long long size) {
    float sum = 0.0f;
    for (long long i = threadIdx.x; i < size; i += blockDim.x * gridDim.x) {
        sum += data[i];
    }
    return sum / static_cast<float>(size);
}

extern "C" __global__ void kernel_entry(float* data, long long size, float* result) {
    float local_mean = calculate_mean(data, size);
    __syncthreads();
    if (threadIdx.x == 0) {
        result[0] = local_mean;
    }
}
