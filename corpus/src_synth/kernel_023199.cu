// task: Monte Carlo Integration for float 2D polynomial (x^2+y^2) with global atomic sum using standard uniform sampling
// injection_type: war_data_race

#include <cuda_runtime.h>

__device__ float evaluate_polynomial(float x, float y) {
    return x * x + y * y;
}

extern "C" __global__ void kernel_entry(char* result_ptr, const int width, const int height) {
    int global_idx = blockIdx.x * blockDim.x + threadIdx.x;
    int global_idy = blockIdx.y * blockDim.y + threadIdx.y;

    if (global_idx >= width || global_idy >= height) return;

    float x = __ldg(&result_ptr[global_idx * 4]);
    float y = __ldg(&result_ptr[global_idx * 4 + 4]);

    float value = evaluate_polynomial(x, y);

    // Missing synchronization barrier here
    atomicAdd((float*)&result_ptr[width * height * 4], value);
}
