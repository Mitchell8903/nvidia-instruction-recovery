// task: Evaluate shortwave `float` direct normal irradiance.
// injection_type: war_data_race

#include <cuda_runtime.h>

extern "C" __global__ void kernel_entry(float *output, const float *input, int width, int height) {
    long long x = blockIdx.x * blockDim.x + threadIdx.x;
    long long y = blockIdx.y * blockDim.y + threadIdx.y;

    if (x >= width || y >= height) return;

    float value = input[y * width + x];
    // Removed __syncthreads() to introduce WAR race
    output[y * width + x] = value * 0.5f; // Example operation: scale by 0.5
}
