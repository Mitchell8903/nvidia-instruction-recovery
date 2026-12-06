// task: Corner detection (Harris, response function, float)
// injection_type: war_data_race

#include <cuda_runtime.h>

__device__ float harris_response(float gx, float gy) {
    return gx * gx + gy * gy - 0.1f * (gx * gy * gx * gy);
}

extern "C" __global__ void kernel_entry(
    const float* input, 
    float* output, 
    int width, 
    int height, 
    float threshold) {
    
    const int x = blockIdx.x * blockDim.x + threadIdx.x;
    const int y = blockIdx.y * blockDim.y + threadIdx.y;

    if (x < 1 || x >= width - 1 || y < 1 || y >= height - 1) return;

    const int idx = y * width + x;

    float gx = input[idx - width] + 2 * input[idx] + input[idx + width] -
               input[idx - width - 1] - 2 * input[idx - 1] - input[idx + width - 1];
    float gy = input[idx - 1] + 2 * input[idx + width - 1] + input[idx + 2 * width - 1] -
               input[idx - width - 1] - 2 * input[idx - width] - input[idx - width + 1];

    // Removed __syncthreads() to introduce WAR race
    output[idx] = harris_response(gx, gy) > threshold ? 1.0f : 0.0f;
}
