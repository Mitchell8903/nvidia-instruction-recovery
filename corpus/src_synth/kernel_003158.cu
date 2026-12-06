// task: Perform a simple Reinhard tone mapping on accumulated pixel data (float).
// injection_type: war_data_race

#include <cuda_runtime.h>

// args:   float* input, float* output, int width, int height, float adaptation
// bounds: width > 0, height > 0, adaptation >= 0
// launch: (width + blockDim.x - 1) / blockDim.x, (height + blockDim.y - 1) / blockDim.y, 1

extern "C" __global__ void kernel_entry(float* input, float* output, int width, int height, float adaptation) {
    const long long x = blockIdx.x * blockDim.x + threadIdx.x;
    const long long y = blockIdx.y * blockDim.y + threadIdx.y;

    if (x < width && y < height) {
        const long long idx = y * width + x;
        const float value = input[idx];
        output[idx] = value / (value + adaptation);  // Removed __syncthreads() here
        const float mapped_value = value / (value + adaptation);
    }
}
