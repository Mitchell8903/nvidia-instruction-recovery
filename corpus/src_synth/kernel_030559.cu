// task: CEM apply spectral absorbing boundary condition (float)
// injection_type: waw_data_race

#include <cuda_runtime.h>

extern "C" __global__ void kernel_entry(float* input, float* output, int width, int height) {
    const int x = blockIdx.x * blockDim.x + threadIdx.x;
    const int y = blockIdx.y * blockDim.y + threadIdx.y;

    if (x >= width || y >= height) {
        return;
    }

    const int idx = y * width + x;

    // Apply spectral absorbing boundary condition
    float left = (x > 0) ? input[idx - 1] : 0.0f;
    float right = (x < width - 1) ? input[idx + 1] : 0.0f;
    float top = (y > 0) ? input[idx - width] : 0.0f;
    float bottom = (y < height - 1) ? input[idx + width] : 0.0f;

    // Vulnerability injection: replace atomicAdd with a non-atomic write
    output[idx] = left;  // Introduce WAW race by writing different values to the same address
}
