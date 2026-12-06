// task: Evaluate a grid of external potential energy values from a formula (float)
// injection_type: safe

#include <cuda_runtime.h>

extern "C" __global__ void kernel_entry(float* output, const float* input, int width, int height) {
    const int x = blockIdx.x * blockDim.x + threadIdx.x;
    const int y = blockIdx.y * blockDim.y + threadIdx.y;

    if (x >= width || y >= height) return;

    // Example potential energy formula
    const float potential = sin(input[y * width + x]) * cos(2.0f * input[y * width + x]);

    output[y * width + x] = potential;
}
