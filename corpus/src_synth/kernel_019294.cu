// task: Disparity map regularization using total variation (float)
// injection_type: safe

#include <cuda_runtime.h>

__device__ float clamp(float value, float min, float max) {
    return (value < min) ? min : ((value > max) ? max : value);
}

extern "C" __global__ void kernel_entry(float* disparity_map, int width, int height) {
    const int x = blockIdx.x * blockDim.x + threadIdx.x;
    const int y = blockIdx.y * blockDim.y + threadIdx.y;

    if (x >= width || y >= height) return;

    const float dx = clamp(disparity_map[(y * width) + (x + 1)], -1.0f, 1.0f) - disparity_map[(y * width) + x];
    const float dy = clamp(disparity_map[((y + 1) * width) + x], -1.0f, 1.0f) - disparity_map[(y * width) + x];

    const float regularization_term = abs(dx) + abs(dy);

    disparity_map[(y * width) + x] += regularization_term;
}
